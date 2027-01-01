use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::agents::{
    AgentState, compact_history, draft_plan, estimate_messages_tokens, run_agent_loop,
    summarize_folder,
};
use crate::albert::{AlbertClient, AlbertError, ChatMessage, ChatRequest};
use crate::config::Config;
use crate::context::{Context, ContextError, ContextStore};
use crate::files::{FileError, FileStore};
use crate::history::{HistoryError, HistoryStore};
use crate::prompt::build_messages;
/// Shared application state.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub albert: AlbertClient,
    pub agents: AgentState,
    pub contexts: ContextStore,
    pub history: HistoryStore,
    /// Store of uploaded files (images, audio, ...) referenced by tools.
    pub files: FileStore,
}

/// Build the full router.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/api/chat", post(chat))
        .route("/api/models", get(models))
        .route("/api/contexts", get(list_contexts).post(save_context))
        .route(
            "/api/contexts/{name}",
            get(get_context).delete(delete_context),
        )
        .route("/api/folders", get(list_folders).post(create_folder))
        .route(
            "/api/folders/{name}",
            get(get_folder).delete(delete_folder),
        )
        .route(
            "/api/folders/{name}/conversations/{id}",
            delete(delete_conversation),
        )
        .route(
            "/api/folders/{name}/conversations/{id}/messages",
            post(set_messages),
        )
        .route(
            "/api/folders/{name}/conversations/{id}/checkpoints",
            get(list_checkpoints).post(add_checkpoint),
        )
        .route(
            "/api/folders/{name}/conversations/{id}/checkpoints/{ckid}",
            delete(delete_checkpoint).post(restore_checkpoint),
        )
        .route("/api/tree", get(get_tree))
        .route("/api/tools", get(list_tools))
        .route("/api/usage", get(get_usage))
        .route("/api/upload", post(upload))
        .route("/uploads/{id}", get(get_upload))
        .fallback_service(
            tower_http::services::ServeDir::new("static")
                .fallback(tower_http::services::ServeFile::new("static/index.html")),
        )
        .with_state(state)
}

/// Request body for `POST /api/chat`.
#[derive(Debug, Deserialize)]
pub struct ChatBody {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub context: Option<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// When true, a cheap planner agent drafts a plan that is injected into the
    /// main model's prompt (multi-agent "deep thinking").
    #[serde(default)]
    pub deep_thinking: bool,
    /// Names of the tools the model is allowed to call. `None` = all tools,
    /// `Some([])` = no tools, `Some(names)` = only those tools.
    #[serde(default)]
    pub tools: Option<Vec<String>>,
    /// Per-message override of the agent-loop tool-call limit. When `None`,
    /// the server default (`MAX_TOOL_ITERATIONS`) is used. Clamped to
    /// `1..=100` to keep the loop bounded.
    #[serde(default)]
    pub max_tool_iterations: Option<usize>,
    /// Folder this conversation belongs to. Defaults to "default".
    #[serde(default)]
    pub folder: String,
    /// Id of the ongoing conversation. When `None`, a new conversation is
    /// created in the folder and the folder's rolling summary is injected.
    #[serde(default)]
    pub conversation_id: Option<String>,
}

/// SSE event payload sent to the browser.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SseEvent {
    /// A text delta from the model.
    Delta { content: String },
    /// A chain-of-thought delta from the model (inner thinking).
    Thinking { content: String },
    /// The model requested a tool execution (before it runs).
    ToolCall { name: String, arguments: String },
    /// The outcome of a tool execution. `arguments` is the exact JSON the
    /// model sent (so the UI can show what was requested, e.g. the search
    /// query); `summary` is the (possibly truncated) result text.
    ToolResult {
        name: String,
        ok: bool,
        arguments: String,
        summary: String,
    },
    /// The final usage summary, plus the conversation id (set on the first
    /// message of a new conversation).
    Done {
        usage: Option<UsageDto>,
        #[serde(skip_serializing_if = "Option::is_none")]
        conversation_id: Option<String>,
    },
    /// An error occurred (stream aborted).
    Error { message: String },
}

#[derive(Debug, Serialize)]
struct UsageDto {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    cost: Option<f64>,
}

/// `POST /api/chat` — streams the model's reply as SSE.
///
/// Orchestration:
/// 1. The folder is loaded (created on first use); a new conversation is
///    created when `conversation_id` is absent, and the folder's rolling
///    summary (maintained by the cheap model) is injected into the prompt.
/// 2. Optional web search on the last user message.
/// 3. Optional planner agent (deep thinking) drafts a plan.
/// 4. History is compacted by a cheap summarizer agent when it exceeds the
///    model's context budget.
/// 5. The main model streams its answer; on 429/503 the model is put in
///    cooldown and the request is retried on another model from the pool.
/// 6. On stream completion the assistant reply is appended to the
///    conversation and persisted.
async fn chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ChatBody>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }

    if body.model.trim().is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "model is required".to_string());
    }
    if body.messages.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "messages is required".to_string());
    }

    // Load (or create) the folder this conversation belongs to.
    let folder_name = if body.folder.trim().is_empty() {
        "default".to_string()
    } else {
        body.folder.trim().to_string()
    };
    let folder = match state.history.create(&folder_name) {
        Ok(folder) => folder,
        Err(e) => return err_response(status_for_history_error(&e), e.to_string()),
    };

    // New chat: create the conversation and refresh the folder's rolling
    // summary (only summarizing conversations added since the last summary).
    // Ongoing chat: replace the conversation's messages with the client's
    // full history (idempotent, so retries don't duplicate).
    let (conversation_id, folder_summary) = match &body.conversation_id {
        Some(id) => {
            if !folder.conversation(id).is_some() {
                return err_response(
                    StatusCode::NOT_FOUND,
                    format!("conversation '{id}' not found in folder '{folder_name}'"),
                );
            }
            if let Err(e) = state
                .history
                .set_conversation_messages(&folder_name, id, body.messages.clone())
            {
                return err_response(status_for_history_error(&e), e.to_string());
            }
            (id.clone(), None)
        }
        None => {
            // Rolling summary: only call the cheap model when there are new
            // conversations since the last summary; otherwise reuse the cache.
            let summary = if folder.conversations_after(folder.summary.up_to_conversation.as_deref())
                .is_empty()
            {
                tracing::info!(
                    "folder '{folder_name}': no new conversations, reusing cached summary"
                );
                folder.summary.text.clone()
            } else {
                match summarize_folder(&state.agents.thinking, &folder, 512).await {
                    Some(text) => {
                        tracing::info!(
                            "folder '{folder_name}': summary refreshed ({} chars)",
                            text.len()
                        );
                        text
                    }
                    None => {
                        tracing::warn!(
                            "folder '{folder_name}': summarizer failed, proceeding without summary"
                        );
                        String::new()
                    }
                }
            };

            // Create the conversation and persist it.
            let mut folder = folder;
            let conv = folder.add_conversation(body.messages.clone());
            let id = conv.id.clone();
            if let Err(e) = state.history.save(&folder) {
                return err_response(status_for_history_error(&e), e.to_string());
            }

            // Advance the summary pointer only when the summary succeeded.
            if !summary.is_empty()
                && let Err(e) = state
                    .history
                    .set_summary(&folder_name, summary.clone(), Some(id.clone()))
            {
                tracing::warn!("failed to persist folder summary: {e}");
            }

            (id, Some(summary))
        }
    };

    // Auto-checkpoint: before each message, snapshot the conversation state so
    // the user can rewind to it later. The checkpoint is attached to the last
    // user message (the one being answered) so the UI can show a small icon
    // above it. The label is the first words of that message.
    let checkpoint_label = body
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| {
            let text = m.content_text();
            let first_line = text.lines().next().unwrap_or("").trim();
            if first_line.is_empty() {
                "Checkpoint".to_string()
            } else {
                format!("Before: {}", truncate(first_line, 40))
            }
        })
        .unwrap_or_else(|| "Checkpoint".to_string());
    let checkpoint_index = body
        .messages
        .iter()
        .rposition(|m| m.role == "user");
    if let Err(e) = state.history.add_checkpoint(
        &folder_name,
        &conversation_id,
        checkpoint_label,
        String::new(),
        checkpoint_index,
    ) {
        tracing::warn!("failed to auto-checkpoint before message: {e}");
    }

    // Load the user-selected context (system prompt fragment), if any.
    let context = state
        .contexts
        .get(body.context.as_deref().unwrap_or(""))
        .ok()
        .map(|c| c.content);

    // Optional planner agent: draft a plan the main model will follow.
    let plan = if body.deep_thinking {
        let user_message = body
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content_text())
            .unwrap_or_default();
        match draft_plan(&state.agents.thinking, &user_message, context.as_deref()).await {
            Some(plan) => {
                tracing::info!("planner drafted a plan ({} chars)", plan.len());
                Some(plan)
            }
            None => {
                tracing::warn!("planner failed, proceeding without a plan");
                None
            }
        }
    } else {
        None
    };

    // Where the assistant reply will land in the persisted conversation: right
    // after the messages the client sent. Tool executions are tagged with this
    // index so the UI can attach them to the reply that triggered them. Must be
    // computed before `body.messages` is moved into `build_messages`.
    let persist_assistant_index = body.messages.len();

    let messages = build_messages(
        body.messages,
        context.as_deref(),
        plan.as_deref(),
        folder_summary.as_deref(),
    );

    // The channel is created before the agent loop so tool events (and any
    // other pre-loop activity) can be streamed to the browser.
    let (tx, rx) = mpsc::channel::<SseEvent>(128);

    // Compact history if it exceeds the model's context budget.
    let max_context = state.agents.max_context(&body.model).await;
    let budget = (max_context as f32 * state.config.max_context_ratio) as u64;
    let messages = if estimate_messages_tokens(&messages) > budget {
        tracing::info!(
            "history too large (est. {} tokens, budget {budget}), compacting",
            estimate_messages_tokens(&messages)
        );
        compact_history(
            &state.agents.thinking,
            &messages,
            max_context,
            state.config.max_context_ratio,
        )
        .await
    } else {
        messages
    };

    // The tools the model may call. An empty selection means no tools are
    // declared at all (the model cannot call any); `None` means all tools.
    let tools = state.agents.tools.declarations_for(body.tools.as_deref());
    let tools = if tools.is_empty() { None } else { Some(tools) };
    let request = ChatRequest {
        model: body.model.clone(),
        messages,
        temperature: body.temperature,
        max_tokens: body.max_tokens,
        stream: true,
        tools,
    };

    // The agent loop runs in a spawned task and pushes SSE events through a
    // channel; the receiver is served to the browser as a stream. The loop
    // streams text/thinking deltas, executes any tool calls the model
    // requests (feeding the results back), and finally returns the answer.
    let loop_state = state.agents.clone();
    let loop_request = request.clone();
    let loop_model = body.model.clone();
    // Per-message override of the tool-call limit, clamped to 1..=100 so the
    // loop always stays bounded. Falls back to the server default.
    let loop_max_iterations = body
        .max_tool_iterations
        .unwrap_or(state.config.max_tool_iterations)
        .clamp(1, 100);
    let persist_state = state.clone();
    let persist_folder = folder_name.clone();
    let persist_conv = conversation_id.clone();

    tokio::spawn(async move {
        let tx_delta = tx.clone();
        let tx_thinking = tx.clone();
        let tx_call = tx.clone();
        let tx_result = tx.clone();

        let result = run_agent_loop(
            &loop_state,
            loop_request,
            loop_model,
            loop_max_iterations,
            move |delta| {
                let tx = tx_delta.clone();
                let content = delta.to_string();
                Box::pin(async move {
                    let _ = tx.send(SseEvent::Delta { content }).await;
                })
            },
            move |thinking| {
                let tx = tx_thinking.clone();
                let content = thinking.to_string();
                Box::pin(async move {
                    let _ = tx.send(SseEvent::Thinking { content }).await;
                })
            },
            move |call| {
                let tx = tx_call.clone();
                let name = call.function.name.clone();
                let arguments = call.function.arguments.clone();
                Box::pin(async move {
                    let _ = tx.send(SseEvent::ToolCall { name, arguments }).await;
                })
            },
            move |name, ok, arguments, summary| {
                let tx = tx_result.clone();
                let name = name.to_string();
                let arguments = arguments.to_string();
                let summary = summary.to_string();
                Box::pin(async move {
                    let _ = tx
                        .send(SseEvent::ToolResult {
                            name,
                            ok,
                            arguments,
                            summary,
                        })
                        .await;
                })
            },
        )
        .await;

        match result {
            Ok((text, reasoning, usage, executions)) => {
                // Persist the tool executions (debug trace) so the user can
                // inspect what happened during the conversation. Each one is
                // tagged with the index of the assistant reply it belongs to.
                for mut exec in executions {
                    exec.assistant_index = Some(persist_assistant_index);
                    if let Err(e) = persist_state.history.add_tool_execution(
                        &persist_folder,
                        &persist_conv,
                        exec,
                    ) {
                        tracing::warn!("failed to persist tool execution: {e}");
                    }
                }
                // Persist the assistant reply once the loop finishes. The
                // chain-of-thought is stored on the message so the thinking
                // block survives a reload.
                if !text.is_empty()
                    && let Err(e) = persist_state.history.append_message(
                        &persist_folder,
                        &persist_conv,
                        ChatMessage {
                            role: "assistant".to_string(),
                            content: Some(text.into()),
                            tool_calls: None,
                            tool_call_id: None,
                            reasoning: (!reasoning.is_empty()).then_some(reasoning),
                        },
                    )
                {
                    tracing::warn!("failed to persist assistant reply: {e}");
                }
                let _ = tx
                    .send(SseEvent::Done {
                        usage: usage.map(|u| UsageDto {
                            prompt_tokens: u.prompt_tokens,
                            completion_tokens: u.completion_tokens,
                            total_tokens: u.total_tokens,
                            cost: u.cost,
                        }),
                        conversation_id: Some(persist_conv),
                    })
                    .await;
            }
            Err(e) => {
                let _ = tx
                    .send(SseEvent::Error {
                        message: e.to_string(),
                    })
                    .await;
            }
        }
    });

    let sse_stream = ReceiverStream::new(rx).map(|event| {
        Ok::<Event, axum::Error>(Event::default().json_data(event).unwrap())
    });

    Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// `GET /api/tools` — list the tools the model can call, with their
/// descriptions and parameter schemas (used by the UI to let the user pick
/// which tools are enabled), plus the configured agent-loop iteration limit.
async fn list_tools(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    let tools: Vec<serde_json::Value> = state
        .agents
        .tools
        .declarations()
        .into_iter()
        .map(|t| {
            json!({
                "name": t.function.name,
                "description": t.function.description,
                "parameters": t.function.parameters,
            })
        })
        .collect();
    Json(json!({
        "data": tools,
        "max_tool_iterations": state.config.max_tool_iterations,
    }))
    .into_response()
}

/// `GET /api/usage?days=30` — usage statistics for the current user.
///
/// Proxies the Albert API's `GET /v1/usage` (daily buckets with tokens, cost,
/// requests and environmental impacts) and aggregates the buckets **per model**
/// so the frontend can draw barplots. The Albert API only returns daily
/// buckets, so we call it once per model to get the per-model breakdown.
/// Pages through the API (100 buckets per page) so long periods work.
async fn get_usage(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(params): Query<UsageQuery>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }

    let days = params.days.unwrap_or(30).clamp(1, 3650);
    let end_time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let start_time = end_time - days as i64 * 86_400;

    // Models the user is allowed to use (from the router).
    let models = match state.albert.list_models().await {
        Ok(models) => models,
        Err(e) => return err_response(status_for_albert_error(&e), e.to_string()),
    };

    // Aggregate usage per model + daily time series (for the history chart).
    let mut per_model: Vec<serde_json::Value> = Vec::new();
    let mut totals = UsageTotals::default();
    let mut series: std::collections::BTreeMap<i64, UsageTotals> = std::collections::BTreeMap::new();
    for model in &models {
        // Page through the API (100 buckets per page).
        let mut buckets: Vec<crate::albert::UsageBucket> = Vec::new();
        let mut offset: u64 = 0;
        loop {
            match state
                .albert
                .get_usage(start_time, end_time, Some(&model.id), offset)
                .await
            {
                Ok(page) => {
                    let n = page.len();
                    buckets.extend(page);
                    if n < 100 {
                        break;
                    }
                    offset += n as u64;
                }
                Err(e) => {
                    tracing::warn!("usage fetch failed for {}: {}", model.id, e);
                    break;
                }
            }
        }

        let mut m = UsageTotals::default();
        let mut first_start = i64::MAX;
        let mut last_end = i64::MIN;
        for b in &buckets {
            m.prompt_tokens += b.prompt_tokens;
            m.completion_tokens += b.completion_tokens;
            m.total_tokens += b.total_tokens;
            m.cost += b.cost;
            m.requests += b.requests;
            m.kwh += b.impacts.kwh;
            m.kg_co2eq += b.impacts.kg_co2eq;
            first_start = first_start.min(b.start_time);
            last_end = last_end.max(b.end_time);

            // Add to the daily series (keyed by day start).
            let day = b.start_time / 86_400 * 86_400;
            let entry = series.entry(day).or_default();
            entry.prompt_tokens += b.prompt_tokens;
            entry.completion_tokens += b.completion_tokens;
            entry.total_tokens += b.total_tokens;
            entry.cost += b.cost;
            entry.requests += b.requests;
            entry.kwh += b.impacts.kwh;
            entry.kg_co2eq += b.impacts.kg_co2eq;
        }
        totals.prompt_tokens += m.prompt_tokens;
        totals.completion_tokens += m.completion_tokens;
        totals.total_tokens += m.total_tokens;
        totals.cost += m.cost;
        totals.requests += m.requests;
        totals.kwh += m.kwh;
        totals.kg_co2eq += m.kg_co2eq;
        per_model.push(json!({
            "model": model.id,
            "prompt_tokens": m.prompt_tokens,
            "completion_tokens": m.completion_tokens,
            "total_tokens": m.total_tokens,
            "cost": m.cost,
            "requests": m.requests,
            "kwh": m.kwh,
            "kg_co2eq": m.kg_co2eq,
            "first_usage": if first_start == i64::MAX { None } else { Some(first_start) },
            "last_usage": if last_end == i64::MIN { None } else { Some(last_end) },
        }));
    }

    // Rate limits per model (best effort — ignore failures).
    let limits: Vec<serde_json::Value> = match state.albert.get_limits().await {
        Ok(entries) => entries
            .into_iter()
            .map(|e| {
                json!({
                    "model": e.model,
                    "limits": e.limits.into_iter().map(|l| json!({
                        "type": l.limit_type,
                        "value": l.value,
                        "remaining": l.remaining,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect(),
        Err(e) => {
            tracing::warn!("limits fetch failed: {}", e);
            Vec::new()
        }
    };

    // Daily series as a sorted array (for the history chart).
    let series: Vec<serde_json::Value> = series
        .into_iter()
        .map(|(day, s)| {
            json!({
                "day": day,
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "total_tokens": s.total_tokens,
                "cost": s.cost,
                "requests": s.requests,
                "kwh": s.kwh,
                "kg_co2eq": s.kg_co2eq,
            })
        })
        .collect();

    Json(json!({
        "days": days,
        "start_time": start_time,
        "end_time": end_time,
        "totals": {
            "prompt_tokens": totals.prompt_tokens,
            "completion_tokens": totals.completion_tokens,
            "total_tokens": totals.total_tokens,
            "cost": totals.cost,
            "requests": totals.requests,
            "kwh": totals.kwh,
            "kg_co2eq": totals.kg_co2eq,
        },
        "per_model": per_model,
        "series": series,
        "limits": limits,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct UsageQuery {
    days: Option<u32>,
}

#[derive(Debug, Default)]
struct UsageTotals {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    cost: f64,
    requests: u64,
    kwh: f64,
    kg_co2eq: f64,
}

/// `GET /api/models` — list models available on the Albert API, with their
/// probed capabilities (vision, audio, tools).
async fn models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.albert.list_models().await {
        Ok(models) => {
            state.agents.refresh_models(models.clone()).await;
            let caps = state.agents.capabilities.lock().await;
            let data: Vec<serde_json::Value> = models
                .into_iter()
                .map(|m| {
                    let capabilities = caps.get(&m.id).copied().unwrap_or_default();
                    json!({
                        "id": m.id,
                        "object": m.object,
                        "owned_by": m.owned_by,
                        "type": m.model_type,
                        "max_context_length": m.max_context_length,
                        "aliases": m.aliases,
                        "capabilities": capabilities,
                    })
                })
                .collect();
            Json(json!({ "data": data })).into_response()
        }
        Err(e) => err_response(status_for_albert_error(&e), e.to_string()),
    }
}

/// `POST /api/upload` — accept a file upload (image or audio).
///
/// The file is **stored** on the server (`FileStore`) and its id is returned.
/// The frontend then references it in the chat message as
/// `[Fichier: <filename> (<mime>, id: <id>)]`; the model decides whether to
/// call a tool (e.g. `describe_image`) with that id.
///
/// - **Image** (png/jpg/jpeg/webp/gif): stored; the response carries the id
///   so the UI can show a thumbnail via `GET /uploads/{id}`.
/// - **Audio** (mp3/wav/m4a/ogg/flac): stored AND transcribed with the
///   whisper router; the transcription text is returned so the frontend can
///   inject it as a message.
///
/// The response is `{ "kind": "image"|"audio", "id", "filename", "mime", "size", "text"? }`.
async fn upload(
    State(state): State<AppState>,
    headers: HeaderMap,
    mut multipart: axum::extract::Multipart,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }

    let mut filename = String::new();
    let mut mime = String::new();
    let mut bytes: Vec<u8> = Vec::new();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            filename = field.file_name().unwrap_or_default().to_string();
            mime = field.content_type().unwrap_or_default().to_string();
            match field.bytes().await {
                Ok(b) => bytes = b.to_vec(),
                Err(e) => return err_response(StatusCode::BAD_REQUEST, format!("read failed: {e}")),
            }
        }
    }

    if bytes.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "no file provided".to_string());
    }
    if filename.is_empty() {
        filename = "upload".to_string();
    }

    let ext = filename
        .rsplit('.')
        .next()
        .unwrap_or_default()
        .to_lowercase();

    // Resolve the MIME type from the extension when the client didn't send one.
    let mime = if mime.is_empty() {
        match ext.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "webp" => "image/webp",
            "gif" => "image/gif",
            "mp3" => "audio/mpeg",
            "wav" => "audio/wav",
            "m4a" => "audio/mp4",
            "ogg" => "audio/ogg",
            "flac" => "audio/flac",
            _ => "application/octet-stream",
        }
        .to_string()
    } else {
        mime
    };

    // Store the file first (both images and audio are persisted so tools can
    // read them later).
    let stored = match state.files.save(bytes, &filename, &mime) {
        Ok(f) => f,
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let image_exts = ["png", "jpg", "jpeg", "webp", "gif"];
    if image_exts.contains(&ext.as_str()) {
        return Json(json!({
            "kind": "image",
            "id": stored.id,
            "filename": stored.filename,
            "mime": stored.mime,
            "size": stored.size,
        }))
        .into_response();
    }

    // Audio: transcribe with the whisper router (the stored file is kept so a
    // future tool could re-transcribe or process it).
    let audio_exts = ["mp3", "wav", "m4a", "ogg", "flac"];
    if audio_exts.contains(&ext.as_str()) {
        match state
            .albert
            .transcribe_audio(
                state.files.read(&stored.id).unwrap_or_default(),
                &stored.filename,
                &stored.mime,
                "whisper-large-v3",
            )
            .await
        {
            Ok(t) => Json(json!({
                "kind": "audio",
                "id": stored.id,
                "filename": stored.filename,
                "mime": stored.mime,
                "size": stored.size,
                "text": t.text,
            }))
            .into_response(),
            Err(e) => err_response(status_for_albert_error(&e), e.to_string()),
        }
    } else {
        // Unsupported type: clean up the stored file.
        let _ = state.files.delete(&stored.id);
        err_response(
            StatusCode::BAD_REQUEST,
            format!("unsupported file type: .{ext} (supported: images png/jpg/webp/gif, audio mp3/wav/m4a/ogg/flac)"),
        )
    }
}

/// `GET /uploads/{id}` — serve a stored file's bytes with its MIME type.
///
/// Used by the frontend to show thumbnails of attached images. The id is a
/// server-generated UUID, so the path is not guessable by other users.
async fn get_upload(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    let meta = match state.files.get(&id) {
        Ok(m) => m,
        Err(FileError::NotFound(_)) => {
            return err_response(StatusCode::NOT_FOUND, "file not found".to_string())
        }
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let bytes = match state.files.read(&id) {
        Ok(b) => b,
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, meta.mime),
            (header::CACHE_CONTROL, "private, max-age=3600".to_string()),
        ],
        bytes,
    )
        .into_response()
}

/// `GET /api/contexts` — list all contexts.
async fn list_contexts(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.contexts.list() {
        Ok(contexts) => Json(json!({ "data": contexts })).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// `POST /api/contexts` — create or replace a context.
async fn save_context(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(context): Json<Context>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.contexts.save(&context) {
        Ok(()) => (StatusCode::OK, Json(context)).into_response(),
        Err(e) => err_response(status_for_context_error(&e), e.to_string()),
    }
}

/// `GET /api/contexts/{name}` — get a single context.
async fn get_context(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.contexts.get(&name) {
        Ok(context) => Json(context).into_response(),
        Err(e) => err_response(status_for_context_error(&e), e.to_string()),
    }
}

/// `DELETE /api/contexts/{name}` — delete a context.
async fn delete_context(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.contexts.delete(&name) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => err_response(status_for_context_error(&e), e.to_string()),
    }
}

/// `GET /api/folders` — list all folder names.
async fn list_folders(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.history.list() {
        Ok(names) => Json(json!({ "data": names })).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// `POST /api/folders` — create a folder (idempotent).
async fn create_folder(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    let name = body
        .get("name")
        .and_then(|n| n.as_str())
        .unwrap_or_default()
        .to_string();
    match state.history.create(&name) {
        Ok(folder) => (StatusCode::OK, Json(folder)).into_response(),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `GET /api/folders/{name}` — get a folder (conversations + summary).
async fn get_folder(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.history.get(&name) {
        Ok(folder) => Json(folder).into_response(),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `DELETE /api/folders/{name}` — delete a folder.
async fn delete_folder(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.history.delete(&name) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `DELETE /api/folders/{name}/conversations/{id}` — delete a single
/// conversation from a folder.
async fn delete_conversation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((name, id)): Path<(String, String)>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.history.delete_conversation(&name, &id) {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => err_response(
            StatusCode::NOT_FOUND,
            format!("conversation '{id}' not found in folder '{name}'"),
        ),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `POST /api/folders/{name}/conversations/{id}/messages` — replace the
/// messages of a conversation (used to persist a stopped/partial reply).
async fn set_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((name, id)): Path<(String, String)>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    let messages: Vec<ChatMessage> = match serde_json::from_value(body.get("messages").cloned().unwrap_or(serde_json::Value::Null)) {
        Ok(m) => m,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, format!("invalid messages: {e}")),
    };
    match state.history.set_conversation_messages(&name, &id, messages) {
        Ok(true) => StatusCode::OK.into_response(),
        Ok(false) => err_response(
            StatusCode::NOT_FOUND,
            format!("conversation '{id}' not found in folder '{name}'"),
        ),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `GET /api/folders/{name}/conversations/{id}/checkpoints` — list the
/// checkpoints of a conversation (newest first).
async fn list_checkpoints(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((name, id)): Path<(String, String)>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.history.get(&name) {
        Ok(folder) => match folder.conversation(&id) {
            Some(conv) => Json(json!({ "data": conv.checkpoints })).into_response(),
            None => err_response(
                StatusCode::NOT_FOUND,
                format!("conversation '{id}' not found in folder '{name}'"),
            ),
        },
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `POST /api/folders/{name}/conversations/{id}/checkpoints` — create a
/// checkpoint of the conversation's current state.
async fn add_checkpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((name, id)): Path<(String, String)>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    let label = body
        .get("label")
        .and_then(|l| l.as_str())
        .unwrap_or("Checkpoint")
        .to_string();
    let partial = body
        .get("partial")
        .and_then(|p| p.as_str())
        .unwrap_or_default()
        .to_string();
    let message_index = body
        .get("message_index")
        .and_then(|m| m.as_u64())
        .map(|i| i as usize);
    match state.history.add_checkpoint(&name, &id, label, partial, message_index) {
        Ok(Some(ck)) => (StatusCode::CREATED, Json(ck)).into_response(),
        Ok(None) => err_response(
            StatusCode::NOT_FOUND,
            format!("conversation '{id}' not found in folder '{name}'"),
        ),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `DELETE /api/folders/{name}/conversations/{id}/checkpoints/{ckid}` —
/// delete a checkpoint.
async fn delete_checkpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((name, id, ckid)): Path<(String, String, String)>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.history.remove_checkpoint(&name, &id, &ckid) {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => err_response(
            StatusCode::NOT_FOUND,
            format!("checkpoint '{ckid}' not found in conversation '{id}'"),
        ),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// `POST /api/folders/{name}/conversations/{id}/checkpoints/{ckid}` —
/// restore a conversation to a checkpoint (replaces its messages with the
/// checkpoint's snapshot).
async fn restore_checkpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((name, id, ckid)): Path<(String, String, String)>,
) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    match state.history.restore_checkpoint(&name, &id, &ckid) {
        Ok(true) => StatusCode::OK.into_response(),
        Ok(false) => err_response(
            StatusCode::NOT_FOUND,
            format!("checkpoint '{ckid}' not found in conversation '{id}'"),
        ),
        Err(e) => err_response(status_for_history_error(&e), e.to_string()),
    }
}

/// A conversation summary entry in the tree (no full message bodies).
#[derive(Debug, Serialize)]
struct TreeConversation {
    id: String,
    created_at: String,
    message_count: usize,
    /// The first user message, truncated, used as the tree label.
    title: String,
}

/// A folder entry in the tree.
#[derive(Debug, Serialize)]
struct TreeFolder {
    name: String,
    conversations: Vec<TreeConversation>,
}

/// `GET /api/tree` — the full folder/conversation tree (lightweight: no
/// message bodies), used to render the sidebar.
async fn get_tree(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_access(&state, &headers) {
        return resp;
    }
    let mut folders = Vec::new();
    for name in state.history.list().unwrap_or_default() {
        match state.history.get(&name) {
            Ok(folder) => {
                let conversations = folder
                    .conversations
                    .iter()
                    .map(|c| {
                        let title = c
                            .messages
                            .iter()
                            .find(|m| m.role == "user")
                            .map(|m| m.content_text().trim().to_string())
                            .unwrap_or_else(|| c.id.clone());
                        TreeConversation {
                            id: c.id.clone(),
                            created_at: c.created_at.clone(),
                            message_count: c.messages.len(),
                            title: truncate(&title, 60),
                        }
                    })
                    .collect();
                folders.push(TreeFolder {
                    name: folder.name.clone(),
                    conversations,
                });
            }
            Err(e) => tracing::warn!("failed to read folder '{name}' for tree: {e}"),
        }
    }
    Json(json!({ "data": folders })).into_response()
}

/// Truncate a string to `max` chars, appending "…" when cut.
fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max).collect();
        format!("{cut}…")
    }
}

/// If `ACCESS_TOKEN` is set, require `Authorization: Bearer <token>` on `/api/*`.
fn check_access(state: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    if state.config.access_token.is_empty() {
        return Ok(());
    }
    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or_default();
    if provided == state.config.access_token {
        Ok(())
    } else {
        Err(err_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing access token".to_string(),
        ))
    }
}

fn err_response(status: StatusCode, message: String) -> Response {
    (status, Json(json!({ "error": message }))).into_response()
}

fn status_for_albert_error(e: &AlbertError) -> StatusCode {
    match e {
        AlbertError::Unauthorized => StatusCode::UNAUTHORIZED,
        AlbertError::RateLimited => StatusCode::TOO_MANY_REQUESTS,
        AlbertError::Busy => StatusCode::SERVICE_UNAVAILABLE,
        AlbertError::ModelNotFound => StatusCode::NOT_FOUND,
        AlbertError::Http(code, _) => *code,
        AlbertError::Transport(_) => StatusCode::BAD_GATEWAY,
    }
}

fn status_for_context_error(e: &ContextError) -> StatusCode {
    match e {
        ContextError::NotFound(_) => StatusCode::NOT_FOUND,
        ContextError::InvalidName(_) => StatusCode::BAD_REQUEST,
        ContextError::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn status_for_history_error(e: &HistoryError) -> StatusCode {
    match e {
        HistoryError::NotFound(_) => StatusCode::NOT_FOUND,
        HistoryError::InvalidName(_) => StatusCode::BAD_REQUEST,
        HistoryError::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}
