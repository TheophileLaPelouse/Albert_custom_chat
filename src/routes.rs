use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::agents::{
    AgentState, compact_history, draft_plan, estimate_messages_tokens, summarize_folder,
};
use crate::albert::{AlbertClient, AlbertError, ChatChunk, ChatMessage, ChatRequest};
use crate::config::Config;
use crate::context::{Context, ContextError, ContextStore};
use crate::history::{HistoryError, HistoryStore};
use crate::prompt::build_messages;
use crate::search::SearchClient;

/// Shared application state.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub albert: AlbertClient,
    pub agents: AgentState,
    pub search: SearchClient,
    pub contexts: ContextStore,
    pub history: HistoryStore,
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
        .route("/api/tree", get(get_tree))
        .route("/api/upload", post(upload))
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
    pub web_search: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// When true, a cheap planner agent drafts a plan that is injected into the
    /// main model's prompt (multi-agent "deep thinking").
    #[serde(default)]
    pub deep_thinking: bool,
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

    // Optional web search on the last user message.
    let search_results = if body.web_search {
        let query = body
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_text())
            .unwrap_or_default();
        match state.search.search(&query, 5).await {
            Ok(results) => results,
            Err(e) => {
                tracing::warn!("web search failed: {e}");
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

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
            .map(|m| m.content.as_text())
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

    let messages = build_messages(
        body.messages,
        context.as_deref(),
        &search_results,
        plan.as_deref(),
        folder_summary.as_deref(),
    );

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

    let request = ChatRequest {
        model: body.model.clone(),
        messages,
        temperature: body.temperature,
        max_tokens: body.max_tokens,
        stream: true,
    };

    let stream = match stream_with_failover(&state, request, body.model).await {
        Ok(stream) => stream,
        Err(e) => return err_response(status_for_albert_error(&e), e.to_string()),
    };

    // Accumulate the assistant reply so it can be persisted to the
    // conversation when the stream finishes.
    let full_text: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let stream_failed: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
    let persist_state = state.clone();
    let persist_folder = folder_name.clone();
    let persist_conv = conversation_id.clone();

    let full_text_for_map = full_text.clone();
    let stream_failed_for_map = stream_failed.clone();
    let sse_stream = stream.map(move |chunk| -> Result<Event, axum::Error> {
        match chunk {
            Ok(chunk) => {
                let delta = chunk.choices.first().and_then(|c| c.delta.as_ref());
                let content = delta.and_then(|d| d.content.clone()).unwrap_or_default();
                let reasoning = delta.and_then(|d| d.reasoning.clone()).unwrap_or_default();
                if !content.is_empty() {
                    if let Ok(mut acc) = full_text_for_map.lock() {
                        acc.push_str(&content);
                    }
                    Ok(Event::default()
                        .json_data(SseEvent::Delta { content })
                        .unwrap())
                } else if !reasoning.is_empty() {
                    Ok(Event::default()
                        .json_data(SseEvent::Thinking { content: reasoning })
                        .unwrap())
                } else if let Some(usage) = chunk.usage {
                    Ok(Event::default()
                        .json_data(SseEvent::Done {
                            usage: Some(UsageDto {
                                prompt_tokens: usage.prompt_tokens,
                                completion_tokens: usage.completion_tokens,
                                total_tokens: usage.total_tokens,
                                cost: usage.cost,
                            }),
                            conversation_id: Some(conversation_id.clone()),
                        })
                        .unwrap())
                } else {
                    // Skip empty chunks (e.g. role-only deltas).
                    Ok(Event::default().data(""))
                }
            }
            Err(e) => {
                stream_failed_for_map.store(true, Ordering::SeqCst);
                Ok(Event::default()
                    .json_data(SseEvent::Error {
                        message: e.to_string(),
                    })
                    .unwrap())
            }
        }
    });

    // Persist the assistant reply once the stream ends (unless it failed).
    let sse_stream = sse_stream.chain(futures_util::stream::once(async move {
        let text = full_text.lock().map(|t| t.clone()).unwrap_or_default();
        if !stream_failed.load(Ordering::SeqCst)
            && !text.is_empty()
            && let Err(e) = persist_state.history.append_message(
                &persist_folder,
                &persist_conv,
                ChatMessage {
                    role: "assistant".to_string(),
                    content: text.into(),
                },
            )
        {
            tracing::warn!("failed to persist assistant reply: {e}");
        }
        Ok::<Event, axum::Error>(Event::default().data(""))
    }));

    Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Open a stream to the requested model, falling back to other models in the
/// pool when the requested one is rate-limited (429) or busy (503).
///
/// The requested model is tried first; on failure it is put in cooldown and
/// the next available model from the pool is tried, up to `max_attempts`.
async fn stream_with_failover(
    state: &AppState,
    request: ChatRequest,
    preferred: String,
) -> Result<Pin<Box<dyn Stream<Item = Result<ChatChunk, AlbertError>> + Send>>, AlbertError> {
    const MAX_ATTEMPTS: usize = 3;

    let mut attempts = 0;
    let mut last_err: Option<AlbertError> = None;

    // Try the preferred model first.
    let mut candidates = vec![preferred.clone()];
    // Then whatever else the pool offers (round-robin, skipping cooldowns).
    for _ in 0..MAX_ATTEMPTS {
        if let Some(m) = state.agents.pool.next_available().await
            && !candidates.contains(&m)
        {
            candidates.push(m);
        }
    }

    for model in candidates {
        if attempts >= MAX_ATTEMPTS {
            break;
        }
        attempts += 1;
        let mut req = request.clone();
        req.model = model.clone();
        match state.albert.chat_stream(req).await {
            Ok(stream) => {
                if model != preferred {
                    tracing::info!("failover: using model '{model}' instead of '{preferred}'");
                }
                return Ok(stream);
            }
            Err(e) => {
                tracing::warn!("model '{model}' failed: {e}");
                let is_transient = matches!(e, AlbertError::RateLimited | AlbertError::Busy);
                last_err = Some(e);
                if is_transient {
                    state.agents.pool.mark_cooldown(&model).await;
                }
            }
        }
    }

    Err(last_err.unwrap_or(AlbertError::Transport("no model available".to_string())))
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
/// - **Image** (png/jpg/jpeg/webp/gif): returned as a base64 `data:` URI so
///   the frontend can attach it to a chat message as an `image_url` part.
/// - **Audio** (mp3/wav/m4a/ogg): transcribed with the whisper router and the
///   transcription text is returned, so the frontend can inject it as a
///   message.
///
/// The response is `{ "kind": "image"|"audio", "data_url"?, "text"?, "filename" }`.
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

    // Image: return a data URL.
    let image_exts = ["png", "jpg", "jpeg", "webp", "gif"];
    if image_exts.contains(&ext.as_str()) {
        let mime = if mime.is_empty() {
            match ext.as_str() {
                "png" => "image/png",
                "jpg" | "jpeg" => "image/jpeg",
                "webp" => "image/webp",
                "gif" => "image/gif",
                _ => "application/octet-stream",
            }
            .to_string()
        } else {
            mime
        };
        let data_url = crate::albert::ImageUrl::from_bytes(bytes, &mime).url;
        return Json(json!({
            "kind": "image",
            "data_url": data_url,
            "filename": filename,
        }))
        .into_response();
    }

    // Audio: transcribe with the whisper router.
    let audio_exts = ["mp3", "wav", "m4a", "ogg", "flac"];
    if audio_exts.contains(&ext.as_str()) {
        let mime = if mime.is_empty() {
            match ext.as_str() {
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
        match state
            .albert
            .transcribe_audio(bytes, &filename, &mime, "whisper-large-v3")
            .await
        {
            Ok(t) => Json(json!({
                "kind": "audio",
                "text": t.text,
                "filename": filename,
            }))
            .into_response(),
            Err(e) => err_response(status_for_albert_error(&e), e.to_string()),
        }
    } else {
        err_response(
            StatusCode::BAD_REQUEST,
            format!("unsupported file type: .{ext} (supported: images png/jpg/webp/gif, audio mp3/wav/m4a/ogg/flac)"),
        )
    }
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
                            .map(|m| m.content.as_text().trim().to_string())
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
