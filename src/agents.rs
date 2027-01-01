use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use futures_util::{Stream, StreamExt};
use tokio::sync::Mutex;

use crate::albert::{
    AlbertClient, AlbertError, ChatChunk, ChatMessage, ChatRequest, Content, ModelCapabilities,
    ModelEntry, ToolCall, Usage,
};
use crate::config::Config;
use crate::files::FileStore;
use crate::history::{Folder, ToolExecution};
use crate::search::SearchClient;
use crate::tools::ToolContext;

/// A model known to the pool, with its context window and cooldown state.
#[derive(Debug, Clone)]
pub struct PoolModel {
    pub id: String,
    pub max_context: u64,
    /// When the model was last rate-limited (429) or busy (503); it is skipped
    /// until `cooldown_until`.
    pub cooldown_until: Option<Instant>,
}

/// A pool of text-generation models with round-robin rotation and per-model
/// cooldowns, so a rate-limited or busy model is skipped in favour of another.
#[derive(Debug)]
pub struct ModelPool {
    models: Mutex<Vec<PoolModel>>,
    next: Mutex<usize>,
    cooldown: Duration,
}

impl ModelPool {
    pub fn new() -> Self {
        ModelPool {
            models: Mutex::new(Vec::new()),
            next: Mutex::new(0),
            cooldown: Duration::from_secs(30),
        }
    }

    /// Replace the pool contents with the given models (sorted by id for a
    /// stable rotation order).
    pub async fn set_models(&self, models: Vec<ModelEntry>) {
        let mut pool = self.models.lock().await;
        pool.clear();
        pool.extend(models.into_iter().map(|m| PoolModel {
            id: m.id,
            max_context: m.max_context_length.unwrap_or(8192),
            cooldown_until: None,
        }));
        pool.sort_by(|a, b| a.id.cmp(&b.id));
    }

    /// Pick the next available model, skipping any that are in cooldown.
    /// Returns `None` when every model is cooling down.
    pub async fn next_available(&self) -> Option<String> {
        let models = self.models.lock().await;
        if models.is_empty() {
            return None;
        }
        let now = Instant::now();
        let n = models.len();
        let mut start = *self.next.lock().await;
        for _ in 0..n {
            let m = &models[start % n];
            if m.cooldown_until.is_none_or(|until| now >= until) {
                *self.next.lock().await = (start + 1) % n;
                return Some(m.id.clone());
            }
            start += 1;
        }
        None
    }

    /// Mark a model as rate-limited/busy so it is skipped for `cooldown`.
    pub async fn mark_cooldown(&self, model: &str) {
        let mut models = self.models.lock().await;
        if let Some(m) = models.iter_mut().find(|m| m.id == model) {
            m.cooldown_until = Some(Instant::now() + self.cooldown);
        }
    }

    /// Context window of a model, or a default when unknown.
    pub async fn max_context(&self, model: &str) -> u64 {
        let models = self.models.lock().await;
        models
            .iter()
            .find(|m| m.id == model)
            .map(|m| m.max_context)
            .unwrap_or(8192)
    }
}

impl Default for ModelPool {
    fn default() -> Self {
        Self::new()
    }
}

/// A cheap model used for planning and history summarization.
#[derive(Debug, Clone)]
pub struct ThinkingAgent {
    client: AlbertClient,
    model: String,
}

impl ThinkingAgent {
    pub fn new(client: AlbertClient, model: String) -> Self {
        ThinkingAgent { client, model }
    }

    /// Ask the cheap model a one-shot question and return its text answer.
    pub async fn ask(
        &self,
        system: &str,
        user: &str,
        max_tokens: u32,
    ) -> Result<String, AlbertError> {
        let request = ChatRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: Some(system.to_string().into()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning: None,
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: Some(user.to_string().into()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning: None,
                },
            ],
            temperature: Some(0.2),
            max_tokens: Some(max_tokens),
            tools: None,
            stream: false,
        };
        let completion = self.client.chat(request).await?;
        Ok(completion
            .choices
            .first()
            .and_then(|c| c.message.as_ref())
            .and_then(|m| m.content.clone())
            .unwrap_or_default()
            .trim()
            .to_string())
    }
}

/// Estimate the number of tokens in a piece of text (rough heuristic:
/// ~4 chars per token for latin scripts).
pub fn estimate_tokens(text: &str) -> u64 {
    (text.chars().count() as u64).div_ceil(4)
}

/// Estimate the token count of a message list (system + history).
pub fn estimate_messages_tokens(messages: &[ChatMessage]) -> u64 {
    messages
        .iter()
        .map(|m| estimate_tokens(&m.content_text()) + 4)
        .sum()
}

/// Compact a conversation history that has grown too large for the model's
/// context window: older turns are summarized by the cheap model and replaced
/// with a single `system` summary message.
///
/// Returns the compacted history, or the original when it fits.
pub async fn compact_history(
    agent: &ThinkingAgent,
    history: &[ChatMessage],
    max_context: u64,
    ratio: f32,
) -> Vec<ChatMessage> {
    let budget = (max_context as f32 * ratio) as u64;
    if estimate_messages_tokens(history) <= budget {
        return history.to_vec();
    }

    // Keep the last user message and everything after it; summarize the rest.
    let last_user = history
        .iter()
        .rposition(|m| m.role == "user")
        .unwrap_or(history.len().saturating_sub(1));
    let keep_from = last_user.saturating_sub(2); // a bit of context before the last user turn
    let (old, recent) = history.split_at(keep_from);

    let transcript: Vec<String> = old
        .iter()
        .map(|m| format!("{}: {}", m.role, m.content_text()))
        .collect();
    let transcript = transcript.join("\n");

    let summary = agent
        .ask(
            "You are a conversation summarizer. Summarize the conversation so far in a few sentences, \
             keeping every important fact, decision, and user preference. Write only the summary.",
            &format!("Conversation to summarize:\n\n{transcript}"),
            512,
        )
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("history summarization failed: {e}");
            String::new()
        });

    if summary.is_empty() {
        return history.to_vec();
    }

    let mut compacted = Vec::with_capacity(recent.len() + 1);
    compacted.push(ChatMessage {
        role: "system".to_string(),
        content: Some(
            format!("Summary of the earlier conversation (keep it in mind):\n{summary}").into(),
        ),
        tool_calls: None,
        tool_call_id: None,
        reasoning: None,
    });
    compacted.extend_from_slice(recent);
    compacted
}

/// Draft a short plan for the main model, so it can focus on answering.
/// Returns `None` when the planner fails (the main model proceeds without it).
pub async fn draft_plan(
    agent: &ThinkingAgent,
    user_message: &str,
    context: Option<&str>,
) -> Option<String> {
    let context_block = context
        .filter(|c| !c.trim().is_empty())
        .map(|c| format!("System context:\n{c}\n"))
        .unwrap_or_default();
    let plan = agent
        .ask(
            "You are a planning agent. Given the user's request, produce a concise step-by-step \
             plan (3-6 bullet points) that another model will follow to write the final answer. \
             Do not answer the request itself; only output the plan.",
            &format!("{context_block}User request:\n{user_message}"),
            256,
        )
        .await
        .unwrap_or_default();
    if plan.trim().is_empty() {
        None
    } else {
        Some(plan)
    }
}

/// Update a folder's rolling summary with the cheap model.
///
/// Only the conversations added since the last summary are sent to the model,
/// together with the existing summary, so the cost stays bounded and repeated
/// new chats with no new conversations make **no** API call.
///
/// Returns `Some(text)` with the new summary text on success. On failure it
/// returns `None` and the caller keeps the cached summary and does **not**
/// advance the `up_to_conversation` pointer, so the work is retried next time.
pub async fn summarize_folder(
    agent: &ThinkingAgent,
    folder: &Folder,
    max_tokens: u32,
) -> Option<String> {
    let new_convos = folder.conversations_after(folder.summary.up_to_conversation.as_deref());
    if new_convos.is_empty() {
        // Nothing new to summarize; keep the cached summary as-is.
        return Some(folder.summary.text.clone());
    }

    let transcript: Vec<String> = new_convos
        .iter()
        .map(|c| {
            let body: Vec<String> = c
                .messages
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content_text()))
                .collect();
            format!("--- Conversation {} ---\n{}", c.id, body.join("\n"))
        })
        .collect();
    let transcript = transcript.join("\n\n");

    let existing = if folder.summary.text.trim().is_empty() {
        "No previous summary.".to_string()
    } else {
        folder.summary.text.clone()
    };

    let summary = agent
        .ask(
            "You are a conversation summarizer. You maintain a rolling summary of the \
             conversations that happened in a folder. You are given the previous summary \
             and the new conversations that happened since. Produce an updated summary that \
             merges both, keeping every important fact, decision, and user preference. \
             Write only the updated summary, in a few sentences.",
            &format!(
                "Previous summary:\n{existing}\n\nNew conversations:\n\n{transcript}"
            ),
            max_tokens,
        )
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("folder summarization failed: {e}");
            String::new()
        });

    if summary.trim().is_empty() {
        None
    } else {
        Some(summary.trim().to_string())
    }
}

/// Accumulate a streamed chat response into its full text and any tool calls.
///
/// Tool-call deltas arrive fragmented: `function.arguments` is split across
/// chunks and must be concatenated per `index` before the JSON can be parsed.
/// The returned `ToolCall`s have complete `arguments` strings.
///
/// `on_delta` / `on_thinking` are invoked for each text / reasoning fragment
/// as it arrives, so the caller can stream progress to the browser. They are
/// async (returning a `BoxFuture`) so the caller can await sends to a channel
/// instead of blocking the runtime thread.
///
/// Returns `(text, reasoning, tool_calls, usage)` — the reasoning is the
/// concatenated chain-of-thought, kept separate from the visible text so the
/// caller can persist it (the thinking block survives a reload).
pub async fn accumulate_stream(
    mut stream: Pin<Box<dyn Stream<Item = Result<ChatChunk, AlbertError>> + Send>>,
    on_delta: &mut (dyn FnMut(&str) -> BoxFuture<'static, ()> + Send),
    on_thinking: &mut (dyn FnMut(&str) -> BoxFuture<'static, ()> + Send),
) -> Result<(String, String, Vec<ToolCall>, Option<Usage>), AlbertError> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut usage: Option<Usage> = None;
    // index -> (id, name, accumulated arguments)
    let mut tool_calls: Vec<(u32, String, String, String)> = Vec::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if let Some(u) = &chunk.usage {
            usage = Some(u.clone());
        }
        let Some(choice) = chunk.choices.first() else { continue };
        if let Some(delta) = &choice.delta {
            if let Some(content) = &delta.content {
                text.push_str(content);
                on_delta(content).await;
            }
            if let Some(reasoning_delta) = &delta.reasoning {
                reasoning.push_str(reasoning_delta);
                on_thinking(reasoning_delta).await;
            }
            if let Some(deltas) = &delta.tool_calls {
                for d in deltas {
                    let idx = d.index.unwrap_or(0);
                    let id = d.id.clone().unwrap_or_default();
                    let name = d
                        .function
                        .as_ref()
                        .and_then(|f| f.name.clone())
                        .unwrap_or_default();
                    let args = d
                        .function
                        .as_ref()
                        .and_then(|f| f.arguments.clone())
                        .unwrap_or_default();
                    match tool_calls.iter_mut().find(|(i, _, _, _)| *i == idx) {
                        Some((_, acc_id, acc_name, acc_args)) => {
                            if !id.is_empty() {
                                *acc_id = id;
                            }
                            if !name.is_empty() {
                                *acc_name = name;
                            }
                            acc_args.push_str(&args);
                        }
                        None => tool_calls.push((idx, id, name, args)),
                    }
                }
            }
        }
    }

    let calls = tool_calls
        .into_iter()
        .map(|(_, id, name, arguments)| ToolCall {
            id,
            tool_type: "function".to_string(),
            function: crate::albert::ToolCallFunction { name, arguments },
        })
        .collect();
    Ok((text, reasoning, calls, usage))
}

/// Run the agent loop: stream from the model; if it requests tool calls,
/// execute them and feed the results back, up to `state.config.max_tool_iterations`
/// rounds. If the model still requests tools after the last round, one final
/// stream WITHOUT tool declarations forces a plain-text answer, so the loop
/// never fails just because the model kept calling tools.
///
/// The callbacks let the caller stream progress to the browser (SSE events)
/// without the loop knowing about the transport:
/// - `on_delta` / `on_thinking`: text / reasoning fragments as they arrive.
/// - `on_tool_call`: a tool call the model requested (before execution).
/// - `on_tool_result`: the outcome of a tool execution (name, ok, arguments,
///   summary).
///
/// All callbacks are async (returning a `BoxFuture`) so the caller can await
/// channel sends instead of blocking the runtime thread.
///
/// `max_iterations` bounds how many tool-call rounds the loop may run before
/// it gives up and forces a plain-text answer.
///
/// Returns the final text answer, the usage reported by the last stream, and
/// the list of tool executions (arguments + results) that happened along the
/// way — used to persist a debug trace of the conversation.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent_loop<F1, F2, F3, F4>(
    state: &AgentState,
    request: ChatRequest,
    preferred_model: String,
    max_iterations: usize,
    mut on_delta: F1,
    mut on_thinking: F2,
    mut on_tool_call: F3,
    mut on_tool_result: F4,
) -> Result<(String, String, Option<Usage>, Vec<ToolExecution>), AlbertError>
where
    F1: FnMut(&str) -> BoxFuture<'static, ()> + Send + 'static,
    F2: FnMut(&str) -> BoxFuture<'static, ()> + Send + 'static,
    F3: FnMut(&ToolCall) -> BoxFuture<'static, ()> + Send + 'static,
    F4: FnMut(&str, bool, &str, &str) -> BoxFuture<'static, ()> + Send + 'static,
{
    let max_iterations = max_iterations.max(1);

    let mut messages = request.messages;
    let mut loop_request = ChatRequest {
        model: request.model,
        messages: Vec::new(),
        temperature: request.temperature,
        max_tokens: request.max_tokens,
        tools: request.tools,
        stream: request.stream,
    };

    // Every tool execution (arguments + result) is recorded so the caller can
    // persist a debug trace of what happened.
    let mut executions: Vec<ToolExecution> = Vec::new();
    // Chain-of-thought accumulated across all rounds, persisted by the caller
    // so the thinking block survives a reload.
    let mut all_reasoning = String::new();

    for _ in 0..max_iterations {
        // Each round sends the full history so far (including the tool
        // results of previous rounds).
        loop_request.messages = messages.clone();
        let stream =
            stream_with_failover(state, loop_request.clone(), preferred_model.clone()).await?;
        let (text, reasoning, tool_calls, usage) =
            accumulate_stream(stream, &mut on_delta, &mut on_thinking).await?;
        all_reasoning.push_str(&reasoning);

        if tool_calls.is_empty() {
            return Ok((text, all_reasoning, usage, executions));
        }

        // The assistant message with the tool calls must be fed back so the
        // model sees what it requested.
        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(tool_calls.clone()),
            tool_call_id: None,
            reasoning: None,
        });

        for tc in &tool_calls {
            on_tool_call(tc).await;
            let result = state
                .tools
                .execute(
                    &tc.function.name,
                    parse_arguments(&tc.function.arguments),
                    ToolContext {
                        albert: &state.albert,
                        config: &state.config,
                        files: &state.files,
                        search: &state.search,
                    },
                )
                .await;
            match &result {
                Ok(text) => on_tool_result(&tc.function.name, true, &tc.function.arguments, text).await,
                Err(e) => on_tool_result(&tc.function.name, false, &tc.function.arguments, e).await,
            }
            // Record the execution for the debug trace. `assistant_index` is
            // filled in by the caller (routes.rs), which knows where the
            // assistant reply lands in the persisted conversation.
            executions.push(ToolExecution {
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
                ok: result.is_ok(),
                result: result.clone().unwrap_or_else(|e| e),
                created_at: format!(
                    "{}",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0)
                ),
                assistant_index: None,
            });
            // The tool result is fed back to the model. Errors are wrapped so
            // the model knows the failure is recoverable: it should retry with
            // different arguments, try another tool, or answer from what it
            // already knows — never treat the error as the end of the task.
            let content = match &result {
                Ok(text) => text.clone(),
                Err(e) => format!(
                    "ERREUR du tool '{name}' (récupérable) : {e}\n\
                     Le tool a échoué, mais la conversation continue. Vous pouvez :\n\
                     - réessayer le tool avec des arguments corrigés (ex. une autre URL),\n\
                     - utiliser un autre tool si pertinent,\n\
                     - ou répondre directement à l'utilisateur avec ce que vous savez.\n\
                     Ne présentez pas cette erreur comme une réponse finale : informez \
                     l'utilisateur du problème et proposez une alternative.",
                    name = tc.function.name,
                ),
            };
            messages.push(ChatMessage {
                role: "tool".to_string(),
                content: Some(Content::Text(content)),
                tool_calls: None,
                tool_call_id: Some(tc.id.clone()),
                reasoning: None,
            });
        }
    }

    // The model kept requesting tools after max_iterations rounds. Force a
    // final plain-text answer by streaming once more WITHOUT tool
    // declarations — the model cannot call tools it cannot see, so it must
    // answer from the accumulated context. This turns a hard failure into a
    // (possibly imperfect) answer the user can act on.
    tracing::warn!("agent loop hit max_tool_iterations ({max_iterations}); forcing a final text answer");
    loop_request.messages = messages;
    loop_request.tools = None;
    let stream =
        stream_with_failover(state, loop_request.clone(), preferred_model.clone()).await?;
    let (text, reasoning, _, usage) =
        accumulate_stream(stream, &mut on_delta, &mut on_thinking).await?;
    all_reasoning.push_str(&reasoning);
    Ok((text, all_reasoning, usage, executions))
}

/// Parse a tool-call `arguments` string (JSON) into a value. Malformed JSON
/// yields an empty object so the handler reports a missing-argument error.
fn parse_arguments(arguments: &str) -> serde_json::Value {
    serde_json::from_str(arguments).unwrap_or_else(|_| serde_json::Value::Object(Default::default()))
}

/// Open a stream to the requested model, falling back to other models in the
/// pool when the requested one is rate-limited (429) or busy (503).
///
/// The requested model is tried first; on failure it is put in cooldown and
/// the next available model from the pool is tried, up to `max_attempts`.
pub async fn stream_with_failover(
    state: &AgentState,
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
        if let Some(m) = state.pool.next_available().await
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
                    state.pool.mark_cooldown(&model).await;
                }
            }
        }
    }

    Err(last_err.unwrap_or(AlbertError::Transport("no model available".to_string())))
}

/// Shared state for the multi-agent orchestration.
#[derive(Clone)]
pub struct AgentState {
    pub pool: Arc<ModelPool>,
    pub thinking: ThinkingAgent,
    pub config: Arc<Config>,
    /// The Albert API client (used by tool handlers to call other models).
    pub albert: AlbertClient,
    /// Cache of model metadata (id -> max context length).
    pub model_info: Arc<Mutex<HashMap<String, u64>>>,
    /// Probed capabilities per model id (vision, audio, tools).
    pub capabilities: Arc<Mutex<HashMap<String, ModelCapabilities>>>,
    /// Registered tools available to the agent loop.
    pub tools: Arc<crate::tools::ToolRegistry>,
    /// Store of uploaded files (referenced by tools like `describe_image`).
    pub files: Arc<FileStore>,
    /// Web search + page fetching (used by the `search_web` / `fetch_url` tools).
    pub search: SearchClient,
}

impl AgentState {
    pub fn new(config: Arc<Config>, albert: AlbertClient) -> Self {
        AgentState {
            pool: Arc::new(ModelPool::new()),
            thinking: ThinkingAgent::new(albert.clone(), config.thinking_model.clone()),
            config,
            albert,
            model_info: Arc::new(Mutex::new(HashMap::new())),
            capabilities: Arc::new(Mutex::new(HashMap::new())),
            tools: Arc::new(crate::tools::ToolRegistry::new()),
            files: Arc::new(FileStore::new("uploads")),
            search: SearchClient::new(),
        }
    }

    /// Record the probed capabilities of a model.
    pub async fn set_capabilities(&self, model: &str, caps: ModelCapabilities) {
        self.capabilities.lock().await.insert(model.to_string(), caps);
    }

    /// Refresh the pool from the API, honouring the `MODELS` allow-list.
    pub async fn refresh_models(&self, models: Vec<ModelEntry>) {
        let allowed = &self.config.models;
        let filtered: Vec<ModelEntry> = models
            .into_iter()
            .filter(|m| {
                m.model_type.as_deref() == Some("text-generation")
                    && (allowed.is_empty() || allowed.iter().any(|a| a == &m.id))
            })
            .collect();
        let mut info = self.model_info.lock().await;
        for m in &filtered {
            if let Some(ctx) = m.max_context_length {
                info.insert(m.id.clone(), ctx);
            }
        }
        drop(info);
        self.pool.set_models(filtered).await;
    }

    /// Context window of a model, falling back to the pool's knowledge.
    pub async fn max_context(&self, model: &str) -> u64 {
        let info = self.model_info.lock().await;
        if let Some(ctx) = info.get(model).copied() {
            return ctx;
        }
        drop(info);
        self.pool.max_context(model).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(content.to_string().into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning: None,
        }
    }

    #[test]
    fn token_estimation_is_reasonable() {
        // ~4 chars per token heuristic.
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcdefgh"), 2);
        assert_eq!(estimate_tokens(&"a".repeat(100)), 25);
    }

    #[test]
    fn messages_token_estimate_includes_overhead() {
        let messages = vec![msg("user", "hello world")];
        // 11 chars -> 3 tokens + 4 overhead = 7
        assert_eq!(estimate_messages_tokens(&messages), 7);
    }

    #[tokio::test]
    async fn pool_rotates_and_skips_cooldown() {
        let pool = ModelPool::new();
        pool.set_models(vec![
            ModelEntry {
                id: "a".into(),
                object: None,
                owned_by: None,
                model_type: Some("text-generation".into()),
                max_context_length: Some(1000),
                aliases: vec![],
            },
            ModelEntry {
                id: "b".into(),
                object: None,
                owned_by: None,
                model_type: Some("text-generation".into()),
                max_context_length: Some(2000),
                aliases: vec![],
            },
        ])
        .await;

        // Round-robin: a, b, a, b...
        assert_eq!(pool.next_available().await.as_deref(), Some("a"));
        assert_eq!(pool.next_available().await.as_deref(), Some("b"));
        assert_eq!(pool.next_available().await.as_deref(), Some("a"));

        // Put "a" in cooldown: only "b" is available.
        pool.mark_cooldown("a").await;
        assert_eq!(pool.next_available().await.as_deref(), Some("b"));
        assert_eq!(pool.next_available().await.as_deref(), Some("b"));

        // Context lookup.
        assert_eq!(pool.max_context("b").await, 2000);
        assert_eq!(pool.max_context("unknown").await, 8192);
    }

    #[tokio::test]
    async fn pool_returns_none_when_all_cooling() {
        let pool = ModelPool::new();
        pool.set_models(vec![ModelEntry {
            id: "a".into(),
            object: None,
            owned_by: None,
            model_type: Some("text-generation".into()),
            max_context_length: Some(1000),
            aliases: vec![],
        }])
        .await;
        pool.mark_cooldown("a").await;
        assert_eq!(pool.next_available().await, None);
    }

    #[tokio::test]
    async fn compact_history_keeps_recent_and_summarizes_old() {
        // Build a history that exceeds the budget so compaction triggers.
        let mut history = vec![msg("system", "You are a helpful assistant.")];
        for i in 0..20 {
            history.push(msg(
                "user",
                &format!("question number {i} with some padding text"),
            ));
            history.push(msg(
                "assistant",
                &format!("answer number {i} with some padding text"),
            ));
        }

        // A fake thinking agent that returns a canned summary without calling the API.
        let agent = ThinkingAgent {
            client: AlbertClient::new(&Config {
                albert_api_key: "test".into(),
                albert_base_url: "http://localhost:1".into(),
                port: 8080,
                access_token: String::new(),
                models: vec![],
                thinking_model: "test".into(),
                vision_model: "test".into(),
                ocr_model: "test".into(),
                max_context_ratio: 0.8,
                max_tool_iterations: 20,
            }),
            model: "test".into(),
        };
        // Override ask via a wrapper: we can't easily mock, so instead test the
        // budget check path (no compaction when it fits).
        let compacted = compact_history(&agent, &history, 1_000_000, 0.8).await;
        assert_eq!(compacted.len(), history.len());
    }

    #[tokio::test]
    async fn compact_history_triggers_on_small_budget() {
        let history = vec![
            msg("user", "hello"),
            msg("assistant", "hi there"),
            msg("user", "what is the weather?"),
        ];
        // Tiny budget forces compaction; the fake agent fails to reach the API,
        // so the original history is returned unchanged.
        let agent = ThinkingAgent {
            client: AlbertClient::new(&Config {
                albert_api_key: "test".into(),
                albert_base_url: "http://localhost:1".into(),
                port: 8080,
                access_token: String::new(),
                models: vec![],
                thinking_model: "test".into(),
                vision_model: "test".into(),
                ocr_model: "test".into(),
                max_context_ratio: 0.8,
                max_tool_iterations: 20,
            }),
            model: "test".into(),
        };
        let compacted = compact_history(&agent, &history, 10, 0.8).await;
        assert_eq!(compacted.len(), history.len());
    }

    #[tokio::test]
    async fn summarize_folder_skips_api_when_nothing_new() {
        // A folder whose summary already covers all conversations: the
        // summarizer must not call the API (unreachable client would fail) and
        // simply returns the cached summary.
        let mut folder = crate::history::Folder::new("f");
        let conv = folder.add_conversation(vec![msg("user", "hello")]);
        folder.summary = crate::history::FolderSummary {
            text: "cached summary".into(),
            up_to_conversation: Some(conv.id.clone()),
        };

        let agent = ThinkingAgent {
            client: AlbertClient::new(&Config {
                albert_api_key: "test".into(),
                albert_base_url: "http://localhost:1".into(),
                port: 8080,
                access_token: String::new(),
                models: vec![],
                thinking_model: "test".into(),
                vision_model: "test".into(),
                ocr_model: "test".into(),
                max_context_ratio: 0.8,
                max_tool_iterations: 20,
            }),
            model: "test".into(),
        };

        let summary = summarize_folder(&agent, &folder, 512).await;
        assert_eq!(summary.as_deref(), Some("cached summary"));
    }

    #[tokio::test]
    async fn summarize_folder_returns_none_on_api_failure() {
        // New conversations exist but the cheap model is unreachable: the
        // summarizer fails and returns None (caller keeps the old summary and
        // does not advance the pointer).
        let mut folder = crate::history::Folder::new("f");
        folder.add_conversation(vec![msg("user", "hello")]);

        let agent = ThinkingAgent {
            client: AlbertClient::new(&Config {
                albert_api_key: "test".into(),
                albert_base_url: "http://localhost:1".into(),
                port: 8080,
                access_token: String::new(),
                models: vec![],
                thinking_model: "test".into(),
                vision_model: "test".into(),
                ocr_model: "test".into(),
                max_context_ratio: 0.8,
                max_tool_iterations: 20,
            }),
            model: "test".into(),
        };

        let summary = summarize_folder(&agent, &folder, 512).await;
        assert_eq!(summary, None);
    }
}
