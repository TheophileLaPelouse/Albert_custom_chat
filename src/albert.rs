use std::pin::Pin;

use futures_util::{Stream, StreamExt};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;

/// Remove the persisted `reasoning` field from every message in a request
/// body before it is sent to the model. The reasoning is stored locally so
/// the thinking block survives a reload, but OpenAI-compatible endpoints
/// reject unknown message fields — the model must never see it.
fn strip_reasoning(body: &mut Value) {
    let Some(messages) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return;
    };
    for msg in messages {
        if let Some(obj) = msg.as_object_mut() {
            obj.remove("reasoning");
        }
    }
}

/// The content of a chat message.
///
/// OpenAI-compatible: either a plain string, or a list of content parts
/// (text + images). The Albert API accepts both; vision-capable models see
/// the images, text-only models ignore them (or reject them, see
/// `deepseek-v4-flash-0731`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    /// Plain text content.
    Text(String),
    /// A list of content parts (text and/or images).
    Parts(Vec<ContentPart>),
}

impl Content {
    /// The plain-text representation of this content (used for token
    /// estimation, tree titles, summaries, ...). Images are represented by a
    /// short placeholder.
    pub fn as_text(&self) -> String {
        match self {
            Content::Text(s) => s.clone(),
            Content::Parts(parts) => parts
                .iter()
                .map(|p| match p {
                    ContentPart::Text { text } => text.clone(),
                    ContentPart::Image { .. } => "[image]".to_string(),
                })
                .collect::<Vec<_>>()
                .join(" "),
        }
    }
}

impl From<String> for Content {
    fn from(s: String) -> Self {
        Content::Text(s)
    }
}

impl From<&str> for Content {
    fn from(s: &str) -> Self {
        Content::Text(s.to_string())
    }
}

/// A single content part (OpenAI multimodal format).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    /// Plain text.
    #[serde(rename = "text")]
    Text { text: String },
    /// An image, either a URL or a `data:` URI (base64).
    #[serde(rename = "image_url")]
    Image { image_url: ImageUrl },
}

/// The `image_url` part of an image content part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl ImageUrl {
    /// Build an image part from raw bytes and a mime type, embedding the
    /// bytes as a base64 `data:` URI (the format the Albert API accepts).
    pub fn from_bytes(bytes: Vec<u8>, mime: &str) -> Self {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
        ImageUrl {
            url: format!("data:{mime};base64,{b64}"),
            detail: None,
        }
    }
}

/// A chat message in the OpenAI-compatible format.
///
/// `content` is `None` when the message carries `tool_calls` (the model
/// requested tool execution instead of producing text). Messages with
/// `role == "tool"` carry the tool result in `content` and reference the
/// originating call via `tool_call_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Content>,
    /// Tool calls requested by the model (only on `role == "assistant"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Id of the tool call this message answers (only on `role == "tool"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Chain-of-thought / reasoning text emitted by the model before the
    /// visible answer (only on `role == "assistant"`). Persisted so the
    /// thinking block survives a reload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

impl ChatMessage {
    /// The plain-text representation of this message's content (empty when
    /// the message carries tool calls instead of text).
    pub fn content_text(&self) -> String {
        self.content.as_ref().map(|c| c.as_text()).unwrap_or_default()
    }
}

/// A tool declaration sent to the model (OpenAI `tools` array).
#[derive(Debug, Clone, Serialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

/// The `function` part of a tool declaration.
#[derive(Debug, Clone, Serialize)]
pub struct ToolFunction {
    pub name: String,
    pub description: String,
    /// JSON Schema describing the accepted arguments.
    pub parameters: serde_json::Value,
}

/// A tool call requested by the model (OpenAI `tool_calls` array).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolCallFunction,
}

/// The `function` part of a tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    /// JSON-encoded arguments string (NOT an object) — must be parsed.
    pub arguments: String,
}

/// Request body for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    pub stream: bool,
}

/// A single streaming chunk from the Albert API (SSE `data:` payload).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct ChatChunk {
    pub id: Option<String>,
    pub object: Option<String>,
    pub choices: Vec<ChunkChoice>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct ChunkChoice {
    pub index: Option<u32>,
    pub delta: Option<Delta>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct Delta {
    pub role: Option<String>,
    pub content: Option<String>,
    /// Chain-of-thought deltas (vLLM `reasoning` field). Some models emit
    /// reasoning tokens before the visible answer.
    pub reasoning: Option<String>,
    /// Tool-call deltas. `function.arguments` arrives fragmented across
    /// chunks and must be concatenated per `index` before parsing.
    #[serde(default)]
    pub tool_calls: Option<Vec<DeltaToolCall>>,
}

/// A single tool-call delta in a streaming chunk.
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct DeltaToolCall {
    pub index: Option<u32>,
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub tool_type: Option<String>,
    pub function: Option<DeltaToolCallFunction>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct DeltaToolCallFunction {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// A complete (non-streaming) chat completion response.
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct ChatCompletion {
    pub id: Option<String>,
    pub choices: Vec<CompletionChoice>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct CompletionChoice {
    pub message: Option<CompletionMessage>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct CompletionMessage {
    pub role: Option<String>,
    pub content: Option<String>,
    /// Chain-of-thought produced by the model (non-streaming responses).
    pub reasoning: Option<String>,
    /// Tool calls requested by the model (when it wants to use a tool).
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Token usage reported by the API (non-streaming responses and last chunk).
#[derive(Debug, Clone, Deserialize)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub cost: Option<f64>,
}

/// Environmental impact of a request (energy in kWh, carbon in kgCO2eq).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct EnvironmentalImpacts {
    #[serde(default, rename = "kWh")]
    pub kwh: f64,
    #[serde(default, rename = "kgCO2eq")]
    pub kg_co2eq: f64,
}

/// A daily usage bucket from `GET /v1/usage`.
#[derive(Debug, Clone, Deserialize)]
pub struct UsageBucket {
    pub start_time: i64,
    pub end_time: i64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub cost: f64,
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub impacts: EnvironmentalImpacts,
}

/// Response of `GET /v1/usage` (list of daily usage buckets).
#[derive(Debug, Clone, Deserialize)]
pub struct UsagesResponse {
    pub data: Vec<UsageBucket>,
}

/// A rate limit for one model (`GET /v1/limits`).
#[derive(Debug, Clone, Deserialize)]
pub struct LimitResponse {
    #[serde(rename = "type")]
    pub limit_type: String,
    pub value: Option<u64>,
    pub remaining: u64,
}

/// Limits of one model (`GET /v1/limits`).
#[derive(Debug, Clone, Deserialize)]
pub struct ModelLimitsResponse {
    pub model: String,
    pub limits: Vec<LimitResponse>,
}

/// Response of `GET /v1/limits`.
#[derive(Debug, Clone, Deserialize)]
pub struct LimitsResponse {
    pub data: Vec<ModelLimitsResponse>,
}

/// A model entry from `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default)]
    pub object: Option<String>,
    #[serde(default)]
    pub owned_by: Option<String>,
    #[serde(default)]
    #[serde(rename = "type")]
    pub model_type: Option<String>,
    #[serde(default)]
    pub max_context_length: Option<u64>,
    #[serde(default)]
    pub aliases: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelsResponse {
    pub data: Vec<ModelEntry>,
}

/// Capabilities of a model, discovered by probing the API.
///
/// The Albert API's `type` field only distinguishes the router type
/// (`text-generation`, `automatic-speech-recognition`, ...) — it does **not**
/// say whether a chat model can actually see images. Vision is probed by
/// sending a tiny test image and checking whether the model describes it.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// The model can see images sent as OpenAI `image_url` content parts.
    #[serde(default)]
    pub vision: bool,
    /// The model can transcribe audio (whisper-style router).
    #[serde(default)]
    pub audio: bool,
    /// The model supports OpenAI tool calling (`tool_calls`).
    #[serde(default)]
    pub tools: bool,
}

/// A model entry plus its probed capabilities (what `/api/models` returns).
#[derive(Debug, Clone, Serialize)]
#[allow(dead_code)] // kept for documentation; the handler builds the JSON inline
pub struct ModelWithCapabilities {
    #[serde(flatten)]
    pub model: ModelEntry,
    pub capabilities: ModelCapabilities,
}

/// A transcription result from `POST /v1/audio/transcriptions`.
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)] // fields mirror the API response schema
pub struct Transcription {
    pub id: Option<String>,
    pub text: String,
    pub model: Option<String>,
}

/// Errors that can occur while talking to the Albert API.
#[derive(Debug)]
pub enum AlbertError {
    /// The API key is missing or invalid (401).
    Unauthorized,
    /// Rate limit or quota exceeded (429).
    RateLimited,
    /// The model is busy (503).
    Busy,
    /// The model name is unknown (404).
    ModelNotFound,
    /// Any other HTTP error.
    Http(StatusCode, String),
    /// Transport-level error (network, timeout, ...).
    Transport(String),
}

impl std::fmt::Display for AlbertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AlbertError::Unauthorized => write!(f, "invalid or missing API key (401)"),
            AlbertError::RateLimited => write!(f, "rate limit or quota exceeded (429)"),
            AlbertError::Busy => write!(f, "the model is busy, try again later (503)"),
            AlbertError::ModelNotFound => write!(f, "unknown model (404)"),
            AlbertError::Http(code, body) => write!(f, "Albert API error {code}: {body}"),
            AlbertError::Transport(msg) => write!(f, "network error: {msg}"),
        }
    }
}

impl std::error::Error for AlbertError {}

/// Client for the Albert API (OpenAI-compatible).
#[derive(Debug, Clone)]
pub struct AlbertClient {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl AlbertClient {
    pub fn new(config: &Config) -> Self {
        AlbertClient {
            http: reqwest::Client::new(),
            base_url: config.albert_base_url.trim_end_matches('/').to_string(),
            api_key: config.albert_api_key.clone(),
        }
    }

    /// List available models.
    pub async fn list_models(&self) -> Result<Vec<ModelEntry>, AlbertError> {
        let resp = self
            .http
            .get(format!("{}/models", self.base_url))
            .bearer_auth(&self.api_key)
            .send()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            return Err(self
                .map_error(status, resp.text().await.unwrap_or_default())
                .await);
        }

        let body: ModelsResponse = resp
            .json()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;
        Ok(body.data)
    }

    /// Fetch daily usage buckets for the current user (`GET /v1/usage`).
    ///
    /// `start_time` / `end_time` are Unix timestamps (seconds). The API
    /// returns one bucket per day, with token counts, cost, request count and
    /// environmental impacts (kWh, kgCO2eq). Pass `model` to filter on a
    /// specific router model name. The API caps each page at 100 buckets —
    /// pass `offset` to page through longer periods.
    pub async fn get_usage(
        &self,
        start_time: i64,
        end_time: i64,
        model: Option<&str>,
        offset: u64,
    ) -> Result<Vec<UsageBucket>, AlbertError> {
        let mut query = vec![
            ("start_time", start_time.to_string()),
            ("end_time", end_time.to_string()),
            ("limit", "100".to_string()),
            ("offset", offset.to_string()),
        ];
        if let Some(model) = model {
            query.push(("model", model.to_string()));
        }
        let resp = self
            .http
            .get(format!("{}/usage", self.base_url))
            .bearer_auth(&self.api_key)
            .query(&query)
            .send()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            return Err(self
                .map_error(status, resp.text().await.unwrap_or_default())
                .await);
        }

        let body: UsagesResponse = resp
            .json()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;
        Ok(body.data)
    }

    /// Fetch the current user's rate limits per model (`GET /v1/limits`).
    pub async fn get_limits(&self) -> Result<Vec<ModelLimitsResponse>, AlbertError> {
        let resp = self
            .http
            .get(format!("{}/limits", self.base_url))
            .bearer_auth(&self.api_key)
            .send()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            return Err(self
                .map_error(status, resp.text().await.unwrap_or_default())
                .await);
        }

        let body: LimitsResponse = resp
            .json()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;
        Ok(body.data)
    }

    /// Send a chat request and return the streamed chunks as an SSE-parsed stream.
    ///
    /// The returned stream yields parsed `ChatChunk`s. The final `data: [DONE]`
    /// marker is consumed and not yielded.
    pub async fn chat_stream(
        &self,
        request: ChatRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<ChatChunk, AlbertError>> + Send>>, AlbertError>
    {
        let mut body =
            serde_json::to_value(&request).map_err(|e| AlbertError::Transport(e.to_string()))?;
        body["stream"] = Value::Bool(true);
        strip_reasoning(&mut body);

        let resp = self
            .http
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            return Err(self
                .map_error(status, resp.text().await.unwrap_or_default())
                .await);
        }

        let byte_stream = resp.bytes_stream();
        let stream = futures_util::stream::unfold(
            (byte_stream, String::new()),
            |(mut byte_stream, mut buffer)| async move {
                let mut out = Vec::new();
                while let Some(chunk) = byte_stream.next().await {
                    match chunk {
                        Ok(bytes) => {
                            buffer.push_str(&String::from_utf8_lossy(&bytes));
                            // SSE events are separated by a blank line.
                            while let Some(pos) = buffer.find("\n\n") {
                                let event = buffer[..pos].to_string();
                                buffer.drain(..pos + 2);
                                for line in event.lines() {
                                    if let Some(data) = line.strip_prefix("data:") {
                                        let data = data.trim();
                                        if data == "[DONE]" {
                                            continue;
                                        }
                                        match serde_json::from_str::<ChatChunk>(data) {
                                            Ok(chunk) => out.push(Ok(chunk)),
                                            Err(e) => out.push(Err(AlbertError::Transport(
                                                format!("failed to parse chunk: {e}"),
                                            ))),
                                        }
                                    }
                                }
                            }
                            if !out.is_empty() {
                                return Some((
                                    futures_util::stream::iter(out),
                                    (byte_stream, buffer),
                                ));
                            }
                        }
                        Err(e) => {
                            out.push(Err(AlbertError::Transport(e.to_string())));
                            return Some((futures_util::stream::iter(out), (byte_stream, buffer)));
                        }
                    }
                }
                None
            },
        )
        .flatten();

        Ok(Box::pin(stream))
    }

    /// Send a chat request and return the complete (non-streaming) response.
    ///
    /// Used for cheap helper calls (planning, history summarization) where
    /// streaming is not needed.
    pub async fn chat(&self, request: ChatRequest) -> Result<ChatCompletion, AlbertError> {
        let mut body =
            serde_json::to_value(&request).map_err(|e| AlbertError::Transport(e.to_string()))?;
        body["stream"] = Value::Bool(false);
        strip_reasoning(&mut body);

        let resp = self
            .http
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            return Err(self
                .map_error(status, resp.text().await.unwrap_or_default())
                .await);
        }

        resp.json()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))
    }

    /// Probe whether a chat model can actually see images.
    ///
    /// Sends a tiny, distinctive test image (left half blue, right half red)
    /// and asks the model to name the two colors. A model that sees the image
    /// answers "blue" and "red"; a blind model either refuses ("I can't see
    /// images") or hallucinates. The probe is cheap (a few hundred tokens).
    pub async fn probe_vision(&self, model: &str) -> bool {
        // A valid 2x2 PNG: left pixel blue, right pixel red. Tiny enough to
        // embed inline without any external dependency.
        const TINY_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEUlEQVR4nGNgYPj/nwEEQBQAG/ID/cGbeFoAAAAASUVORK5CYII=";
        let image_url = format!("data:image/png;base64,{TINY_PNG_B64}");

        let request = ChatRequest {
            model: model.to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(Content::Parts(vec![
                    ContentPart::Text {
                        text: "This image has two halves of different colors. Name the two colors, left and right. Answer exactly: left=..., right=...".to_string(),
                    },
                    ContentPart::Image {
                        image_url: ImageUrl {
                            url: image_url,
                            detail: None,
                        },
                    },
                ])),
                tool_calls: None,
                tool_call_id: None,
                reasoning: None,
            }],
            temperature: Some(0.0),
            max_tokens: Some(32),
            tools: None,
            stream: false,
        };

        match self.chat(request).await {
            Ok(completion) => {
                let answer = completion
                    .choices
                    .first()
                    .and_then(|c| c.message.as_ref())
                    .and_then(|m| m.content.clone())
                    .unwrap_or_default()
                    .to_lowercase();
                // A model that actually saw the image names both colors.
                answer.contains("blue") && answer.contains("red")
            }
            Err(e) => {
                tracing::debug!("vision probe for '{model}' failed: {e}");
                false
            }
        }
    }

    /// Probe whether a chat model supports tool calling.
    ///
    /// Sends a trivial request with a `describe_image`-shaped tool declared
    /// and asks the model to call it. A model that supports tools responds
    /// with `tool_calls`; one that doesn't either ignores the `tools` field
    /// or errors out. The probe is cheap (a few tokens).
    pub async fn probe_tools(&self, model: &str) -> bool {
        let request = ChatRequest {
            model: model.to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(
                    "Call the describe_image tool with image='data:image/png;base64,AAAA'."
                        .to_string()
                        .into(),
                ),
                tool_calls: None,
                tool_call_id: None,
                reasoning: None,
            }],
            temperature: Some(0.0),
            max_tokens: Some(64),
            tools: Some(vec![Tool {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: "describe_image".to_string(),
                    description: "Describe an image".to_string(),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "image": { "type": "string" }
                        },
                        "required": ["image"]
                    }),
                },
            }]),
            stream: false,
        };

        match self.chat(request).await {
            Ok(completion) => completion
                .choices
                .first()
                .and_then(|c| c.message.as_ref())
                .and_then(|m| m.tool_calls.as_ref())
                .is_some_and(|calls| !calls.is_empty()),
            Err(e) => {
                tracing::debug!("tools probe for '{model}' failed: {e}");
                false
            }
        }
    }

    /// Transcribe an audio file using the whisper router.
    ///
    /// `POST /v1/audio/transcriptions` expects a multipart form with the file
    /// and the model id (`whisper-large-v3`).
    pub async fn transcribe_audio(
        &self,
        bytes: Vec<u8>,
        filename: &str,
        mime: &str,
        model: &str,
    ) -> Result<Transcription, AlbertError> {
        let boundary = format!("----appia{}", uuid::Uuid::new_v4().simple());
        let mut body = Vec::new();
        let push = |body: &mut Vec<u8>, s: &str| body.extend_from_slice(s.as_bytes());

        push(&mut body, &format!("--{boundary}\r\n"));
        push(
            &mut body,
            &format!(
                "Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            ),
        );
        push(&mut body, &format!("Content-Type: {mime}\r\n\r\n"));
        body.extend_from_slice(&bytes);
        push(&mut body, "\r\n");
        push(&mut body, &format!("--{boundary}\r\n"));
        push(
            &mut body,
            "Content-Disposition: form-data; name=\"model\"\r\n\r\n",
        );
        push(&mut body, model);
        push(&mut body, &format!("\r\n--{boundary}--\r\n"));

        let resp = self
            .http
            .post(format!("{}/audio/transcriptions", self.base_url))
            .bearer_auth(&self.api_key)
            .header(reqwest::header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
            .body(body)
            .send()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            return Err(self
                .map_error(status, resp.text().await.unwrap_or_default())
                .await);
        }

        resp.json()
            .await
            .map_err(|e| AlbertError::Transport(e.to_string()))
    }

    async fn map_error(&self, status: StatusCode, body: String) -> AlbertError {
        match status {
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => AlbertError::Unauthorized,
            StatusCode::TOO_MANY_REQUESTS => AlbertError::RateLimited,
            StatusCode::SERVICE_UNAVAILABLE => AlbertError::Busy,
            StatusCode::NOT_FOUND => AlbertError::ModelNotFound,
            _ => AlbertError::Http(status, body),
        }
    }
}
