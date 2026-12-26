use std::env;

/// Application configuration loaded from environment variables.
#[derive(Debug, Clone)]
pub struct Config {
    /// Albert API key (required).
    pub albert_api_key: String,
    /// Base URL of the Albert API, e.g. `https://albert.api.etalab.gouv.fr/v1`.
    pub albert_base_url: String,
    /// Port the HTTP server listens on.
    pub port: u16,
    /// Optional bearer token required on `/api/*` requests. Empty = disabled.
    pub access_token: String,
    /// Preferred model ids (comma-separated in `MODELS`). Empty = use all
    /// text-generation models exposed by the API.
    pub models: Vec<String>,
    /// Cheap model used for planning and history summarization.
    pub thinking_model: String,
    /// Vision model used by the `describe_image` tool (must see images).
    pub vision_model: String,
    /// OCR model used by the `read_text_file` tool (extracts text from images).
    pub ocr_model: String,
    /// Fraction of the model context window used before compacting history.
    pub max_context_ratio: f32,
    /// Maximum number of tool-call rounds in the agent loop before the model
    /// is forced to answer in plain text.
    pub max_tool_iterations: usize,
}

impl Config {
    /// Load configuration from the environment.
    ///
    /// Panics if `ALBERT_API_KEY` is missing, since the server is useless without it.
    pub fn from_env() -> Self {
        let albert_api_key = env::var("ALBERT_API_KEY")
            .unwrap_or_else(|_| panic!("ALBERT_API_KEY environment variable is required"));
        let albert_base_url = env::var("ALBERT_BASE_URL")
            .unwrap_or_else(|_| "https://albert.api.etalab.gouv.fr/v1".to_string());
        let port = env::var("PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(8080);
        let access_token = env::var("ACCESS_TOKEN").unwrap_or_default();
        let models = env::var("MODELS")
            .map(|s| {
                s.split(',')
                    .map(|m| m.trim().to_string())
                    .filter(|m| !m.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let thinking_model = env::var("THINKING_MODEL")
            .unwrap_or_else(|_| "ministral-3-8b-instruct-2512".to_string());
        let vision_model = env::var("VISION_MODEL")
            .unwrap_or_else(|_| "gemma-4-31b-it".to_string());
        let ocr_model = env::var("OCR_MODEL")
            .unwrap_or_else(|_| "lightonocr-3-4b".to_string());
        let max_context_ratio = env::var("MAX_CONTEXT_RATIO")
            .ok()
            .and_then(|r| r.parse().ok())
            .unwrap_or(0.8);
        let max_tool_iterations = env::var("MAX_TOOL_ITERATIONS")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(20);

        Config {
            albert_api_key,
            albert_base_url,
            port,
            access_token,
            models,
            thinking_model,
            vision_model,
            ocr_model,
            max_context_ratio,
            max_tool_iterations,
        }
    }
}
