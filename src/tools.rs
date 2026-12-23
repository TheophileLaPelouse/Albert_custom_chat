use futures_util::future::BoxFuture;
use serde_json::json;

use crate::albert::{
    AlbertClient, ChatMessage, ChatRequest, Content, ContentPart, ImageUrl, Tool, ToolFunction,
};
use crate::config::Config;
use crate::files::FileStore;

/// Context passed to a tool handler at execution time.
pub struct ToolContext<'a> {
    pub albert: &'a AlbertClient,
    pub config: &'a Config,
    /// Store of uploaded files, so tools can read the bytes of a file the
    /// user attached (referenced by id in the message).
    pub files: &'a FileStore,
}

/// A registered tool: its declaration (sent to the model) plus the handler
/// that executes it.
pub struct RegisteredTool {
    pub name: &'static str,
    pub description: &'static str,
    /// JSON Schema of the accepted arguments.
    pub parameters: serde_json::Value,
    /// Executes the tool. Returns the text result that is sent back to the
    /// model as a `role: "tool"` message. An `Err` is also sent back (as an
    /// error message) so the model can recover and retry.
    pub handler: for<'a> fn(
        ToolContext<'a>,
        serde_json::Value,
    ) -> BoxFuture<'a, Result<String, String>>,
}

/// The registry of tools available to the agent loop.
pub struct ToolRegistry {
    tools: Vec<RegisteredTool>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        ToolRegistry {
            tools: vec![describe_image_tool()],
        }
    }

    /// Look up a tool by name.
    pub fn get(&self, name: &str) -> Option<&RegisteredTool> {
        self.tools.iter().find(|t| t.name == name)
    }

    /// All tool declarations, as OpenAI `tools` entries (serializable).
    pub fn declarations(&self) -> Vec<Tool> {
        self.tools
            .iter()
            .map(|t| Tool {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: t.name.to_string(),
                    description: t.description.to_string(),
                    parameters: t.parameters.clone(),
                },
            })
            .collect()
    }

    /// Execute a tool by name with the given JSON arguments.
    pub async fn execute(
        &self,
        name: &str,
        args: serde_json::Value,
        ctx: ToolContext<'_>,
    ) -> Result<String, String> {
        let tool = self
            .get(name)
            .ok_or_else(|| format!("unknown tool: {name}"))?;
        (tool.handler)(ctx, args).await
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// `describe_image` — describe an image using a dedicated vision model
/// (gemma). Any model (even one without vision) can call this tool to
/// "see" an image the user attached.
///
/// The image is referenced by its stored file id (see `FileStore`); the
/// handler reads the bytes and sends them to the vision model.
fn describe_image_tool() -> RegisteredTool {
    RegisteredTool {
        name: "describe_image",
        description: "Décrit une image en utilisant un modèle vision dédié (gemma). \
                      Appelez ce tool quand l'utilisateur a joint une image (référencée \
                      par son id de fichier dans le message) ou demande une description \
                      d'image.",
        parameters: json!({
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "L'id du fichier image stocké (celui indiqué dans le message, ex. [Fichier: ... id: abc123])"
                },
                "question": {
                    "type": "string",
                    "description": "Question ou instruction sur l'image (optionnel)"
                }
            },
            "required": ["file_id"]
        }),
        handler: describe_image_handler,
    }
}

fn describe_image_handler(
    ctx: ToolContext<'_>,
    args: serde_json::Value,
) -> BoxFuture<'_, Result<String, String>> {
    Box::pin(async move {
        let file_id = args
            .get("file_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing 'file_id' argument".to_string())?;
        let question = args
            .get("question")
            .and_then(|v| v.as_str())
            .filter(|q| !q.trim().is_empty())
            .unwrap_or("Décris cette image en détail.");

        // Read the stored file and build a data URL for the vision model.
        let bytes = ctx
            .files
            .read(file_id)
            .map_err(|e| format!("describe_image: cannot read file '{file_id}': {e}"))?;
        let mime = ctx
            .files
            .get(file_id)
            .map(|f| f.mime)
            .unwrap_or_else(|_| "image/png".to_string());
        let image_url = ImageUrl::from_bytes(bytes, &mime).url;

        let request = ChatRequest {
            model: ctx.config.vision_model.clone(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(Content::Parts(vec![
                    ContentPart::Text {
                        text: question.to_string(),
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
            }],
            temperature: Some(0.0),
            max_tokens: Some(512),
            tools: None,
            stream: false,
        };

        let completion = ctx
            .albert
            .chat(request)
            .await
            .map_err(|e| format!("describe_image failed: {e}"))?;
        completion
            .choices
            .first()
            .and_then(|c| c.message.as_ref())
            .and_then(|m| m.content.clone())
            .ok_or_else(|| "describe_image: vision model returned no content".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_has_describe_image() {
        let reg = ToolRegistry::new();
        let tool = reg.get("describe_image").expect("tool registered");
        assert_eq!(tool.name, "describe_image");
        assert!(tool.description.contains("gemma"));
        // The declaration is serializable and has the right shape.
        let api = reg.declarations();
        assert_eq!(api.len(), 1);
        let v = serde_json::to_value(&api[0]).unwrap();
        assert_eq!(v["type"], "function");
        assert_eq!(v["function"]["name"], "describe_image");
        assert!(v["function"]["parameters"]["required"][0] == "file_id");
    }

    #[tokio::test]
    async fn describe_image_rejects_bad_args() {
        let reg = ToolRegistry::new();
        // Missing file_id. The handler validates arguments before touching the
        // network, so a dummy client/config/store is fine.
        let config = Config {
            albert_api_key: "test".into(),
            albert_base_url: "http://localhost:1".into(),
            port: 8080,
            access_token: String::new(),
            models: vec![],
            thinking_model: "test".into(),
            vision_model: "test".into(),
            max_context_ratio: 0.8,
        };
        let dir = tempfile::tempdir().unwrap();
        let files = FileStore::new(dir.path());
        let err = (reg
            .get("describe_image")
            .unwrap()
            .handler)(
                ToolContext {
                    albert: &AlbertClient::new(&config),
                    config: &config,
                    files: &files,
                },
                json!({}),
            )
            .await
            .unwrap_err();
        assert!(err.contains("missing 'file_id'"));
    }
}
