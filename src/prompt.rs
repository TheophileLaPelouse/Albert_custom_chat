use crate::albert::ChatMessage;
use crate::context::DEFAULT_CONTEXT;
use crate::search::SearchResult;

/// Build the system message from a user context plus optional web search
/// results, a planner-drafted plan, and a folder summary.
///
/// The search results are injected as a clearly delimited block so the model
/// can cite them, and instructed to prefer them over its own knowledge. When a
/// plan is provided, the model is asked to follow it. When a folder summary is
/// provided (a new chat in a folder with prior conversations), the model is
/// told to use it as background knowledge about the folder.
pub fn build_system_message(
    context: Option<&str>,
    search_results: &[SearchResult],
    plan: Option<&str>,
    folder_summary: Option<&str>,
) -> String {
    let mut parts = Vec::new();

    let context = context.unwrap_or(DEFAULT_CONTEXT).trim();
    if !context.is_empty() {
        parts.push(context.to_string());
    }

    if !search_results.is_empty() {
        let mut block = String::from(
            "\n\nWeb search results (use these to answer, and cite the source URLs when relevant):\n",
        );
        for (i, r) in search_results.iter().enumerate() {
            block.push_str(&format!(
                "[{i}] {}\n    URL: {}\n    {}\n",
                r.title, r.url, r.snippet
            ));
        }
        parts.push(block);
    }

    if let Some(plan) = plan {
        let plan = plan.trim();
        if !plan.is_empty() {
            parts.push(format!(
                "\n\nA planning agent drafted the following plan. Follow it to answer the user's request:\n{plan}"
            ));
        }
    }

    if let Some(summary) = folder_summary {
        let summary = summary.trim();
        if !summary.is_empty() {
            parts.push(format!(
                "\n\nSummary of previous conversations in this folder (use it as background \
                 knowledge; the user may refer to things discussed earlier):\n{summary}"
            ));
        }
    }

    // File guidance: attached files are referenced in the message as
    // `[Fichier: <filename> (<mime>, id: <id>)]`. The model decides whether
    // to call a tool (e.g. `describe_image`) to read the file; it must not
    // claim to have seen the file's content without calling a tool.
    parts.push(
        "\n\nIf the user attached a file, it is referenced in the message as \
         \"[Fichier: <nom> (<type>, id: <id>)]\". To read the file's content, \
         call the appropriate tool with its id (e.g. describe_image for an \
         image). Do not claim you saw the file's content without calling a tool."
            .to_string(),
    );

    parts.join("")
}

/// Build the full message list for a chat request.
pub fn build_messages(
    history: Vec<ChatMessage>,
    context: Option<&str>,
    search_results: &[SearchResult],
    plan: Option<&str>,
    folder_summary: Option<&str>,
) -> Vec<ChatMessage> {
    let system = build_system_message(context, search_results, plan, folder_summary);
    let mut messages = Vec::with_capacity(history.len() + 1);
    messages.push(ChatMessage {
        role: "system".to_string(),
        content: Some(system.into()),
        tool_calls: None,
        tool_call_id: None,
    });
    messages.extend(history);
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(title: &str, url: &str, snippet: &str) -> SearchResult {
        SearchResult {
            title: title.into(),
            url: url.into(),
            snippet: snippet.into(),
        }
    }

    #[test]
    fn default_context_when_none() {
        let msg = build_system_message(None, &[], None, None);
        assert!(msg.contains("helpful assistant"));
    }

    #[test]
    fn custom_context_used() {
        let msg = build_system_message(Some("You are a chef."), &[], None, None);
        assert!(msg.contains("You are a chef."));
        assert!(!msg.contains("helpful assistant"));
    }

    #[test]
    fn search_results_injected() {
        let results = vec![
            result("Rust", "https://rust-lang.org", "A systems language."),
            result(
                "Axum",
                "https://github.com/tokio-rs/axum",
                "A web framework.",
            ),
        ];
        let msg = build_system_message(Some("You are a chef."), &results, None, None);
        assert!(msg.contains("Web search results"));
        assert!(msg.contains("[0] Rust"));
        assert!(msg.contains("https://rust-lang.org"));
        assert!(msg.contains("[1] Axum"));
    }

    #[test]
    fn plan_injected() {
        let msg = build_system_message(Some("You are a chef."), &[], Some("1. List ingredients"), None);
        assert!(msg.contains("planning agent"));
        assert!(msg.contains("1. List ingredients"));
    }

    #[test]
    fn folder_summary_injected() {
        let msg = build_system_message(
            Some("You are a chef."),
            &[],
            None,
            Some("The user is building a Rust web app."),
        );
        assert!(msg.contains("Summary of previous conversations in this folder"));
        assert!(msg.contains("The user is building a Rust web app."));
    }

    #[test]
    fn empty_folder_summary_omitted() {
        let msg = build_system_message(Some("You are a chef."), &[], None, Some("   "));
        assert!(!msg.contains("Summary of previous conversations"));
    }

    #[test]
    fn messages_include_system_first() {
        let history = vec![ChatMessage {
            role: "user".into(),
            content: Some("hi".into()),
            tool_calls: None,
            tool_call_id: None,
        }];
        let messages = build_messages(history.clone(), Some("ctx"), &[], None, None);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[1].content_text(), "hi");
    }
}
