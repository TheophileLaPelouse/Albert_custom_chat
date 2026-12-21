use scraper::{Html, Selector};

/// A single web search result.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Client for DuckDuckGo HTML search (no API key required).
#[derive(Debug, Clone)]
pub struct SearchClient {
    http: reqwest::Client,
}

impl SearchClient {
    pub fn new() -> Self {
        SearchClient {
            http: reqwest::Client::builder()
                .user_agent("Mozilla/5.0 (compatible; app_ia/0.1)")
                .build()
                .expect("failed to build HTTP client"),
        }
    }

    /// Search the web and return the top `limit` results.
    ///
    /// Primary: DuckDuckGo HTML endpoint. If it returns no results (e.g. the
    /// endpoint is blocked or served a challenge page), falls back to the
    /// DuckDuckGo Instant Answer API.
    pub async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
        let url = format!("https://html.duckduckgo.com/html/?q={}", urlencode(query));
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("search request failed: {e}"))?;

        if !resp.status().is_success() {
            return Err(format!("search returned HTTP {}", resp.status()));
        }

        let html = resp.text().await.map_err(|e| format!("read body: {e}"))?;
        let results = parse_results(&html, limit);
        if !results.is_empty() {
            return Ok(results);
        }

        // Fallback: Instant Answer API (works even when the HTML endpoint is blocked).
        tracing::debug!("DDG HTML returned no results, trying Instant Answer API");
        self.search_instant_answer(query, limit).await
    }

    async fn search_instant_answer(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>, String> {
        let url = format!(
            "https://api.duckduckgo.com/?q={}&format=json&no_html=1&skip_disambig=1",
            urlencode(query)
        );
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("instant answer request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("instant answer returned HTTP {}", resp.status()));
        }
        let json: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| format!("instant answer parse failed: {e}"))?;

        Ok(parse_instant_answer(&json, limit))
    }
}

impl Default for SearchClient {
    fn default() -> Self {
        Self::new()
    }
}

fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Parse DuckDuckGo HTML search results.
///
/// Each result is a `.result` block containing a `.result__a` link (title + href)
/// and a `.result__snippet` element.
fn parse_results(html: &str, limit: usize) -> Vec<SearchResult> {
    let document = Html::parse_document(html);
    let result_sel = Selector::parse(".result").expect("valid selector");
    let link_sel = Selector::parse(".result__a").expect("valid selector");
    let snippet_sel = Selector::parse(".result__snippet").expect("valid selector");

    let mut results = Vec::new();
    for result in document.select(&result_sel) {
        if results.len() >= limit {
            break;
        }
        let link = result.select(&link_sel).next();
        let snippet = result
            .select(&snippet_sel)
            .next()
            .map(|s| s.text().collect::<String>())
            .unwrap_or_default();

        if let Some(link) = link {
            let title = link.text().collect::<String>();
            let url = link
                .value()
                .attr("href")
                .map(decode_ddg_url)
                .unwrap_or_default();
            if !title.trim().is_empty() && !url.is_empty() {
                results.push(SearchResult {
                    title: title.trim().to_string(),
                    url,
                    snippet: snippet.trim().to_string(),
                });
            }
        }
    }
    results
}

/// DuckDuckGo wraps result URLs in a redirect (`//duckduckgo.com/l/?uddg=<url>`).
fn decode_ddg_url(href: &str) -> String {
    if let Some(pos) = href.find("uddg=") {
        let encoded = &href[pos + 5..];
        let end = encoded.find('&').unwrap_or(encoded.len());
        let encoded = &encoded[..end];
        // Percent-decode
        let bytes = encoded.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'%' if i + 2 < bytes.len() => {
                    if let Ok(byte) = u8::from_str_radix(&encoded[i + 1..i + 3], 16) {
                        out.push(byte);
                        i += 3;
                        continue;
                    }
                    out.push(bytes[i]);
                    i += 1;
                }
                b'+' => {
                    out.push(b' ');
                    i += 1;
                }
                b => {
                    out.push(b);
                    i += 1;
                }
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    } else {
        href.to_string()
    }
}

/// Parse the DuckDuckGo Instant Answer API JSON response.
fn parse_instant_answer(json: &serde_json::Value, limit: usize) -> Vec<SearchResult> {
    let mut results = Vec::new();
    if let Some(abstract_text) = json["AbstractText"].as_str().filter(|s| !s.is_empty()) {
        results.push(SearchResult {
            title: json["Heading"].as_str().unwrap_or("Answer").to_string(),
            url: json["AbstractURL"].as_str().unwrap_or_default().to_string(),
            snippet: abstract_text.to_string(),
        });
    }
    if let Some(related) = json["RelatedTopics"].as_array() {
        for topic in related {
            if results.len() >= limit {
                break;
            }
            if let Some(text) = topic["Text"].as_str().filter(|s| !s.is_empty()) {
                results.push(SearchResult {
                    title: topic["FirstURL"]
                        .as_str()
                        .and_then(|u| u.rsplit('/').next())
                        .unwrap_or("Result")
                        .to_string(),
                    url: topic["FirstURL"].as_str().unwrap_or_default().to_string(),
                    snippet: text.to_string(),
                });
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_results() {
        let html = r#"
        <html><body>
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&amp;rut=abc">Example Page</a>
            <a class="result__snippet" href="...">This is a snippet about example.</a>
          </div>
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fother.org%2Fx">Other Org</a>
            <a class="result__snippet" href="...">Another snippet.</a>
          </div>
        </body></html>
        "#;
        let results = parse_results(html, 5);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Example Page");
        assert_eq!(results[0].url, "https://example.com/page");
        assert_eq!(results[0].snippet, "This is a snippet about example.");
        assert_eq!(results[1].url, "https://other.org/x");
    }

    #[test]
    fn respects_limit() {
        let html = r#"
        <html><body>
          <div class="result"><a class="result__a" href="/l/?uddg=https%3A%2F%2Fa.com">A</a></div>
          <div class="result"><a class="result__a" href="/l/?uddg=https%3A%2F%2Fb.com">B</a></div>
          <div class="result"><a class="result__a" href="/l/?uddg=https%3A%2F%2Fc.com">C</a></div>
        </body></html>
        "#;
        assert_eq!(parse_results(html, 2).len(), 2);
    }

    #[test]
    fn decodes_ddg_urls() {
        assert_eq!(
            decode_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%20b&rut=1"),
            "https://example.com/a b"
        );
        assert_eq!(
            decode_ddg_url("https://plain.example/x"),
            "https://plain.example/x"
        );
    }

    #[test]
    fn parses_instant_answer() {
        let json = serde_json::json!({
            "Heading": "Rust (programming language)",
            "AbstractText": "Rust is a general-purpose programming language.",
            "AbstractURL": "https://en.wikipedia.org/wiki/Rust_(programming_language)",
            "RelatedTopics": [
                {
                    "Text": "Rust is a systems programming language.",
                    "FirstURL": "https://en.wikipedia.org/wiki/Rust_(programming_language)"
                }
            ]
        });
        let results = parse_instant_answer(&json, 5);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Rust (programming language)");
        assert!(results[0].snippet.contains("general-purpose"));
        assert_eq!(
            results[1].url,
            "https://en.wikipedia.org/wiki/Rust_(programming_language)"
        );
    }

    #[test]
    fn instant_answer_respects_limit() {
        let json = serde_json::json!({
            "AbstractText": "x",
            "RelatedTopics": [
                {"Text": "a", "FirstURL": "https://a.example"},
                {"Text": "b", "FirstURL": "https://b.example"},
                {"Text": "c", "FirstURL": "https://c.example"}
            ]
        });
        assert_eq!(parse_instant_answer(&json, 2).len(), 2);
    }
}
