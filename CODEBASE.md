# app_ia — Codebase Navigation Map

> **Purpose**: let a fresh chat session jump straight to the right file/function for an edit,
> without re-reading the whole codebase. Read this file first, then open only the files listed
> under the task you want to do.

## TL;DR — architecture

Rust **axum 0.8** server + vanilla JS frontend (no build step). OpenAI-compatible chat client
for the French government **Albert API**.

```
Browser (static/index.html + app.js + style.css)
   │  fetch /api/* (SSE stream for /api/chat)
   ▼
routes.rs  ← all HTTP handlers, AppState, router, auth, SSE orchestration
   │
   ├── albert.rs   — AlbertClient (HTTP to Albert API), Content/ChatMessage/ChatRequest/ChatChunk types,
   │                 ModelCapabilities, vision probe, whisper transcription
   ├── agents.rs   — ModelPool (failover), ThinkingAgent (cheap model), compact_history, draft_plan, summarize_folder,
   │                 AgentState.capabilities (per-model capability map)
   ├── prompt.rs   — build_system_message / build_messages (system prompt assembly)
   ├── context.rs  — ContextStore (user system prompts, markdown files in contexts/)
   ├── history.rs  — HistoryStore (folders + conversations + rolling summary, JSON in history/)
   ├── search.rs   — SearchClient (DuckDuckGo web search + fetch_page for reading web pages)
   ├── tools.rs    — ToolRegistry (describe_image, read_text_file, search_web, fetch_url)
   └── config.rs   — Config from .env
main.rs — wires everything into AppState, starts server
```

**Data flow of one chat request** (`POST /api/chat` → SSE):
1. `routes.rs::chat` (line 134) — auth check → load/create folder → new-vs-ongoing conversation
2. New chat → `agents.rs::summarize_folder` (line 252) refreshes folder rolling summary
3. Optional web search (`search.rs`), optional planner (`agents.rs::draft_plan` line 217)
4. `prompt.rs::build_messages` (line 62) assembles system + history
5. `agents.rs::compact_history` (line 164) if over context budget
6. `routes.rs::stream_with_failover` (line 404) opens SSE stream, rotates models on 429/503
7. On stream end, assistant reply appended to conversation via `HistoryStore::append_message`

## File map (line numbers current as of 2026-12)

| File | Size | What lives there |
|---|---|---|
| `src/routes.rs` | ~900 lines | All HTTP handlers, `AppState` (27), `router()` (37), `ChatBody` (65), `chat()` (134), `list_tools` (447), `models()` (470, includes capabilities), `get_usage` (505, proxies Albert `/v1/usage` + `/v1/limits`, aggregates per model), `upload()` (508, image/audio), folder/tree handlers (538–674), `check_access` (685), error→status mappers (708–734) |
| `src/agents.rs` | ~620 lines | `ModelPool` (26), `ThinkingAgent` (102), `estimate_tokens` (149), `compact_history` (166), `draft_plan` (219), `summarize_folder` (254), `run_agent_loop` (414, tool error recovery), `AgentState` (560, `capabilities` map, `set_capabilities`) |
| `src/albert.rs` | ~620 lines | API types: `Content` (18, enum Text/Parts), `ContentPart` (59, text/image_url), `ImageUrl` (70), `ChatMessage` (91), `ChatRequest` (19), `ChatChunk` (32), `Delta` (49), `Usage` (84), `EnvironmentalImpacts` (255, kWh/kgCO2eq), `UsageBucket` (262), `UsagesResponse` (277), `LimitResponse` (283), `ModelLimitsResponse` (291), `LimitsResponse` (298), `ModelEntry` (93), `ModelCapabilities` (199), `ModelWithCapabilities` (214), `Transcription` (223), `AlbertError` (115), `AlbertClient` (147, incl. `get_usage` ~line 430 and `get_limits` ~line 477), `probe_vision` (416), `transcribe_audio` (466) |
| `src/history.rs` | ~380 lines | `Conversation` (10), `FolderSummary` (21), `Folder` (28), `HistoryStore` (144), `HistoryError` (121), `ToolExecution` (debug trace of tool calls) |
| `src/prompt.rs` | ~130 lines | `build_system_message` (13), `build_messages` (62) |
| `src/context.rs` | ~130 lines | `Context` (6), `ContextStore` (38), `DEFAULT_CONTEXT` (112) |
| `src/search.rs` | ~430 lines | `SearchClient` (13), `parse_results` (107), `parse_instant_answer` (182), `fetch_page` (web page reading + SSRF guard) |
| `src/tools.rs` | ~700 lines | `ToolRegistry` (30), `describe_image` (90), `read_text_file` (200), `search_web` (280), `fetch_url` (340), `declarations_for` (77) |
| `src/config.rs` | ~60 lines | `Config` (5), `Config::from_env` (23) |
| `src/main.rs` | ~50 lines | module decls, `main()` (21), AppState wiring |
| `static/index.html` | ~120 lines | topbar (incl. 📊 link to usage page), sidebar (file tree), chat area, composer (incl. 🧰 tools menu), dialogs |
| `static/app.js` | ~1450 lines | all frontend logic (see section map below) |
| `static/usage.html` | ~60 lines | usage dashboard page: summary cards, 5 barplot canvases (tokens/cost/energy/CO₂/requests), rate limits |
| `static/usage.js` | ~300 lines | usage page logic: fetch `/api/usage`, native-canvas barplots (`drawBarChart`), summary cards, limits bars, period selector (7/30/90/365 days, persisted in localStorage) |
| `static/style.css` | ~950 lines | dark + light themes (CSS vars), sidebar/tree styles, chat bubbles, tools menu, usage page (`.usage-*`) |

## Task → file/function lookup

### Backend edits

| I want to… | Open | Edit |
|---|---|---|
| Add/change an HTTP endpoint | `src/routes.rs` | register in `router()` (37); write handler near siblings (524–660); add error mapping in `status_for_*` (694–720) |
| Change usage dashboard (barplots, period, limits) | `static/usage.html` + `static/usage.js` + `src/routes.rs` | page markup, `drawBarChart` in usage.js, `get_usage` handler (routes.rs 505) |
| Change chat request/response shape | `src/routes.rs` | `ChatBody` (65), `SseEvent` enum (96), `chat()` (134) |
| Change model capabilities (vision/audio/tools) | `src/albert.rs` + `src/main.rs` | `ModelCapabilities` (199), `probe_vision` (416), `transcribe_audio` (466); probe loop in `main.rs` (48) |
| Change file upload handling (image/audio) | `src/routes.rs` | `upload()` (494); `ImageUrl::from_bytes` in `albert.rs` (70) |
| Change SSE events sent to browser | `src/routes.rs` | `SseEvent` enum (96) + the `stream.map` block inside `chat()` (330) |
| Change model failover/cooldown | `src/agents.rs` | `ModelPool` (24), `stream_with_failover` in `routes.rs` (404) |
| Change the cheap-model prompts (planner/summarizer) | `src/agents.rs` | `draft_plan` (217), `summarize_folder` (252), `compact_history` (164) |
| Change system prompt assembly / context injection | `src/prompt.rs` | `build_system_message` (13), `build_messages` (62) |
| Change folder/conversation storage | `src/history.rs` | `Folder` (28), `HistoryStore` (144); handlers in `routes.rs` (524–660) |
| Change rolling-summary logic | `src/agents.rs` + `src/history.rs` | `summarize_folder` (252), `Folder::conversations_after` (history.rs ~line 100), pointer logic in `chat()` (routes.rs 184) |
| Change web search provider/parsing | `src/search.rs` | `SearchClient::search` (17), `parse_results` (107), `parse_instant_answer` (182), `fetch_page` (page reading) |
| Add/change a tool (search_web, fetch_url, ...) | `src/tools.rs` | `ToolRegistry::new` (30), tool fns + handlers |
| Filter which tools the model may call | `src/tools.rs` + `src/routes.rs` | `declarations_for` (tools.rs 77), `ChatBody.tools` (routes.rs 96), `list_tools` (routes.rs 447) |
| Change contexts (user system prompts) | `src/context.rs` | `ContextStore` (38) |
| Add/remove env var | `src/config.rs` | `Config` (5) + `from_env` (23); document in `README.md` table |
| Change API client (headers, retries, streaming) | `src/albert.rs` | `AlbertClient` (147), `chat_stream` (~line 190) |
| Change auth | `src/routes.rs` | `check_access` (671) |
| Change startup wiring | `src/main.rs` | `main()` (21) |

### Frontend edits

| I want to… | Open | Edit |
|---|---|---|
| Change layout / add UI element | `static/index.html` | topbar, `.layout` (sidebar + chat), composer, dialogs |
| Change chat send/stream handling | `static/app.js` | `sendMessage()` (146), SSE parsing loop (~line 230) |
| Change file tree sidebar | `static/app.js` | `renderTree()` (307), `openConversation()` (385), `deleteConversation()` (440), `refreshTree()` (279); CSS `.sidebar`/`.tree*` in `style.css` |
| Change folder create/delete dialog | `static/app.js` | `openFolderDialog()` (457), `createFolderFromDialog()` (470), `deleteFolderFromDialog()` (486) |
| Change markdown rendering | `static/app.js` | `renderMarkdown()` (76), `renderMermaid()` (92); vendored libs `static/vendor/marked.min.js`, `static/vendor/mermaid.min.js` |
| Change styling | `static/style.css` | CSS vars at top (`:root` + `:root[data-theme="light"]`), sidebar/tree (~line 30–180), chat bubbles (~line 240) |
| Change context dialog | `static/app.js` | `openContextDialog()` (504), `saveContextFromDialog()` (512), `deleteContextFromDialog()` (530) |
| Change init / event listeners | `static/app.js` | `init()` (825) |
| Change tools selection menu (🧰) | `static/app.js` + `static/index.html` + `static/style.css` | `loadTools()` / `renderToolsMenu()` / `updateToolsToggle()` in app.js; `.tools-menu`/`.tools-dropdown` in style.css; composer HTML in index.html |
| Change stop-generation behavior | `static/app.js` | `sendMessage()` (269), `setBusy()` (~290), send-button click handler in `init()` (~825) |
| Change model capability badges / upload availability | `static/app.js` | `capabilityBadges()` (200), `loadModels()` (209), `updateUploadAvailability()` (235) |
| Change file attachments (image/audio) | `static/app.js` | `renderAttachments()` (434), `clearAttachments()` (472), `handleFile()` (478); composer HTML in `index.html` |
| Change tool-execution debug view (arguments + result dialog) | `static/app.js` + `static/index.html` + `static/style.css` | `openToolDialog()` (425), `renderPersistedToolExecutions()` (455), `summarizeToolArgs()` (498), `state.toolExecutions`; `#tool-dialog` in index.html; `.tool-dialog*`/`.tool-status*` in style.css |

## Conventions (follow these when editing)

- **Error handling**: each store has its own error enum (`HistoryError`, `ContextError`, `AlbertError`)
  with `Display` impl; map to HTTP status via `status_for_*` helpers in `routes.rs` (694–720).
  Handlers return `Response` (not `Result`) and use `err_response(status, msg)` (690).
- **Auth**: every `/api/*` handler starts with `if let Err(resp) = check_access(&state, &headers) { return resp; }`.
- **Persistence**: file-based, one file per entity. `ContextStore` = `.md` files in `contexts/`;
  `HistoryStore` = `.json` files in `history/`. Both validate names via a `path_for` safe-name check
  (rejects empty, `/`, `\`, `..`, control chars).
- **HistoryStore locking**: `std::sync::Mutex<()>` guards read-modify-write; use `lock_guard()` helper.
  Never hold the lock across an await point (all store ops are sync).
- **Tests**: unit tests in `#[cfg(test)] mod tests` at the bottom of each file; use `tempfile::tempdir()`
  for store tests. Run: `cargo test`.
- **Streaming**: SSE via `Sse::new(stream).keep_alive(...)`; events are `SseEvent` variants
  (`delta`/`thinking`/`tool_call`/`tool_result`/`done`/`error`). The `done` event carries
  `conversation_id`.
- **Tools**: the model can call `describe_image`, `read_text_file`, `search_web`, `fetch_url`.
  The user picks which tools are enabled via the 🧰 menu in the composer (loaded from
  `GET /api/tools`). The chat body sends `tools`: `null` (all), `[]` (none), or a list of
  names; `ToolRegistry::declarations_for` (tools.rs) filters the declarations accordingly.
  When a tool fails, `run_agent_loop` (agents.rs) wraps the error in a recoverable message
  ("ERREUR du tool ... (récupérable)") that tells the model to retry with corrected
  arguments, try another tool, or answer directly — the system prompt (prompt.rs) reinforces
  this. Tool results are fed back as `role: "tool"` messages with `tool_call_id`; the loop
  runs up to `MAX_TOOL_ITERATIONS` iterations (default 20, env `MAX_TOOL_ITERATIONS`). The
  limit can be overridden per message via `max_tool_iterations` in the chat body (clamped to
  1..=100); the 🧰 menu exposes it as an editable "Max tool rounds" number input (persisted in
  localStorage).
- **Tool execution debug trace**: every tool execution (name, exact JSON arguments the model
  sent, ok flag, full result text, timestamp) is recorded in `ToolExecution` (history.rs) and
  persisted on the conversation as `tool_executions` (via `HistoryStore::add_tool_execution`,
  called from `chat()` in routes.rs). `run_agent_loop` (agents.rs) returns the executions list;
  routes.rs tags each with `assistant_index` (the index of the assistant reply that triggered
  it, computed from `body.messages.len()` BEFORE `build_messages` moves the vec). The SSE
  `tool_result` event carries `{name, ok, arguments, summary}` so the live UI can show the
  exact request. In the frontend, tool lines are clickable (`.tool-status-line.clickable`) and
  open `#tool-dialog` (`openToolDialog()` in app.js) showing the pretty-printed arguments and
  the full result — a debug view of what was sent to the tool and what came back. Persisted
  executions are re-attached to their assistant message on load by
  `renderPersistedToolExecutions()` (groups `state.toolExecutions` by `assistant_index`).
- **Inner thinking**: `reasoning` deltas from the model are ALWAYS streamed as `thinking` SSE
  events (no `show_thinking` toggle — removed). The frontend shows the thinking block live while
  streaming, then collapses it to a small 💭 icon (`collapseThinking()` in `app.js`); clicking it
  expands again (`expandThinking()`). CSS: `.thinking.collapsed-icon .thinking-toggle`.
  The reasoning is ALSO persisted: `accumulate_stream` (agents.rs) accumulates the reasoning
  deltas and returns them; `run_agent_loop` concatenates them across rounds and returns them;
  routes.rs stores them on the assistant `ChatMessage` as `reasoning` (only when non-empty).
  On load, `addMessage(..., {reasoning})` renders a collapsed 💭 block via `addThinkingBlock()`
  so the thinking survives a reload. The `reasoning` field is stripped from the request body
  before it is sent to the model (`strip_reasoning` in albert.rs) — OpenAI-compatible endpoints
  reject unknown message fields.
- **Usage dashboard**: `GET /api/usage?days=N` (routes.rs `get_usage`, N clamped 1..=365, default
  30) proxies the Albert API: it calls `GET /v1/usage` **once per model** (the API only returns
  daily buckets, filtered by the `model` query param) and aggregates tokens/cost/requests/kWh/
  kgCO2eq per model, plus `GET /v1/limits` for rate limits (best effort). The frontend page
  `static/usage.html` (linked from the topbar 📊 button) renders summary cards + 5 native-canvas
  barplots (tokens, cost, energy, CO₂, requests) and rate-limit bars. No chart library — canvas
  drawing lives in `drawBarChart()` in `static/usage.js`.
- **Auto-scroll**: while streaming, the chat only auto-scrolls when the user is already near the
  bottom (`isNearBottom()`, 80px tolerance). Scrolling up disables auto-scroll so streaming never
  yanks the view down; a floating `#jump-latest` "↓" button appears (`.jump-latest.visible`) and
  clicking it jumps to the bottom and re-enables auto-scroll. Sending a new message re-enables it.
  `clearChat()` wipes the chat but keeps the button (never use `chatEl.innerHTML = ""` — it would
  remove the button, which lives inside `#chat`).
- **Multimodal content**: `ChatMessage.content` is a `Content` enum (`Text(String)` or `Parts(Vec<ContentPart>)`).
  `ContentPart` is `{type: "text"}` or `{type: "image_url"}` (OpenAI format). `Content::as_text()`
  flattens parts to a string (`[image]` placeholder) for token estimation / summaries.
- **Model capabilities**: `ModelCapabilities { vision, audio, tools }` probed at startup in `main.rs`.
  Vision is probed by sending a tiny 2×2 PNG (left blue, right red) and checking the answer contains
  both "blue" and "red". Audio models (`automatic-speech-recognition`, i.e. whisper) are assigned
  `audio: true` statically (no probe). Capabilities are exposed in `GET /api/models` and shown as
  badges (👁/🎤/🛠) in the model dropdown.
- **File upload**: `POST /api/upload` (multipart, field `file`). Images → base64 data URI
  (`{kind:"image", data_url}`); audio (mp3/wav/m4a/ogg/flac) → whisper transcription
  (`{kind:"audio", text}`). The frontend sends images as `image_url` parts and audio as a
  `[Transcription of <file>]:` text part. Upload button is disabled for non-vision models
  (audio-only still allowed).
- **Stop generation**: frontend-only. While streaming, the Send button becomes a Stop button;
  clicking it calls `AbortController.abort()` on the `/api/chat` fetch. The browser closes the
  SSE connection, axum drops the stream, and the reqwest request to Albert is cancelled (generation
  actually stops upstream). The partial reply is NOT persisted (the `once` persist future is
  dropped), matching the error-path behavior. The partial text stays visible with a
  "⏹ Stopped" marker and the user message is rolled back so a retry doesn't duplicate it.
- **Frontend**: no framework, no build step. `state` object at top of `app.js` holds all UI state.
  Server is source of truth for history (no localStorage persistence of chats).
- **Markdown rendering**: assistant bubbles are rendered with `marked` (GFM, `breaks: true`)
  via `renderMarkdown()`; raw HTML in model output is escaped (XSS-safe), links get
  `target="_blank" rel="noopener"` with a safe-scheme check. Fenced ```mermaid blocks are
  rendered to SVG by `renderMermaid()` (mermaid v10, `securityLevel: "strict"`). The render id
  passed to `mermaid.render()` must NOT match the holder element's id — mermaid deletes its temp
  element by id after rendering, which would remove the holder. `mermaid.render()` is NOT safe
  for concurrent calls (shared internal state corrupts output), so renders go through a global
  promise queue (`enqueueMermaidRender`). Failed renders append a `<div id="d{renderId}">` error
  wrapper to `<body>`; `renderMermaid()` cleans up any that aren't referenced by a live diagram.
  All libs are vendored in `static/vendor/` (no CDN, works offline).
- **LaTeX math**: `renderMarkdown()` calls `normalizeMath()` BEFORE `marked.parse()` — models
  often emit display math as `[` / `]` on their own lines, or multiline `\[...\]` / `\(...\)`;
  `breaks: true` would turn those newlines into `<br>` and split the math across text nodes,
  breaking KaTeX auto-render. `normalizeMath()` collapses each block to a single line
  (`\[...\]`→`$$...$$`, own-line `[`/`]`→`$$...$$`, `\(...\)`→`$...$`); unclosed (streaming)
  blocks are left untouched. Then `renderMath()` runs KaTeX `renderMathInElement` with
  delimiters for `$$`, `\[`, `\(`, `$`, and `\begin{equation|align|alignat|gather|CD}`.
  KaTeX is vendored in `static/vendor/katex/` (js + css + woff2 fonts).
- **Day / night mode**: all colors are CSS custom properties in `:root` (dark defaults) with
  light overrides in `:root[data-theme="light"]`. The theme is applied by setting
  `data-theme` on `<html>` (`applyTheme()` in `app.js`), persisted in `localStorage` under
  `theme`, and defaults to the OS `prefers-color-scheme` on first visit. The 🌙/☀️ button
  lives in the topbar `.controls` (`#theme-toggle`). Mermaid is re-initialized with
  `theme: "dark" | "default"` on toggle, and existing diagrams are re-rendered from their
  stored source (`holder.dataset.source`) so they match the active theme.

## Run / test / verify

```bash
cd app_ia
# server (cwd MUST be app_ia or static files 404):
(cd /Users/theophilemounier/Desktop/git/random_things/app_ia && set -a && source .env && set +a && cargo run 2>&1)
# tests + lint:
cargo test
cargo clippy --all-targets
```

- Server listens on `0.0.0.0:8090` (PORT from `.env`).
- API smoke test: `curl -s http://localhost:8090/api/tree` (folders+conversations),
  `curl -s http://localhost:8090/api/folders` (names).
- Full API reference: `README.md` (endpoints table + `POST /api/chat` body + SSE events).

## Build-artifact cleanup (target/ hygiene)

Cargo never prunes stale artifacts: `target/debug/deps` and `target/debug/incremental`
accumulate old hashed files on every dependency bump / rebuild (this project hit ~2.2 GB
in `target/` with 7,000+ files). `cargo clean` nukes everything including the warm cache,
so we use **`cargo-sweep`** (installed once via `cargo install cargo-sweep --locked`).

- `scripts/clean-target.sh` — default mode runs `cargo sweep --maxsize 1GB`: removes the
  OLDEST artifacts until `target/` is under the cap, so the current build's cache survives.
  `--time` removes artifacts older than 30 days; `--full` falls back to `cargo clean`.
  Tune with `SWEEP_MAXSIZE` / `SWEEP_DAYS` env vars. Falls back to `cargo clean` if
  `cargo-sweep` isn't installed. Preview with `cargo sweep --dry-run --maxsize 1GB`.
- `Makefile` — `make clean` (size cap) / `make clean-time` / `make clean-full` wrap the
  script; also `make run` / `make test` / `make lint` shortcuts.
- Run `make clean` whenever `target/` looks big, or after a dependency bump.

## Gotchas (learned the hard way)

- **`bge-m3` is embeddings-only** → 422 on chat; the failover pool logs this as noise and rotates
  to a text-gen model. Not a bug.
- **Static files only resolve when cwd = `app_ia`** — the terminal tool strips leading `cd`,
  so always use the subshell form above.
- **Conversation ids are `c1, c2, …`** via a monotonic counter in `Folder` (`next_id`), NOT
  timestamps (they collided in tests).
- **Folder summary is injected only on NEW chat** (no `conversation_id` in body). Ongoing chats
  carry their full history. Summary is cached per folder with an `up_to_conversation` pointer;
  no API call when nothing new.
- **On stream error, the assistant reply is NOT persisted**; the browser rolls back the user
  message locally (`state.history.pop()` in `sendMessage`).
- **`MAX_CONTEXT_RATIO`** (default 0.8) triggers `compact_history` when estimated tokens exceed
  budget; token estimate is a ~4 chars/token heuristic (`agents.rs::estimate_tokens`).
- **`ACCESS_TOKEN`** in `.env` enables bearer auth on all `/api/*`; the browser prompts once and
  stores it in localStorage.
- **Vision probing is heuristic**: a model is "vision" only if it answers "blue" AND "red" to the
  2×2 PNG probe. `gpt-oss-120b` and `deepseek-v4-flash-0731` are blind (deepseek returns 400
  "not a multimodal model"); `ministral-3-8b-instruct-2512` and `gemma-4-31b-it` see images.
- **`ContentPart` serialization**: `#[serde(tag = "type")]` with explicit `#[serde(rename = "image_url")]`
  — the OpenAI field is `image_url`, NOT `image`. Using `rename_all = "snake_case"` silently broke
  vision probing (all models returned false).
