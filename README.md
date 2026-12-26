# Albert Chat

A small, self-hosted chat bot for the French government **Albert API**
([albert.api.etalab.gouv.fr](https://albert.api.etalab.gouv.fr)), written in Rust.

This was written entirely using Albert API as a test project, I do not know how to write rust. The Codebase.md file is used for describing to the model how the code works, for it to be able to work with limited context for the use of smaller AI models.

- **Model choice** — pick any model exposed by the Albert API (dropdown in the UI).
- **Web search** — optional DuckDuckGo search (no API key needed); results are injected into the prompt so the model can cite them.
- **Custom contexts** — save your own system prompts (markdown files on the server, shared across devices).
- **Inner thinking** — the model's chain-of-thought (`reasoning` tokens) is streamed to the UI as a "Thinking" block: visible live while the model thinks, then collapsed to a small 💭 icon you can click to expand.
- **LaTeX math** — `$...$`, `$$...$$`, `\(...\)`, `\[...\]` and `\begin{...}` blocks are rendered with KaTeX (vendored in `static/vendor/katex/`, works offline). LLM display-math shorthand (`[` / `]` on their own lines) is normalized automatically.
- **Day / night mode** — toggle between a light and a dark theme with the 🌙/☀️ button in the top bar. Your choice is saved in `localStorage`; the first visit follows your OS preference. Mermaid diagrams re-render to match the active theme.
- **Deep thinking (multi-agent)** — a cheap planner agent drafts a step-by-step plan that the main model follows (toggle: *Deep thinking*).
- **Rate-limit resilience** — the server keeps a pool of text-generation models; when one returns 429/503 it is put in cooldown and the request is retried on another model (round-robin).
- **Context-window protection** — when the conversation history exceeds the model's context budget, a cheap summarizer agent compacts the older turns into a summary.
- **Folders & conversation history** — conversations are grouped into folders and persisted on the server (JSON files in `history/`). A **file tree sidebar** shows all folders and their conversations; click any conversation to reopen it, hover to delete it. Each folder keeps a **rolling summary** of its past conversations, maintained by the cheap model: when you start a *new* chat in a folder, the summary of everything discussed before is injected into the prompt, so the model has context across chats. The summary is only refreshed when new conversations exist (no API call otherwise), keeping token usage low.
- **Streaming** — responses stream token-by-token (SSE).
- **Works on phone + computer** — the server binds `0.0.0.0`, so you can open it from any device on your LAN.

## Requirements

- Rust (edition 2024) — install via [rustup](https://rustup.rs)
- An Albert API key (see below)

## Getting an Albert API key

1. Go to <https://albert.playground.etalab.gouv.fr> and log in with **ProConnect**.
2. Create a key in the **Keys** section (`/keys`). The key is shown **only once** — copy it immediately.
3. Keys expire after at most **1 year**; create a new one when it expires.

> Access to Albert is currently restricted to French state administrations and
> tutelary bodies. Private companies can request a sandbox by emailing
> albert.api@numerique.gouv.fr.

## Setup & run

```bash
cd app_ia
cp .env.example .env
# edit .env and set ALBERT_API_KEY=sk-...
cargo run --release
```

Then open <http://localhost:8080>.

### Using it from your phone

1. Find your computer's LAN IP, e.g. `ipconfig getifaddr en0` (macOS) or `ip addr` (Linux).
2. Open `http://<your-lan-ip>:8080` on your phone (same Wi-Fi).
3. Optional: set `ACCESS_TOKEN` in `.env` and restart — the server will then require
   `Authorization: Bearer <token>` on all `/api/*` requests. The browser will ask
   for the token once and store it in `localStorage`.

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `ALBERT_API_KEY` | — (required) | Your Albert API key |
| `ALBERT_BASE_URL` | `https://albert.api.etalab.gouv.fr/v1` | Albert API base URL |
| `PORT` | `8080` | HTTP port |
| `ACCESS_TOKEN` | *(empty)* | Optional bearer token required on `/api/*` |
| `MODELS` | *(all text-gen)* | Comma-separated allow-list of model ids for the failover pool, e.g. `ministral-3-8b-instruct-2512,gpt-oss-120b`. Leave empty to use all text-generation models. |
| `THINKING_MODEL` | `ministral-3-8b-instruct-2512` | Cheap model used by the planner and summarizer agents |
| `VISION_MODEL` | `gemma-4-31b-it` | Vision model used by the `describe_image` tool |
| `OCR_MODEL` | `lightonocr-3-4b` | OCR model used by the `read_text_file` tool (extracts text from images) |
| `MAX_CONTEXT_RATIO` | `0.8` | Fraction of the model context window used before history is compacted |

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/chat` | Chat completion, streams SSE events (`delta`, `done`, `error`) |
| `GET` | `/api/models` | List models |
| `GET` | `/api/contexts` | List contexts |
| `POST` | `/api/contexts` | Create/replace a context `{name, content}` |
| `GET` | `/api/contexts/{name}` | Get a context |
| `DELETE` | `/api/contexts/{name}` | Delete a context |
| `GET` | `/api/folders` | List folder names |
| `POST` | `/api/folders` | Create a folder `{name}` (idempotent) |
| `GET` | `/api/folders/{name}` | Get a folder (conversations + rolling summary) |
| `DELETE` | `/api/folders/{name}` | Delete a folder and all its conversations |
| `DELETE` | `/api/folders/{name}/conversations/{id}` | Delete a single conversation |
| `GET` | `/api/tree` | Full folder/conversation tree (lightweight, no message bodies) — powers the sidebar |
| `GET` | `/api/usage?days=30` | Usage statistics (tokens, cost, requests, kWh, kgCO2eq per model + rate limits) — powers the 📊 usage page |

### `POST /api/chat` body

```json
{
  "model": "openweight-small",
  "messages": [{"role": "user", "content": "Hello!"}],
  "context": "my-context",        // optional, name of a saved context
  "web_search": true,             // optional, default false
  "deep_thinking": true,          // optional, default false — planner agent drafts a plan first
  "temperature": 0.7,             // optional
  "max_tokens": 2048,             // optional
  "folder": "my-folder",          // optional, default "default" — folder the conversation belongs to
  "conversation_id": "c3"         // optional — omit to start a NEW conversation (folder summary is injected)
}
```

SSE events:

```json
{"type": "thinking", "content": "We need answer user..."}
{"type": "delta", "content": "Hello"}
{"type": "done", "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17, "cost": 0.0001}, "conversation_id": "c1"}
{"type": "error", "message": "rate limit or quota exceeded (429)"}
```

The `done` event carries the `conversation_id` of the (possibly new)
conversation; send it back on subsequent messages to continue the same chat.

## Development

```bash
cargo fmt
cargo clippy --all-targets
cargo test
cargo build --release
```

## Notes & limitations

- Conversation history is stored on the server as JSON files in `history/`
  (one file per folder) — it survives browser refreshes and is shared across
  devices. The sidebar tree lists every folder and conversation; deleting a
  folder removes its conversations, and individual conversations can be
  deleted from the tree (hover the ✕ button).
- Web search uses DuckDuckGo's HTML endpoint (free, no key). It can be flaky;
  the parser is isolated in `src/search.rs` if you want to add another provider
  (e.g. Brave) behind the same interface.
- The Albert API has per-model quotas (RPM/TPM). Exceeding them returns a 429,
  which the UI surfaces as a friendly error. The server also rotates to another
  model from the pool when one is rate-limited or busy.
- When history grows past the model's context budget, older turns are summarized
  by the cheap `THINKING_MODEL`; the summary is injected as a system message.
- Each folder keeps a rolling summary of its conversations, refreshed by the
  cheap `THINKING_MODEL` only when new conversations exist. The summary is
  injected into the prompt when a *new* chat starts in the folder; ongoing
  chats carry their own full history.
- Inner thinking (`reasoning` tokens) is always streamed when the model emits it; some models emit no reasoning at all. The UI shows it live while streaming, then collapses it to a 💭 icon.
- Contexts are stored as plain markdown files in `contexts/` — back them up with
  the rest of the repo.
