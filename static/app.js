"use strict";

// ---------- State ----------
const state = {
  models: [], // [{id, capabilities: {vision, audio, tools}}]
  contexts: [],
  folders: [], // [{name, conversations: [{id, title, message_count}]}]
  history: [], // [{role, content}] — active conversation
  folder: localStorage.getItem("folder") || "default",
  conversationId: null,
  streaming: false,
  abortController: null,
  accessToken: localStorage.getItem("access_token") || "",
  attachments: [], // [{kind: "image"|"audio", id, filename, mime?, size?, text?, dataUrl?}]
  checkpoints: [], // [{id, label, created_at, messages, partial}] — active conversation
  // Tools the model may call. `tools` is the list of available tools loaded
  // from /api/tools; `selectedTools` is the set of enabled tool names. When
  // `selectedTools` is null, all tools are enabled.
  tools: [], // [{name, description, parameters}]
  selectedTools: null, // null = all tools enabled
  // Agent-loop tool-call limit. Defaults to the server value (from
  // /api/tools); a user override is persisted in localStorage.
  maxToolIterations: parseInt(localStorage.getItem("maxToolIterations"), 10) || 20,
  // When the user sends a steering message while streaming, the current
  // generation is aborted and a new one starts with the clarification
  // appended. This flag tells the abort handler not to treat it as a stop.
  steering: false,
  // Tool executions of the active conversation (debug trace). Each entry:
  // {name, arguments, ok, result, created_at, assistant_index}. Populated
  // when a conversation is loaded; appended live while streaming.
  toolExecutions: [],
};

// ---------- DOM helpers ----------
const $ = (sel) => document.querySelector(sel);
const chatEl = $("#chat");
const inputEl = $("#input");
const sendBtn = $("#send");
const modelSel = $("#model");
const contextSel = $("#context");
const treeEl = $("#tree");
const newChatBtn = $("#new-chat");
const editFolderBtn = $("#edit-folder");
const toolsToggle = $("#tools-toggle");
const toolsMenu = $("#tools-menu");
const toolsDropdown = $("#tools-dropdown");
const toolsList = $("#tools-list");
const toolsAllBtn = $("#tools-all");
const toolsNoneBtn = $("#tools-none");
const toolsLimitInput = $("#tools-limit-input");
const deepthinkingChk = $("#deepthinking");
const dialog = $("#context-dialog");
const folderDialog = $("#folder-dialog");
const uploadBtn = $("#upload");
const fileInput = $("#file-input");
const attachmentsEl = $("#attachments");
const themeToggle = $("#theme-toggle");
const jumpLatestBtn = $("#jump-latest");
const checkpointsBtn = $("#checkpoints");
const checkpointDialog = $("#checkpoint-dialog");
const checkpointList = $("#checkpoint-list");
const toolDialog = $("#tool-dialog");
const toolDialogTitle = $("#tool-dialog-title");
const toolDialogMeta = $("#tool-dialog-meta");
const toolDialogArgs = $("#tool-dialog-args");
const toolDialogResult = $("#tool-dialog-result");

// ---------- Auto-scroll ----------
// While streaming, the chat only auto-scrolls when the user is already at (or
// near) the bottom. If they scroll up to read earlier content, streaming no
// longer yanks them down; a floating "↓" button appears instead, and clicking
// it jumps back to the latest message and resumes auto-scroll.
const SCROLL_TOLERANCE = 80; // px from the bottom still counts as "at bottom"
let autoScrollEnabled = true;

function isNearBottom() {
  return chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight <= SCROLL_TOLERANCE;
}

function scrollToBottom() {
  chatEl.scrollTop = chatEl.scrollHeight;
}

function updateJumpLatest() {
  jumpLatestBtn.classList.toggle("visible", !isNearBottom());
}

function scrollToLatest() {
  autoScrollEnabled = true;
  scrollToBottom();
  updateJumpLatest();
}

// Clear the chat area, keeping the floating "jump to latest" button (which
// lives inside #chat). Never use chatEl.innerHTML = "" here — it would wipe
// the button too.
function clearChat() {
  for (const el of [...chatEl.children]) {
    if (el === jumpLatestBtn) continue;
    el.remove();
  }
  autoScrollEnabled = true;
  updateJumpLatest();
}

// ---------- API helpers ----------
async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.accessToken) headers["Authorization"] = `Bearer ${state.accessToken}`;
  // Don't set Content-Type for FormData (the browser sets it with the boundary).
  if (options.body && !(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await fetch(path, { ...options, headers });
  if (resp.status === 401 && !state.accessToken) {
    const token = prompt("This server requires an access token. Enter it (stored only in your browser):");
    if (token) {
      state.accessToken = token;
      localStorage.setItem("access_token", token);
      return api(path, options);
    }
  }
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data.error) msg = data.error;
    } catch (_) { /* ignore */ }
    throw new Error(msg);
  }
  return resp;
}

// ---------- Rendering ----------
// A message content can be either a plain string or an array of content parts
// (OpenAI multimodal format): [{type:"text", text}, {type:"image_url", image_url:{url}}].
function contentToParts(content) {
  if (typeof content === "string") return [{ type: "text", text: content }];
  if (Array.isArray(content)) return content;
  return [{ type: "text", text: String(content ?? "") }];
}

// Cache of object URLs for stored files (fetched with auth headers).
const fileThumbCache = new Map();
async function fileThumbUrl(id) {
  if (fileThumbCache.has(id)) return fileThumbCache.get(id);
  try {
    const resp = await api(`/uploads/${id}`);
    if (!resp.ok) return null;
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    fileThumbCache.set(id, url);
    return url;
  } catch (_) {
    return null;
  }
}

// Render a text segment, replacing file references like
// "[Fichier: photo.png (image/png, id: abc123)]" with a thumbnail (images)
// or a small chip (other files).
function renderTextWithFileRefs(bubble, text) {
  const refRe = /\[Fichier:\s*([^\]]+?)\s*\(([^,]+),\s*id:\s*([a-f0-9]+)\)\]/g;
  let last = 0;
  let m;
  while ((m = refRe.exec(text)) !== null) {
    if (m.index > last) {
      const span = document.createElement("span");
      span.textContent = text.slice(last, m.index);
      bubble.appendChild(span);
    }
    const filename = m[1].trim();
    const mime = m[2].trim();
    const id = m[3].trim();
    if (mime.startsWith("image/")) {
      const img = document.createElement("img");
      img.className = "attached-image";
      img.alt = filename;
      img.title = filename;
      fileThumbUrl(id).then((url) => { if (url) img.src = url; });
      bubble.appendChild(img);
    } else {
      const chip = document.createElement("span");
      chip.className = "file-ref";
      chip.textContent = `📎 ${filename}`;
      bubble.appendChild(chip);
    }
    last = m.index + m[0].length;
  }
  if (last < text.length) {
    const span = document.createElement("span");
    span.textContent = text.slice(last);
    bubble.appendChild(span);
  }
}

// Render a user message: text (with file references) + any legacy raw image
// parts (data URLs from before files were stored server-side).
function renderUserContent(bubble, content) {
  const parts = contentToParts(content);
  for (const part of parts) {
    if (part.type === "image_url" && part.image_url && part.image_url.url) {
      const img = document.createElement("img");
      img.className = "attached-image";
      img.src = part.image_url.url;
      img.alt = "attached image";
      bubble.appendChild(img);
    } else if (part.type === "text" && part.text) {
      renderTextWithFileRefs(bubble, part.text);
    }
  }
}

function addMessage(role, content, extra = {}) {
  const wrap = document.createElement("div");
  wrap.className = `message ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (extra.error) {
    bubble.classList.add("error-bubble");
    bubble.textContent = content;
  } else if (role === "assistant") {
    renderMarkdown(bubble, content);
  } else {
    // User message: render text + any attached files (thumbnails for images).
    renderUserContent(bubble, content);
  }
  wrap.appendChild(bubble);
  if (extra.meta) {
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = extra.meta;
    wrap.appendChild(meta);
  }
  chatEl.appendChild(wrap);
  // Persisted chain-of-thought: render a collapsed thinking block above the
  // reply so the model's reasoning survives a reload.
  if (role === "assistant" && extra.reasoning) {
    addThinkingBlock(wrap, extra.reasoning);
  }
  if (autoScrollEnabled) scrollToBottom();
  updateJumpLatest();
  return { wrap, bubble };
}

// Render a collapsed "thinking" block (chain-of-thought) above an assistant
// message. Used when loading a persisted conversation: the reasoning was
// saved on the message, so it is shown as a small 💭 icon that expands on
// click — same look as the live streaming block.
function addThinkingBlock(wrap, reasoning) {
  const thinkingWrap = document.createElement("div");
  thinkingWrap.className = "thinking collapsed-icon";
  const header = document.createElement("button");
  header.className = "thinking-toggle";
  header.type = "button";
  header.textContent = "💭";
  header.title = "Show what the model thought";
  const thinkingBody = document.createElement("div");
  thinkingBody.className = "thinking-body collapsed";
  const thinkingBubble = document.createElement("div");
  thinkingBubble.className = "thinking-content";
  thinkingBubble.textContent = reasoning;
  thinkingBody.appendChild(thinkingBubble);
  thinkingWrap.appendChild(header);
  thinkingWrap.appendChild(thinkingBody);
  header.addEventListener("click", () => {
    const collapsed = thinkingBody.classList.toggle("collapsed");
    header.textContent = collapsed ? "💭" : "▾ Thinking";
    header.title = collapsed ? "Show what the model thought" : "";
    thinkingWrap.classList.toggle("collapsed-icon", collapsed);
  });
  chatEl.insertBefore(thinkingWrap, wrap);
}

// Attach checkpoint icons to user messages. `state.checkpoints` entries have
// a `message_index` (index into `state.history`); for each user message we
// render a small 📌 button above it that restores that checkpoint.
function renderCheckpointIcons() {
  const userMessages = [...chatEl.querySelectorAll(".message.user")];
  for (const wrap of userMessages) {
    // Remove any existing icon (re-render is idempotent).
    wrap.querySelectorAll(".ck-icon").forEach((el) => el.remove());
  }
  if (!state.checkpoints.length) return;
  // Map message_index → checkpoint (newest wins if several share an index).
  const byIndex = new Map();
  for (const ck of state.checkpoints) {
    if (ck.message_index != null) byIndex.set(ck.message_index, ck);
  }
  // state.history and the DOM messages are in the same order; the i-th user
  // message in the DOM corresponds to the i-th user message in history.
  let userIdx = -1;
  for (const wrap of userMessages) {
    userIdx += 1;
    // Find the history index of this user message.
    let histIdx = -1;
    let seen = -1;
    for (let i = 0; i < state.history.length; i++) {
      if (state.history[i].role === "user") {
        seen += 1;
        if (seen === userIdx) { histIdx = i; break; }
      }
    }
    const ck = byIndex.get(histIdx);
    if (!ck) continue;
    const btn = document.createElement("button");
    btn.className = "ck-icon";
    btn.type = "button";
    btn.title = `Restore checkpoint: ${ck.label || "Checkpoint"}`;
    btn.textContent = "📌";
    btn.addEventListener("click", () => restoreCheckpoint(ck.id));
    wrap.insertBefore(btn, wrap.firstChild);
  }
}

// ---------- Markdown rendering ----------
// Proper GFM markdown via `marked` (vendored in static/vendor/), plus Mermaid
// diagram rendering for ```mermaid fenced blocks (small schemas, flowcharts…).

// Configure marked once: GFM tables, single-newline breaks, XSS-safe raw HTML,
// and external links opened in a new tab.
if (window.marked) {
  const renderer = new marked.Renderer();
  // Raw HTML in the source is escaped and shown as text (never executed).
  renderer.html = (html) => escapeHtml(html);
  const origLink = renderer.link.bind(renderer);
  renderer.link = (href, title, text) => {
    // Only allow safe URL schemes; everything else becomes a dead link.
    const safe = /^(https?:|mailto:|#|\/)/i.test(href || "") ? href : "#";
    const out = origLink(safe, title, text);
    return out.replace("<a ", '<a target="_blank" rel="noopener" ');
  };
  marked.setOptions({ renderer, gfm: true, breaks: true });
}

function renderMarkdown(el, text) {
  if (!window.marked) {
    el.textContent = text;
    return;
  }
  el.innerHTML = marked.parse(normalizeMath(text || "") || "");
  renderMath(el);
  renderMermaid(el);
}

// Normalize common LLM math output so KaTeX can render it. Models often emit
// display math as `[` / `]` on their own lines, or multiline `\[...\]` /
// `$$...$$` / `\(...\)`. marked's `breaks: true` turns those newlines into
// <br> elements, which splits the math across text nodes and breaks
// auto-render. Collapsing each block to a single line keeps it in one text
// node so KaTeX can match it. Partial (streaming) text is left untouched —
// unclosed blocks simply stay raw until the next delta completes them.
function normalizeMath(text) {
  return text
    // \[ ... \] (possibly multiline) → single-line $$ ... $$
    .replace(/\\\[([\s\S]*?)\\\]/g, (_, inner) => "$$" + inner.replace(/\s+/g, " ").trim() + "$$")
    // [ ... ] on their own lines (LLM display-math shorthand) → $$ ... $$
    .replace(/(^|\n)\[\n([\s\S]*?)\n\](\n|$)/g, (_, pre, inner, post) =>
      pre + "$$" + inner.replace(/\s+/g, " ").trim() + "$$" + post)
    // \( ... \) (possibly multiline) → single-line $ ... $
    .replace(/\\\(([\s\S]*?)\\\)/g, (_, inner) => "$" + inner.replace(/\s+/g, " ").trim() + "$");
}

// Render LaTeX math ($...$, $$...$$, \(...\), \[...\], \begin{...}) via KaTeX
// (vendored in static/vendor/katex/). Only closed delimiters are rendered
// (auto-render skips unclosed ones), so partial streaming text is never
// mangled. Stale async renders are discarded via `isConnected`.
function renderMath(root) {
  if (!window.renderMathInElement) return;
  try {
    renderMathInElement(root, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "$", right: "$", display: false },
        { left: "\\begin{equation}", right: "\\end{equation}", display: true },
        { left: "\\begin{align}", right: "\\end{align}", display: true },
        { left: "\\begin{alignat}", right: "\\end{alignat}", display: true },
        { left: "\\begin{gather}", right: "\\end{gather}", display: true },
        { left: "\\begin{CD}", right: "\\end{CD}", display: true },
      ],
      throwOnError: false,
      strict: false,
    });
  } catch (_) {
    // KaTeX can throw on malformed input; leave the raw text as-is.
  }
}

// Render ```mermaid fenced blocks as diagrams. Only closed blocks are rendered
// (marked only emits code blocks for closed fences), so partial streaming text
// is never mangled. Stale async renders are discarded via `isConnected`.
//
// mermaid.render() is NOT safe for concurrent calls (it shares internal state),
// so all renders go through a global promise queue.
let mermaidQueue = Promise.resolve();
function enqueueMermaidRender(renderId, code) {
  const run = mermaidQueue.then(() => mermaid.render(renderId, code));
  // Keep the chain alive even when a render rejects.
  mermaidQueue = run.catch(() => {});
  return run;
}

async function renderMermaid(root) {
  if (!window.mermaid) return;
  const blocks = root.querySelectorAll("pre code.language-mermaid");
  for (const codeEl of blocks) {
    const code = codeEl.textContent.trim();
    if (!code) continue;
    const pre = codeEl.closest("pre");
    if (!pre) continue;
    const holder = document.createElement("div");
    holder.className = "mermaid";
    holder.dataset.source = code;
    pre.replaceWith(holder);
    // The render id must NOT match the holder's id: mermaid.render() creates a
    // temp element with that id and removes it by id after rendering, which
    // would delete our holder.
    const renderId = `mermaid-${Math.random().toString(36).slice(2, 10)}`;
    try {
      const { svg } = await enqueueMermaidRender(renderId, code);
      if (holder.isConnected) holder.innerHTML = svg;
    } catch (err) {
      if (holder.isConnected) {
        holder.classList.add("mermaid-error");
        holder.textContent = `⚠️ Could not render diagram: ${err.message}`;
      }
    }
  }
  // mermaid.render() appends a `<div id="d{renderId}">` error wrapper to <body>
  // on every failed render. Remove any that are no longer referenced by a live
  // diagram anywhere in the document, so failed/streaming renders don't leak
  // DOM nodes. (We always pass a `mermaid-*` render id, so error wrappers are
  // always `dmermaid-*`.)
  const liveIds = new Set(
    [...document.querySelectorAll(".mermaid svg")].map((svg) => svg.id).filter(Boolean)
  );
  for (const el of document.querySelectorAll("div[id^='dmermaid-']")) {
    const svg = el.querySelector("svg");
    if (svg && !liveIds.has(svg.id)) el.remove();
  }
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function truncate(s, max) {
  if (typeof s !== "string") return "";
  return s.length > max ? s.slice(0, max) + "…" : s;
}

// ---------- Tool execution details (debug view) ----------
// Open a dialog showing the exact arguments the model sent to a tool and the
// full result that came back. `exec` is a ToolExecution:
// {name, arguments, ok, result, created_at}.
function openToolDialog(exec) {
  if (!toolDialog) return;
  toolDialogTitle.textContent = `🔧 ${exec.name}`;
  toolDialogMeta.innerHTML = "";
  const status = document.createElement("span");
  status.className = `tool-dialog-status ${exec.ok ? "ok" : "err"}`;
  status.textContent = exec.ok ? "✅ succès" : "⚠️ échec";
  toolDialogMeta.appendChild(status);
  if (exec.created_at) {
    const time = document.createElement("span");
    time.className = "tool-dialog-time";
    const ts = Number(exec.created_at) * 1000;
    time.textContent = Number.isFinite(ts) && ts > 0
      ? new Date(ts).toLocaleString()
      : exec.created_at;
    toolDialogMeta.appendChild(time);
  }
  // Pretty-print the arguments JSON when possible.
  let argsText = exec.arguments || "";
  try {
    argsText = JSON.stringify(JSON.parse(argsText), null, 2);
  } catch (_) { /* keep raw */ }
  toolDialogArgs.textContent = argsText;
  toolDialogResult.textContent = exec.result || "(no result)";
  toolDialog.showModal();
}

// Render the tool executions attached to a persisted assistant message (the
// i-th assistant message in `state.history`). Called after a conversation is
// loaded so past tool activity is visible and inspectable.
function renderPersistedToolExecutions() {
  // Group executions by the assistant message index they belong to.
  const byIndex = new Map();
  for (const exec of state.toolExecutions || []) {
    if (exec.assistant_index == null) continue;
    if (!byIndex.has(exec.assistant_index)) byIndex.set(exec.assistant_index, []);
    byIndex.get(exec.assistant_index).push(exec);
  }
  // Walk the DOM assistant messages in order; the i-th one corresponds to the
  // i-th assistant message in history.
  const assistantWraps = [...chatEl.querySelectorAll(".message.assistant")];
  let assistantIdx = -1;
  for (const wrap of assistantWraps) {
    assistantIdx += 1;
    let histIdx = -1;
    let seen = -1;
    for (let i = 0; i < state.history.length; i++) {
      if (state.history[i].role === "assistant") {
        seen += 1;
        if (seen === assistantIdx) { histIdx = i; break; }
      }
    }
    const execs = byIndex.get(histIdx);
    if (!execs || !execs.length) continue;
    const status = document.createElement("div");
    status.className = "tool-status";
    for (const exec of execs) {
      const line = document.createElement("div");
      line.className = "tool-status-line clickable";
      const icon = exec.ok ? "✅" : "⚠️";
      const args = summarizeToolArgs(exec.name, exec.arguments);
      line.textContent = `${icon} ${exec.name}${args ? `(${args})` : ""}`;
      line.title = "Click to see the full arguments and result";
      line.addEventListener("click", () => openToolDialog(exec));
      status.appendChild(line);
    }
    wrap.insertBefore(status, wrap.firstChild);
  }
}

// Build a short human-readable summary of a tool call's arguments, e.g.
// `search_web(query="météo Paris", limit=5)`. Unknown tools fall back to the
// raw JSON. Returns "" when there is nothing useful to show.
function summarizeToolArgs(name, argumentsJson) {
  if (!argumentsJson) return "";
  let args;
  try { args = JSON.parse(argumentsJson); } catch (_) { return truncate(String(argumentsJson), 80); }
  if (!args || typeof args !== "object") return truncate(String(argumentsJson), 80);
  const parts = [];
  for (const [key, value] of Object.entries(args)) {
    if (value == null) continue;
    let v = typeof value === "string" ? value : JSON.stringify(value);
    v = truncate(v, 60);
    parts.push(`${key}="${v}"`);
  }
  return parts.join(", ");
}

// ---------- Models ----------
function capabilityBadges(m) {
  const caps = (m && m.capabilities) || {};
  const badges = [];
  if (caps.vision) badges.push("👁");
  if (caps.audio) badges.push("🎤");
  if (caps.tools) badges.push("🛠");
  return badges.length ? " " + badges.join(" ") : "";
}

async function loadModels() {
  try {
    const resp = await api("/api/models");
    const data = await resp.json();
    state.models = data.data || [];
    modelSel.innerHTML = "";
    for (const m of state.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.id + capabilityBadges(m);
      modelSel.appendChild(opt);
    }
    const saved = localStorage.getItem("model");
    if (saved && state.models.some((m) => m.id === saved)) modelSel.value = saved;
    updateUploadAvailability();
  } catch (e) {
    addMessage("assistant", `Could not load models: ${e.message}`, { error: true });
  }
}

// The upload button works for any model: files are stored server-side and the
// model decides whether to call a tool to read them (e.g. describe_image).
function selectedModel() {
  return state.models.find((m) => m.id === modelSel.value) || null;
}

function updateUploadAvailability() {
  uploadBtn.title = "Attach an image or audio file (the model can read it via tools)";
  uploadBtn.classList.remove("disabled");
}

// ---------- Contexts ----------
async function loadContexts() {
  try {
    const resp = await api("/api/contexts");
    const data = await resp.json();
    state.contexts = data.data || [];
    const saved = localStorage.getItem("context");
    contextSel.innerHTML = "";
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "Default";
    contextSel.appendChild(none);
    for (const c of state.contexts) {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = c.name;
      contextSel.appendChild(opt);
    }
    if (saved && state.contexts.some((c) => c.name === saved)) contextSel.value = saved;
  } catch (e) {
    addMessage("assistant", `Could not load contexts: ${e.message}`, { error: true });
  }
}

// ---------- Chat ----------
// Send a message. When `steer` is true, the message is a clarification sent
// while the model is already streaming: the current generation is aborted
// (its partial reply is kept as context) and a new one starts with the
// clarification appended.
async function sendMessage(steer = false) {
  const text = inputEl.value.trim();
  if (!text && !state.attachments.length) return;
  if (state.streaming && !steer) return;

  const model = modelSel.value;
  if (!model) {
    addMessage("assistant", "No model selected — pick one from the dropdown.", { error: true });
    return;
  }

  // Steering: abort the in-flight generation first. The abort handler stores
  // the partial reply in `state.pendingPartial`; we wait for the stream to
  // fully finish, then continue with the clarification appended.
  if (steer && state.streaming) {
    state.steering = true;
    if (state.abortController) state.abortController.abort();
    if (state.streamDone) await state.streamDone;
    state.steering = false;
    // The partial reply becomes part of the conversation so the model can
    // continue from where it left off.
    if (state.pendingPartial) {
      state.history.push({ role: "assistant", content: state.pendingPartial });
      state.pendingPartial = null;
    }
  }

  // Build the user message content: text + file references. Files are stored
  // server-side; the message only carries a reference the model can use to
  // call a tool (e.g. describe_image) with the file id.
  const parts = [];
  if (text) parts.push({ type: "text", text });
  for (const att of state.attachments) {
    if (att.kind === "image" && att.id) {
      parts.push({
        type: "text",
        text: `[Fichier: ${att.filename} (${att.mime || "image/png"}, id: ${att.id})]`,
      });
    } else if (att.kind === "audio" && att.text) {
      parts.push({ type: "text", text: `[Transcription of ${att.filename}]:\n${att.text}` });
    }
  }
  const userContent = parts.length === 1 && parts[0].type === "text"
    ? parts[0].text
    : parts;

  state.history.push({ role: "user", content: userContent });
  // Sending a new message re-engages auto-scroll (in case the user had
  // scrolled up during a previous stream).
  autoScrollEnabled = true;
  addMessage("user", userContent);
  inputEl.value = "";
  resetHistoryNav();
  clearAttachments();
  autoResize();

  const assistant = addMessage("assistant", "");
  assistant.bubble.classList.add("typing");
  state.streaming = true;
  state.abortController = new AbortController();
  state.streamDone = new Promise((resolve) => { state.resolveStreamDone = resolve; });
  setBusy(true);

  // Collapsible "thinking" block (inner chain-of-thought). Always created:
  // visible while streaming, collapsed to a small icon when the reply is done.
  const thinkingWrap = document.createElement("div");
  thinkingWrap.className = "thinking";
  const header = document.createElement("button");
  header.className = "thinking-toggle";
  header.type = "button";
  header.textContent = "▾ Thinking";
  const thinkingBody = document.createElement("div");
  thinkingBody.className = "thinking-body";
  const thinkingBubble = document.createElement("div");
  thinkingBubble.className = "thinking-content";
  thinkingBody.appendChild(thinkingBubble);
  thinkingWrap.appendChild(header);
  thinkingWrap.appendChild(thinkingBody);
  header.addEventListener("click", () => {
    const collapsed = thinkingBody.classList.toggle("collapsed");
    header.textContent = collapsed ? "▸ Thinking…" : "▾ Thinking";
  });
  chatEl.insertBefore(thinkingWrap, assistant.wrap);

  const body = {
    model,
    messages: state.history,
    context: contextSel.value || null,
    tools: state.selectedTools,
    max_tool_iterations: state.maxToolIterations,
    deep_thinking: deepthinkingChk.checked,
    folder: state.folder,
    conversation_id: state.conversationId,
  };

  let full = "";
  let thinking = "";
  let usage = null;
  // Tool activity: a small status line shown above the reply while the model
  // calls tools (e.g. describe_image). Created lazily on the first tool event.
  // Each tool call gets its own line so the user can see the full sequence.
  // Lines are clickable: they open a dialog with the exact arguments and the
  // full result (debug view).
  let toolStatus = null;
  let toolLines = [];
  // Executions recorded live during this stream (arguments + results), kept
  // in sync with `state.toolExecutions` so the debug trace survives reloads.
  const liveExecutions = [];
  const ensureToolStatus = () => {
    if (toolStatus) return toolStatus;
    toolStatus = document.createElement("div");
    toolStatus.className = "tool-status";
    assistant.wrap.insertBefore(toolStatus, assistant.bubble);
    return toolStatus;
  };
  const addToolLine = () => {
    const el = ensureToolStatus();
    const line = document.createElement("div");
    line.className = "tool-status-line";
    el.appendChild(line);
    toolLines.push(line);
    return line;
  };

  // Collapse the thinking block to a small icon once the reply is done.
  const collapseThinking = () => {
    if (!thinking) return; // nothing was thought — hide entirely
    thinkingBody.classList.add("collapsed");
    header.textContent = "💭";
    header.title = "Show what the model thought";
    thinkingWrap.classList.add("collapsed-icon");
  };
  const expandThinking = () => {
    thinkingBody.classList.remove("collapsed");
    header.textContent = "▾ Thinking";
    header.title = "";
    thinkingWrap.classList.remove("collapsed-icon");
  };
  header.addEventListener("click", () => {
    if (thinkingWrap.classList.contains("collapsed-icon")) expandThinking();
    else collapseThinking();
  });

  try {
    const resp = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify(body),
      signal: state.abortController.signal,
    });
    if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const evt of events) {
        for (const line of evt.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (!data) continue;
          let parsed;
          try { parsed = JSON.parse(data); } catch (_) { continue; }
          if (parsed.type === "delta") {
            full += parsed.content;
            assistant.bubble.classList.remove("typing");
            renderMarkdown(assistant.bubble, full);
            if (autoScrollEnabled) scrollToBottom();
            updateJumpLatest();
          } else if (parsed.type === "thinking") {
            thinking += parsed.content;
            if (thinkingBubble) {
              thinkingBubble.textContent = thinking;
              if (autoScrollEnabled) scrollToBottom();
              updateJumpLatest();
            }
          } else if (parsed.type === "tool_call") {
            // The model wants to run a tool (e.g. search_web). Show the tool
            // name and its arguments so the user can see what it's doing.
            const line = addToolLine();
            line.classList.add("running");
            const args = summarizeToolArgs(parsed.name, parsed.arguments);
            line.textContent = `🔧 ${parsed.name}${args ? `(${args})` : ""}…`;
            if (autoScrollEnabled) scrollToBottom();
            updateJumpLatest();
          } else if (parsed.type === "tool_result") {
            const line = toolLines[toolLines.length - 1] || addToolLine();
            line.classList.remove("running");
            const icon = parsed.ok ? "✅" : "⚠️";
            const summary = (parsed.summary || "").trim();
            line.textContent = `${icon} ${parsed.name}${summary ? ` — ${truncate(summary, 120)}` : ""}`;
            // Make the line clickable: it opens a dialog with the exact
            // arguments and the full result (debug view).
            const exec = {
              name: parsed.name,
              arguments: parsed.arguments || "",
              ok: !!parsed.ok,
              result: parsed.summary || "",
              created_at: String(Math.floor(Date.now() / 1000)),
              assistant_index: null, // filled in when the reply is persisted
            };
            liveExecutions.push(exec);
            line.classList.add("clickable");
            line.title = "Click to see the full arguments and result";
            line.addEventListener("click", () => openToolDialog(exec));
            if (autoScrollEnabled) scrollToBottom();
            updateJumpLatest();
          } else if (parsed.type === "done") {
            usage = parsed.usage;
            if (parsed.conversation_id) state.conversationId = parsed.conversation_id;
          } else if (parsed.type === "error") {
            throw new Error(parsed.message);
          }
        }
      }
    }

    assistant.bubble.classList.remove("typing");
    if (!full) {
      assistant.bubble.textContent = "(no response)";
    }
    collapseThinking();
    if (usage) {
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = `tokens: ${usage.total_tokens ?? "?"} (prompt ${usage.prompt_tokens ?? "?"} / completion ${usage.completion_tokens ?? "?"})${usage.cost != null ? ` · cost: ${usage.cost}` : ""}`;
      assistant.wrap.appendChild(meta);
    }
    state.history.push({ role: "assistant", content: full });
    // The assistant reply just landed at the end of the history; tag the live
    // tool executions with its index so they survive a reload.
    const assistantIndex = state.history.length - 1;
    for (const exec of liveExecutions) exec.assistant_index = assistantIndex;
    state.toolExecutions.push(...liveExecutions);
    refreshTree();
    // The server auto-creates a checkpoint before each user message; reload
    // so the 📌 icon appears above the message we just sent.
    loadCheckpoints();
  } catch (e) {
    assistant.bubble.classList.remove("typing");
    collapseThinking();
    if (e.name === "AbortError") {
      if (state.steering) {
        // Steering: keep the partial reply visible and hand it to the new
        // generation as context (the steering invocation reads it from
        // `state.pendingPartial`). Nothing to persist here — the next chat
        // request persists the full history.
        state.pendingPartial = full;
        return;
      }
      // User clicked Stop: keep the partial reply visible, persist it (user
      // message + partial assistant reply) and create a checkpoint so the
      // model doesn't forget what it was doing.
      renderMarkdown(assistant.bubble, full || "(stopped)");
      const meta = document.createElement("div");
      meta.className = "meta stopped-meta";
      meta.textContent = "⏹ Stopped — partial response saved";
      assistant.wrap.appendChild(meta);
      state.history.push({ role: "assistant", content: full || "(stopped)" });
      // Tag the tool executions that ran before the stop with the partial
      // reply's index so they stay attached to it (and survive a reload).
      const assistantIndex = state.history.length - 1;
      for (const exec of liveExecutions) exec.assistant_index = assistantIndex;
      state.toolExecutions.push(...liveExecutions);
      await persistStopped(full);
    } else {
      assistant.bubble.textContent = `Error: ${e.message}`;
      assistant.bubble.classList.add("error-bubble");
      // Roll back the user message so a retry doesn't duplicate it.
      state.history.pop();
    }
  } finally {
    state.streaming = false;
    state.abortController = null;
    state.resolveStreamDone?.();
    state.streamDone = null;
    state.resolveStreamDone = null;
    setBusy(false);
  }
}

// Persist a stopped/partial reply: save the conversation (user message +
// partial assistant reply) and create a checkpoint so the user can rewind.
async function persistStopped(partial) {
  if (!state.conversationId) return;
  const folder = encodeURIComponent(state.folder);
  const conv = encodeURIComponent(state.conversationId);
  try {
    await api(`/api/folders/${folder}/conversations/${conv}/messages`, {
      method: "POST",
      body: JSON.stringify({ messages: state.history }),
    });
    await api(`/api/folders/${folder}/conversations/${conv}/checkpoints`, {
      method: "POST",
      body: JSON.stringify({
        label: "Stopped: " + (partial ? partial.slice(0, 40) : "(empty)"),
        partial: partial || "",
      }),
    });
    await loadCheckpoints();
    refreshTree();
  } catch (e) {
    console.warn("Failed to persist stopped reply:", e);
  }
}

function setBusy(busy) {
  // The send button doubles as the Stop button while streaming, so it must
  // stay clickable. The input stays enabled during streaming so the user can
  // type a steering message (Enter sends it as a clarification).
  sendBtn.textContent = busy ? "⏹ Stop" : "Send";
  sendBtn.classList.toggle("stop", busy);
  checkpointsBtn.disabled = busy;
  checkpointsBtn.classList.toggle("disabled", busy);
  inputEl.placeholder = busy
    ? "Type a clarification to steer the model… (Enter)"
    : "Message Albert… (Enter to send, Shift+Enter for newline)";
}

// ---------- Attachments (image / audio upload) ----------
function renderAttachments() {
  attachmentsEl.innerHTML = "";
  for (let i = 0; i < state.attachments.length; i++) {
    const att = state.attachments[i];
    const chip = document.createElement("div");
    chip.className = "attachment-chip";
    if (att.kind === "image" && att.id) {
      const img = document.createElement("img");
      img.alt = att.filename;
      fileThumbUrl(att.id).then((url) => { if (url) img.src = url; });
      chip.appendChild(img);
    } else {
      const icon = document.createElement("span");
      icon.className = "attachment-icon";
      icon.textContent = "🎤";
      chip.appendChild(icon);
    }
    const name = document.createElement("span");
    name.className = "attachment-name";
    name.textContent = att.filename;
    name.title = att.filename;
    chip.appendChild(name);
    const remove = document.createElement("button");
    remove.className = "attachment-remove";
    remove.type = "button";
    remove.textContent = "✕";
    remove.title = "Remove attachment";
    remove.addEventListener("click", () => {
      state.attachments.splice(i, 1);
      renderAttachments();
      updateUploadAvailability();
    });
    chip.appendChild(remove);
    attachmentsEl.appendChild(chip);
  }
  attachmentsEl.classList.toggle("has-attachments", state.attachments.length > 0);
}

function clearAttachments() {
  state.attachments = [];
  renderAttachments();
  updateUploadAvailability();
}

async function handleFile(file) {
  if (!file) return;
  const isImage = file.type.startsWith("image/");
  const isAudio = file.type.startsWith("audio/");
  if (!isImage && !isAudio) {
    alert("Unsupported file type. Please attach an image (PNG/JPG/WebP/GIF) or audio (MP3/WAV/M4A/OGG).");
    return;
  }

  // Upload to the server, which stores the file and returns its id. The
  // message will reference the file by id; the model can call a tool to read
  // it (e.g. describe_image for images).
  const form = new FormData();
  form.append("file", file);
  try {
    const resp = await api("/api/upload", { method: "POST", body: form });
    const data = await resp.json();
    if (data.kind === "image" && data.id) {
      state.attachments.push({
        kind: "image",
        id: data.id,
        filename: data.filename || file.name,
        mime: data.mime,
        size: data.size,
      });
      renderAttachments();
      updateUploadAvailability();
    } else if (data.kind === "audio" && data.text) {
      state.attachments.push({
        kind: "audio",
        id: data.id,
        text: data.text,
        filename: data.filename || file.name,
      });
      renderAttachments();
      updateUploadAvailability();
    } else {
      alert("Upload returned no usable data.");
    }
  } catch (e) {
    alert(`Upload failed: ${e.message}`);
  }
}

// ---------- Folders & tree ----------
async function refreshTree() {
  try {
    const resp = await api("/api/tree");
    const data = await resp.json();
    state.folders = data.data || [];
    renderTree();
  } catch (_) {
    // Non-fatal: the tree will refresh on the next load.
  }
}

async function loadFolders() {
  try {
    const resp = await api("/api/tree");
    const data = await resp.json();
    state.folders = data.data || [];
    renderTree();
    // Ensure the active folder exists; fall back to the first one.
    if (!state.folders.some((f) => f.name === state.folder)) {
      state.folder = state.folders.length ? state.folders[0].name : "default";
      localStorage.setItem("folder", state.folder);
    }
    await switchFolder(state.folder);
  } catch (e) {
    addMessage("assistant", `Could not load folders: ${e.message}`, { error: true });
  }
}

function renderTree() {
  treeEl.innerHTML = "";
  if (!state.folders.length) {
    const empty = document.createElement("div");
    empty.className = "tree-empty";
    empty.textContent = "No conversations yet. Start a new chat!";
    treeEl.appendChild(empty);
    return;
  }
  for (const folder of state.folders) {
    const folderRow = document.createElement("div");
    folderRow.className = "tree-folder";
    folderRow.dataset.folder = folder.name;

    const folderHeader = document.createElement("div");
    folderHeader.className = "tree-folder-header";
    const caret = document.createElement("span");
    caret.className = "tree-caret";
    caret.textContent = "▾";
    const label = document.createElement("span");
    label.className = "tree-folder-label";
    label.textContent = folder.name;
    const count = document.createElement("span");
    count.className = "tree-count";
    count.textContent = String(folder.conversations.length);
    folderHeader.append(caret, label, count);

    const children = document.createElement("div");
    children.className = "tree-children";
    for (const conv of folder.conversations) {
      const item = document.createElement("div");
      item.className = "tree-item";
      item.dataset.folder = folder.name;
      item.dataset.conv = conv.id;
      item.title = conv.title;
      const icon = document.createElement("span");
      icon.className = "tree-item-icon";
      icon.textContent = "💬";
      const text = document.createElement("span");
      text.className = "tree-item-text";
      text.textContent = conv.title || conv.id;
      const del = document.createElement("button");
      del.className = "tree-item-del";
      del.title = "Delete conversation";
      del.textContent = "✕";
      del.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteConversation(folder.name, conv.id);
      });
      item.append(icon, text, del);
      item.addEventListener("click", () => openConversation(folder.name, conv.id));
      children.appendChild(item);
    }

    folderHeader.addEventListener("click", () => {
      const collapsed = children.classList.toggle("collapsed");
      caret.textContent = collapsed ? "▸" : "▾";
    });

    folderRow.appendChild(folderHeader);
    folderRow.appendChild(children);
    treeEl.appendChild(folderRow);
  }
  highlightActive();
}

function highlightActive() {
  for (const item of treeEl.querySelectorAll(".tree-item")) {
    item.classList.toggle(
      "active",
      item.dataset.folder === state.folder && item.dataset.conv === state.conversationId
    );
  }
  for (const folderRow of treeEl.querySelectorAll(".tree-folder")) {
    folderRow.classList.toggle("active", folderRow.dataset.folder === state.folder);
  }
}

async function openConversation(folderName, convId) {
  if (state.streaming) return;
  try {
    const resp = await api(`/api/folders/${encodeURIComponent(folderName)}`);
    const folder = await resp.json();
    const conv = (folder.conversations || []).find((c) => c.id === convId);
    if (!conv) return;
    state.folder = folderName;
    state.conversationId = convId;
    state.history = conv.messages || [];
    state.toolExecutions = conv.tool_executions || [];
    resetHistoryNav();
    localStorage.setItem("folder", folderName);
    clearChat();
    for (const m of state.history) addMessage(m.role, m.content, { reasoning: m.reasoning });
    renderPersistedToolExecutions();
    highlightActive();
    loadCheckpoints();
  } catch (e) {
    addMessage("assistant", `Could not load conversation: ${e.message}`, { error: true });
  }
}

async function switchFolder(name) {
  state.folder = name;
  state.conversationId = null;
  state.history = [];
  state.checkpoints = [];
  state.toolExecutions = [];
  resetHistoryNav();
  clearChat();
  localStorage.setItem("folder", name);
  try {
    const resp = await api(`/api/folders/${encodeURIComponent(name)}`);
    const folder = await resp.json();
    // Render the most recent conversation (if any).
    const convs = folder.conversations || [];
    if (convs.length) {
      const last = convs[convs.length - 1];
      state.conversationId = last.id;
      state.history = last.messages || [];
      state.toolExecutions = last.tool_executions || [];
      for (const m of state.history) addMessage(m.role, m.content, { reasoning: m.reasoning });
      renderPersistedToolExecutions();
      loadCheckpoints();
    }
  } catch (e) {
    // Folder may not exist yet (e.g. "default" before first chat): show an
    // empty chat instead of an error.
    const msg = String(e.message);
    if (!msg.includes("404") && !msg.includes("not found")) {
      addMessage("assistant", `Could not load folder: ${e.message}`, { error: true });
    }
  }
  highlightActive();
}

function newChat() {
  state.conversationId = null;
  state.history = [];
  state.checkpoints = [];
  state.toolExecutions = [];
  resetHistoryNav();
  clearChat();
  highlightActive();
  inputEl.focus();
}

async function deleteConversation(folderName, convId) {
  if (!confirm(`Delete this conversation?`)) return;
  try {
    await api(`/api/folders/${encodeURIComponent(folderName)}/conversations/${encodeURIComponent(convId)}`, {
      method: "DELETE",
    });
    if (state.folder === folderName && state.conversationId === convId) {
      state.conversationId = null;
      state.history = [];
      state.toolExecutions = [];
      resetHistoryNav();
      clearChat();
    }
    await loadFolders();
  } catch (e) {
    alert(`Failed to delete conversation: ${e.message}`);
  }
}

// ---------- Checkpoints ----------
async function loadCheckpoints() {
  if (!state.conversationId) {
    state.checkpoints = [];
    return;
  }
  try {
    const resp = await api(
      `/api/folders/${encodeURIComponent(state.folder)}/conversations/${encodeURIComponent(state.conversationId)}/checkpoints`
    );
    const data = await resp.json();
    state.checkpoints = data.data || [];
    renderCheckpointIcons();
  } catch (_) {
    state.checkpoints = [];
  }
}

function formatCkTime(ts) {
  if (!ts) return "";
  const d = new Date(Number(ts) * 1000);
  return d.toLocaleString();
}

function openCheckpointDialog() {
  if (state.streaming) return;
  loadCheckpoints().then(renderCheckpointDialog);
  checkpointDialog.showModal();
}

function renderCheckpointDialog() {
  checkpointList.innerHTML = "";
  if (!state.checkpoints.length) {
    const empty = document.createElement("div");
    empty.className = "checkpoint-empty";
    empty.textContent = "No checkpoints yet. They are created automatically before each message.";
    checkpointList.appendChild(empty);
    return;
  }
  for (const ck of state.checkpoints) {
    const item = document.createElement("div");
    item.className = "checkpoint-item";

    const label = document.createElement("span");
    label.className = "ck-label";
    label.textContent = ck.label || "Checkpoint";
    label.title = ck.label || "";

    const time = document.createElement("span");
    time.className = "ck-time";
    time.textContent = formatCkTime(ck.created_at);

    const restore = document.createElement("button");
    restore.textContent = "↩ Restore";
    restore.title = "Rewind the conversation to this checkpoint";
    restore.addEventListener("click", () => restoreCheckpoint(ck.id));

    const del = document.createElement("button");
    del.className = "danger";
    del.textContent = "✕";
    del.title = "Delete this checkpoint";
    del.addEventListener("click", async () => {
      try {
        await api(
          `/api/folders/${encodeURIComponent(state.folder)}/conversations/${encodeURIComponent(state.conversationId)}/checkpoints/${encodeURIComponent(ck.id)}`,
          { method: "DELETE" }
        );
        await loadCheckpoints();
        renderCheckpointDialog();
      } catch (e) {
        alert(`Failed to delete checkpoint: ${e.message}`);
      }
    });

    item.append(label, time, restore, del);
    checkpointList.appendChild(item);
  }
}

async function restoreCheckpoint(ckId) {
  if (!confirm("Restore this checkpoint? The current conversation state will be replaced.")) return;
  try {
    await api(
      `/api/folders/${encodeURIComponent(state.folder)}/conversations/${encodeURIComponent(state.conversationId)}/checkpoints/${encodeURIComponent(ckId)}`,
      { method: "POST" }
    );
    // Reload the conversation from the server (now restored).
    const resp = await api(`/api/folders/${encodeURIComponent(state.folder)}`);
    const folder = await resp.json();
    const conv = (folder.conversations || []).find((c) => c.id === state.conversationId);
    if (conv) {
      state.history = conv.messages || [];
      state.toolExecutions = conv.tool_executions || [];
      resetHistoryNav();
      clearChat();
      for (const m of state.history) addMessage(m.role, m.content, { reasoning: m.reasoning });
      renderPersistedToolExecutions();
    }
    checkpointDialog.close();
    await loadCheckpoints();
    refreshTree();
  } catch (e) {
    alert(`Failed to restore checkpoint: ${e.message}`);
  }
}

function openFolderDialog() {
  const delSel = $("#folder-delete-select");
  delSel.innerHTML = "";
  for (const f of state.folders) {
    const opt = document.createElement("option");
    opt.value = f.name;
    opt.textContent = f.name;
    delSel.appendChild(opt);
  }
  $("#folder-name").value = "";
  folderDialog.showModal();
}

async function createFolderFromDialog() {
  const name = $("#folder-name").value.trim();
  if (!name) return;
  try {
    await api("/api/folders", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
    folderDialog.close();
    await loadFolders();
    await switchFolder(name);
  } catch (e) {
    alert(`Failed to create folder: ${e.message}`);
  }
}

async function deleteFolderFromDialog() {
  const name = $("#folder-delete-select").value;
  if (!name) return;
  if (!confirm(`Delete folder "${name}" and all its conversations?`)) return;
  try {
    await api(`/api/folders/${encodeURIComponent(name)}`, { method: "DELETE" });
    folderDialog.close();
    if (state.folder === name) {
      localStorage.removeItem("folder");
      state.folder = "default";
    }
    await loadFolders();
  } catch (e) {
    alert(`Failed to delete folder: ${e.message}`);
  }
}

// ---------- Context dialog ----------
function openContextDialog(name = "") {
  const existing = state.contexts.find((c) => c.name === name);
  $("#context-name").value = existing ? existing.name : "";
  $("#context-content").value = existing ? existing.content : "";
  $("#context-delete").style.display = existing ? "" : "none";
  dialog.showModal();
}

async function saveContextFromDialog() {
  const name = $("#context-name").value.trim();
  const content = $("#context-content").value;
  if (!name) return;
  try {
    await api("/api/contexts", {
      method: "POST",
      body: JSON.stringify({ name, content }),
    });
    dialog.close();
    await loadContexts();
    contextSel.value = name;
    localStorage.setItem("context", name);
  } catch (e) {
    alert(`Failed to save context: ${e.message}`);
  }
}

async function deleteContextFromDialog() {
  const name = $("#context-name").value.trim();
  if (!name) return;
  if (!confirm(`Delete context "${name}"?`)) return;
  try {
    await api(`/api/contexts/${encodeURIComponent(name)}`, { method: "DELETE" });
    dialog.close();
    await loadContexts();
    localStorage.removeItem("context");
  } catch (e) {
    alert(`Failed to delete context: ${e.message}`);
  }
}

// ---------- Composer ----------
function autoResize() {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
}

// ---------- History navigation (↑/↓, like a terminal) ----------
// ArrowUp/ArrowDown in the composer walk through the user messages of the
// active conversation, like shell history. `navIndex` is the current position
// (null = not navigating); `inputDraft` holds whatever was typed when
// navigation started, restored when reaching the end of the history.
let navIndex = null;
let inputDraft = null;
let suppressNavReset = false;

// Extract the reusable text of a user message. Simple string content is
// returned as-is; multimodal content (parts) is flattened to text, dropping
// image file references (`[Fichier: ...]`) but keeping audio transcriptions.
function userMessageText(msg) {
  if (typeof msg.content === "string") return msg.content;
  if (Array.isArray(msg.content)) {
    return msg.content
      .filter((p) => p && p.type === "text" && typeof p.text === "string")
      .map((p) => p.text)
      .filter((t) => !t.startsWith("[Fichier:"))
      .join("\n")
      .trim();
  }
  return "";
}

// The user messages (text only) of the active conversation, oldest first.
function historyUserMessages() {
  return state.history.filter((m) => m.role === "user").map(userMessageText).filter(Boolean);
}

function resetHistoryNav() {
  navIndex = null;
  inputDraft = null;
}

// Walk the user-message history. dir = -1 (ArrowUp) or +1 (ArrowDown).
function navigateHistory(dir) {
  const msgs = historyUserMessages();
  if (!msgs.length) return;
  if (navIndex === null) {
    // Start navigating: save whatever is currently typed.
    inputDraft = inputEl.value;
    navIndex = msgs.length; // position just past the most recent message
  }
  navIndex += dir;
  if (navIndex < 0) navIndex = 0;
  if (navIndex > msgs.length) navIndex = msgs.length;
  suppressNavReset = true;
  inputEl.value = navIndex === msgs.length ? (inputDraft || "") : msgs[navIndex];
  suppressNavReset = false;
  // Move the caret to the end and resize the textarea.
  inputEl.setSelectionRange(inputEl.value.length, inputEl.value.length);
  autoResize();
}

function isCaretOnFirstLine() {
  const pos = inputEl.selectionStart;
  return pos === 0 || inputEl.value.slice(0, pos).indexOf("\n") === -1;
}

function isCaretOnLastLine() {
  const pos = inputEl.selectionEnd;
  return pos === inputEl.value.length || inputEl.value.slice(pos).indexOf("\n") === -1;
}

// ---------- Sidebar resizer ----------
function initResizer() {
  const resizer = $(".resizer");
  const sidebar = $(".sidebar");
  if (!resizer || !sidebar) return;

  resizer.addEventListener("mousedown", (e) => {
    e.preventDefault();
    document.body.classList.add("resizing");
    const startX = e.clientX;
    const startWidth = sidebar.getBoundingClientRect().width;

    const onMove = (ev) => {
      const w = Math.min(Math.max(startWidth + (ev.clientX - startX), 180), 600);
      sidebar.style.width = w + "px";
    };
    const onUp = () => {
      document.body.classList.remove("resizing");
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
    };
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  });
}

// ---------- Theme (day/night) ----------
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  themeToggle.textContent = theme === "light" ? "🌙" : "☀️";
  themeToggle.title = theme === "light" ? "Switch to night mode" : "Switch to day mode";
  // Mermaid theme follows the app theme.
  if (window.mermaid) {
    mermaid.initialize({ startOnLoad: false, theme: theme === "light" ? "default" : "dark", securityLevel: "strict" });
    // Re-render existing diagrams with the new theme.
    const holders = [...document.querySelectorAll(".mermaid[data-source]")];
    if (holders.length) {
      holders.forEach((holder) => {
        const code = holder.dataset.source;
        const renderId = `mermaid-${Math.random().toString(36).slice(2, 10)}`;
        enqueueMermaidRender(renderId, code)
          .then(({ svg }) => {
            if (holder.isConnected) holder.innerHTML = svg;
          })
          .catch((err) => {
            if (holder.isConnected) {
              holder.classList.add("mermaid-error");
              holder.textContent = `⚠️ Could not render diagram: ${err.message}`;
            }
          });
      });
    }
  }
}

function initTheme() {
  const saved = localStorage.getItem("theme");
  const prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
  const theme = saved || (prefersLight ? "light" : "dark");
  applyTheme(theme);
  themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
    applyTheme(next);
    localStorage.setItem("theme", next);
  });
}

// ---------- Tools menu ----------
// The model can call tools (describe_image, read_text_file, search_web,
// fetch_url). The 🧰 button opens a dropdown where the user picks which tools
// are enabled. `state.selectedTools` is null (all enabled) or an array of
// names; the chat request sends it as `tools`.

async function loadTools() {
  try {
    const resp = await api("/api/tools");
    const data = await resp.json();
    state.tools = data.data || [];
    if (typeof data.max_tool_iterations === "number") {
      state.maxToolIterations = data.max_tool_iterations;
    }
    renderToolsMenu();
  } catch (e) {
    // Non-fatal: the chat still works, tools just can't be configured.
    console.warn("Could not load tools:", e.message);
  }
}

function renderToolsMenu() {
  toolsList.innerHTML = "";
  for (const tool of state.tools) {
    const label = document.createElement("label");
    label.className = "tools-item";
    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.value = tool.name;
    chk.checked = state.selectedTools === null || state.selectedTools.includes(tool.name);
    chk.addEventListener("change", () => {
      const names = state.tools.map((t) => t.name);
      const selected = names.filter((n) => {
        const box = toolsList.querySelector(`input[value="${CSS.escape(n)}"]`);
        return box && box.checked;
      });
      state.selectedTools = selected.length === names.length ? null : selected;
      updateToolsToggle();
    });
    const name = document.createElement("span");
    name.className = "tools-item-name";
    name.textContent = tool.name;
    const desc = document.createElement("span");
    desc.className = "tools-item-desc";
    desc.textContent = tool.description || "";
    label.appendChild(chk);
    label.appendChild(name);
    label.appendChild(desc);
    toolsList.appendChild(label);
  }
  // Max tool rounds: a numeric input bound to `state.maxToolIterations`.
  // The value is clamped to 1..=100 and persisted so it survives reloads.
  if (toolsLimitInput) {
    toolsLimitInput.value = state.maxToolIterations;
    toolsLimitInput.addEventListener("change", () => {
      let v = parseInt(toolsLimitInput.value, 10);
      if (Number.isNaN(v)) v = state.maxToolIterations;
      v = Math.min(100, Math.max(1, v));
      state.maxToolIterations = v;
      toolsLimitInput.value = v;
      localStorage.setItem("maxToolIterations", String(v));
    });
  }
  updateToolsToggle();
}

// Highlight the 🧰 button when some (but not all) tools are disabled.
function updateToolsToggle() {
  const allEnabled = state.selectedTools === null;
  const noneEnabled = state.selectedTools !== null && state.selectedTools.length === 0;
  toolsToggle.classList.toggle("partial", !allEnabled && !noneEnabled);
  toolsToggle.classList.toggle("off", noneEnabled);
  toolsToggle.title = allEnabled
    ? "All tools enabled — click to choose"
    : noneEnabled
      ? "No tools enabled — click to choose"
      : "Some tools enabled — click to choose";
}

function toggleToolsMenu(open) {
  const show = open !== undefined ? open : toolsDropdown.hidden;
  toolsDropdown.hidden = !show;
  toolsToggle.classList.toggle("active", show);
}

// ---------- Init ----------
function init() {
  if (window.mermaid) {
    mermaid.initialize({ startOnLoad: false, theme: "dark", securityLevel: "strict" });
  }
  initTheme();
  loadModels();
  loadContexts();
  loadFolders();
  loadTools();
  initResizer();

  // Track whether the user is reading older content: scrolling up disables
  // auto-scroll (streaming won't yank them down) and shows the "↓" button;
  // scrolling back to the bottom re-enables it.
  chatEl.addEventListener("scroll", () => {
    if (isNearBottom()) {
      autoScrollEnabled = true;
      updateJumpLatest();
    } else {
      autoScrollEnabled = false;
      updateJumpLatest();
    }
  });
  jumpLatestBtn.addEventListener("click", scrollToLatest);

  sendBtn.addEventListener("click", () => {
    if (state.streaming) {
      // Stop the in-flight generation.
      if (state.abortController) state.abortController.abort();
    } else {
      sendMessage();
    }
  });
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (state.streaming) {
        // While streaming, Enter sends a steering message (clarification).
        sendMessage(true);
      } else {
        sendMessage();
      }
      return;
    }
    // ↑/↓ walk through the user-message history of this conversation, like a
    // terminal. Only when the caret is on the first/last line, so multiline
    // editing still works.
    if (e.key === "ArrowUp" && isCaretOnFirstLine()) {
      e.preventDefault();
      navigateHistory(-1);
    } else if (e.key === "ArrowDown" && isCaretOnLastLine()) {
      e.preventDefault();
      navigateHistory(1);
    }
  });
  inputEl.addEventListener("input", () => {
    autoResize();
    // Typing (as opposed to a programmatic history navigation) exits history
    // mode so the next ↑ starts from the most recent message again.
    if (!suppressNavReset) resetHistoryNav();
  });
  checkpointsBtn.addEventListener("click", openCheckpointDialog);
  $("#checkpoint-cancel").addEventListener("click", () => checkpointDialog.close());
  if (toolDialog) {
    $("#tool-dialog-cancel").addEventListener("click", () => toolDialog.close());
  }

  modelSel.addEventListener("change", () => {
    localStorage.setItem("model", modelSel.value);
    updateUploadAvailability();
  });
  contextSel.addEventListener("change", () => {
    if (contextSel.value) localStorage.setItem("context", contextSel.value);
    else localStorage.removeItem("context");
  });
  uploadBtn.addEventListener("click", () => {
    if (state.streaming) return;
    fileInput.click();
  });
  fileInput.addEventListener("change", () => {
    handleFile(fileInput.files[0]);
    fileInput.value = "";
  });
  newChatBtn.addEventListener("click", newChat);
  editFolderBtn.addEventListener("click", openFolderDialog);
  $("#folder-create").addEventListener("click", createFolderFromDialog);
  $("#folder-delete").addEventListener("click", deleteFolderFromDialog);
  toolsToggle.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleToolsMenu();
  });
  toolsAllBtn.addEventListener("click", () => {
    state.selectedTools = null;
    renderToolsMenu();
  });
  toolsNoneBtn.addEventListener("click", () => {
    state.selectedTools = [];
    renderToolsMenu();
  });
  // Close the dropdown when clicking outside of it.
  document.addEventListener("click", (e) => {
    if (!toolsMenu.contains(e.target)) toggleToolsMenu(false);
  });
  deepthinkingChk.addEventListener("change", () => localStorage.setItem("deep_thinking", deepthinkingChk.checked));
  deepthinkingChk.checked = localStorage.getItem("deep_thinking") === "true";
  $("#edit-context").addEventListener("click", () => openContextDialog(contextSel.value));
  $("#context-save").addEventListener("click", saveContextFromDialog);
  $("#context-delete").addEventListener("click", deleteContextFromDialog);

  inputEl.focus();
}

init();
