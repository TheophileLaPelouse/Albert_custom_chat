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
  attachments: [], // [{kind: "image"|"audio", dataUrl?, text?, filename}]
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
const websearchChk = $("#websearch");
const deepthinkingChk = $("#deepthinking");
const dialog = $("#context-dialog");
const folderDialog = $("#folder-dialog");
const uploadBtn = $("#upload");
const fileInput = $("#file-input");
const attachmentsEl = $("#attachments");
const themeToggle = $("#theme-toggle");
const jumpLatestBtn = $("#jump-latest");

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
    // User message: render text + any attached images.
    const parts = contentToParts(content);
    for (const part of parts) {
      if (part.type === "image_url" && part.image_url && part.image_url.url) {
        const img = document.createElement("img");
        img.className = "attached-image";
        img.src = part.image_url.url;
        img.alt = "attached image";
        bubble.appendChild(img);
      } else if (part.type === "text" && part.text) {
        const span = document.createElement("span");
        span.textContent = part.text;
        bubble.appendChild(span);
      }
    }
  }
  wrap.appendChild(bubble);
  if (extra.meta) {
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = extra.meta;
    wrap.appendChild(meta);
  }
  chatEl.appendChild(wrap);
  if (autoScrollEnabled) scrollToBottom();
  updateJumpLatest();
  return { wrap, bubble };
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

// The upload button is only useful when the selected model can see images
// (audio is transcribed server-side, so it works for any model).
function selectedModel() {
  return state.models.find((m) => m.id === modelSel.value) || null;
}

function updateUploadAvailability() {
  const m = selectedModel();
  const vision = !!(m && m.capabilities && m.capabilities.vision);
  uploadBtn.title = vision
    ? "Attach an image (sent to the model) or audio (transcribed)"
    : "Attach audio (transcribed) — this model cannot see images";
  uploadBtn.classList.toggle("disabled", !vision && !state.attachments.length);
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
async function sendMessage() {
  const text = inputEl.value.trim();
  if ((!text && !state.attachments.length) || state.streaming) return;

  const model = modelSel.value;
  if (!model) {
    addMessage("assistant", "No model selected — pick one from the dropdown.", { error: true });
    return;
  }

  // Build the user message content: text + image parts.
  const parts = [];
  if (text) parts.push({ type: "text", text });
  for (const att of state.attachments) {
    if (att.kind === "image" && att.dataUrl) {
      parts.push({ type: "image_url", image_url: { url: att.dataUrl } });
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
  clearAttachments();
  autoResize();

  const assistant = addMessage("assistant", "");
  assistant.bubble.classList.add("typing");
  state.streaming = true;
  state.abortController = new AbortController();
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
    web_search: websearchChk.checked,
    deep_thinking: deepthinkingChk.checked,
    folder: state.folder,
    conversation_id: state.conversationId,
  };

  let full = "";
  let thinking = "";
  let usage = null;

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
    refreshTree();
  } catch (e) {
    assistant.bubble.classList.remove("typing");
    collapseThinking();
    if (e.name === "AbortError") {
      // User clicked Stop: keep the partial reply visible, mark it as stopped,
      // and roll back the user message so a retry doesn't duplicate it.
      renderMarkdown(assistant.bubble, full || "(stopped)");
      const meta = document.createElement("div");
      meta.className = "meta stopped-meta";
      meta.textContent = "⏹ Stopped — partial response not saved";
      assistant.wrap.appendChild(meta);
      state.history.pop();
    } else {
      assistant.bubble.textContent = `Error: ${e.message}`;
      assistant.bubble.classList.add("error-bubble");
      // Roll back the user message so a retry doesn't duplicate it.
      state.history.pop();
    }
  } finally {
    state.streaming = false;
    state.abortController = null;
    setBusy(false);
  }
}

function setBusy(busy) {
  // The send button doubles as the Stop button while streaming, so it must
  // stay clickable (only the input is disabled).
  inputEl.disabled = busy;
  sendBtn.textContent = busy ? "⏹ Stop" : "Send";
  sendBtn.classList.toggle("stop", busy);
}

// ---------- Attachments (image / audio upload) ----------
function renderAttachments() {
  attachmentsEl.innerHTML = "";
  for (let i = 0; i < state.attachments.length; i++) {
    const att = state.attachments[i];
    const chip = document.createElement("div");
    chip.className = "attachment-chip";
    if (att.kind === "image" && att.dataUrl) {
      const img = document.createElement("img");
      img.src = att.dataUrl;
      img.alt = att.filename;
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

  if (isImage) {
    // Read locally and attach as a data URL — no server round-trip needed.
    const reader = new FileReader();
    reader.onload = () => {
      state.attachments.push({
        kind: "image",
        dataUrl: reader.result,
        filename: file.name,
      });
      renderAttachments();
      updateUploadAvailability();
    };
    reader.onerror = () => alert("Could not read the image file.");
    reader.readAsDataURL(file);
    return;
  }

  // Audio: upload to the server, which transcribes it with whisper.
  const form = new FormData();
  form.append("file", file);
  try {
    const resp = await api("/api/upload", { method: "POST", body: form });
    const data = await resp.json();
    if (data.kind === "audio" && data.text) {
      state.attachments.push({
        kind: "audio",
        text: data.text,
        filename: file.name,
      });
      renderAttachments();
      updateUploadAvailability();
    } else {
      alert("Transcription returned no text.");
    }
  } catch (e) {
    alert(`Transcription failed: ${e.message}`);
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
    localStorage.setItem("folder", folderName);
    clearChat();
    for (const m of state.history) addMessage(m.role, m.content);
    highlightActive();
  } catch (e) {
    addMessage("assistant", `Could not load conversation: ${e.message}`, { error: true });
  }
}

async function switchFolder(name) {
  state.folder = name;
  state.conversationId = null;
  state.history = [];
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
      for (const m of state.history) addMessage(m.role, m.content);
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
      clearChat();
    }
    await loadFolders();
  } catch (e) {
    alert(`Failed to delete conversation: ${e.message}`);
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

// ---------- Init ----------
function init() {
  if (window.mermaid) {
    mermaid.initialize({ startOnLoad: false, theme: "dark", securityLevel: "strict" });
  }
  initTheme();
  loadModels();
  loadContexts();
  loadFolders();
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
      sendMessage();
    }
  });
  inputEl.addEventListener("input", autoResize);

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
  websearchChk.addEventListener("change", () => localStorage.setItem("web_search", websearchChk.checked));
  deepthinkingChk.addEventListener("change", () => localStorage.setItem("deep_thinking", deepthinkingChk.checked));
  websearchChk.checked = localStorage.getItem("web_search") === "true";
  deepthinkingChk.checked = localStorage.getItem("deep_thinking") === "true";
  $("#edit-context").addEventListener("click", () => openContextDialog(contextSel.value));
  $("#context-save").addEventListener("click", saveContextFromDialog);
  $("#context-delete").addEventListener("click", deleteContextFromDialog);

  inputEl.focus();
}

init();
