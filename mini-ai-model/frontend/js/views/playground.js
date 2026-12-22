import { api, streamSSE, isAbort, ApiError } from "../api.js";
import {
  esc, icon, errorHTML, emptyHTML, pill, formatMs, formatNumber, formatDate, formatDuration, titleCase,
  toast, confirmAction, openModal, fieldError, optionalNumber, listFromLines, setBusy, truncate, copyText,
} from "../ui.js";

const state = {
  mode: "direct",
  form: {
    prompt: "",
    systemPrompt: "",
    max_tokens: 160,
    temperature: 0.7,
    top_p: 0.95,
    repetition_penalty: 1.1,
    seed: -1,
    stop: "",
  },
  chat: { content: "" },
  sessions: [],
  sessionsLoading: false,
  sessionsError: null,
  activeSessionId: null,
  sessionDetail: null,
  messages: [],
  messagesLoading: false,
  messagesError: null,
  contextWindow: null,
  contextLoading: false,
  contextError: null,
  streaming: false,
  abort: null,
  liveTimer: null,
  run: { phase: "idle", error: null, output: "", latency: null, ttft: null, stats: null, finish: null, model: null, device: null },
  chatRun: { phase: "idle", error: null, latency: null, ttft: null, tokens: null },
};

let section;
let ctxRef;

function loadedModel() {
  const g = ctxRef.global;
  return (g.models && g.models.loaded_model) || (g.inference && g.inference.loaded_model) || (g.runtime && g.runtime.loaded_model) || null;
}

function backendReady() {
  return Boolean(ctxRef.global.inference && ctxRef.global.inference.backend_available);
}

function activeSession() {
  return state.sessions.find((s) => s.session_id === state.activeSessionId) || state.sessionDetail || null;
}

function selectedModelLabel() {
  const g = ctxRef.global;
  return loadedModel() || "no model loaded";
}

/* ---------- rendering ---------- */
function renderNotices() {
  const blocks = [];
  const g = ctxRef.global;
  if (g.errors.inference) {
    blocks.push(`<div class="callout danger">${icon("alert")}<div><strong>Inference endpoint unavailable.</strong> ${esc(g.errors.inference.message)}</div></div>`);
  } else if (g.inference && !g.inference.backend_available) {
    blocks.push(`<div class="callout danger">${icon("alert")}<div><strong>Inference backend unavailable.</strong> ${esc(g.inference.backend_reason || "The server reported no usable backend.")}</div></div>`);
  }
  if (!loadedModel() && !g.errors.inference) {
    blocks.push(`<div class="callout warn">${icon("alert")}<div><strong>No model is loaded.</strong> Requests will be refused by the engine until you load one. <a href="#/models">Open Model Manager →</a></div></div>`);
  }
  return blocks.join("");
}

function renderModeSwitch() {
  return `<div class="segmented" role="group" aria-label="Playground mode">
    <button type="button" data-action="set-mode" data-mode="direct" aria-pressed="${state.mode === "direct"}">Direct stream</button>
    <button type="button" data-action="set-mode" data-mode="chat" aria-pressed="${state.mode === "chat"}">Chat session</button>
  </div>`;
}

function renderMeta(run, live = false) {
  const stats = run.stats || {};
  const lat = run.latency;
  const ttft = run.ttft;
  const items = [];
  items.push(`<span>total <strong data-live="latency">${lat === null || lat === undefined ? (live ? "measuring…" : "—") : esc(formatMs(lat))}</strong></span>`);
  items.push(`<span>TTFT (browser) <strong>${ttft === null || ttft === undefined ? "—" : esc(formatMs(ttft))}</strong></span>`);
  if (stats.time_to_first_token_ms !== null && stats.time_to_first_token_ms !== undefined) items.push(`<span>TTFT (engine) <strong>${esc(formatMs(stats.time_to_first_token_ms))}</strong></span>`);
  if (stats.duration_ms !== null && stats.duration_ms !== undefined) items.push(`<span>engine <strong>${esc(formatMs(stats.duration_ms))}</strong></span>`);
  if (stats.completion_tokens !== null && stats.completion_tokens !== undefined) items.push(`<span>tokens out <strong>${esc(String(stats.completion_tokens))}</strong></span>`);
  if (stats.prompt_tokens !== null && stats.prompt_tokens !== undefined) items.push(`<span>tokens in <strong>${esc(String(stats.prompt_tokens))}</strong></span>`);
  if (stats.tokens_per_second !== null && stats.tokens_per_second !== undefined) items.push(`<span>tok/s <strong>${esc(formatNumber(stats.tokens_per_second, 2))}</strong></span>`);
  if (run.finish) items.push(`<span>finish <strong>${esc(run.finish)}</strong></span>`);
  if (run.model) items.push(`<span>model <strong>${esc(run.model)}</strong></span>`);
  if (run.device) items.push(`<span>device <strong>${esc(run.device)}</strong></span>`);
  if (stats.usage_source) items.push(`<span>usage <strong>${esc(stats.usage_source)}</strong></span>`);
  return `<div class="tape-meta" id="pg-meta">${items.join("")}</div>
    <p class="hint" style="margin-top:var(--s2)">Total and browser TTFT are measured with <code>performance.now()</code> for this request. Engine stats are reported by <code>stats</code> in the final stream chunk.</p>`;
}

function renderDirectOutput() {
  const run = state.run;
  if (run.phase === "idle") {
    return emptyHTML("terminal", "The tape is empty", "Write a prompt and run it. Tokens will appear here as the local model emits them, with timing measured in this browser.");
  }
  let body = "";
  if (run.phase === "streaming") {
    body = `<div class="tape" id="pg-tape"><span class="tok" id="pg-tape-text">${esc(run.output)}</span><span class="dim" id="pg-wait" ${run.output ? "hidden" : ""}>waiting for first token… </span><span class="cursor-blink" aria-hidden="true"></span></div>
      ${renderMeta(run, true)}`;
  } else if (run.phase === "error" || run.phase === "cancelled") {
    body = `${run.phase === "error" ? errorHTML(run.error, { retry: "run-direct" }) : `<div class="callout warn">${icon("alert")}<div><strong>Stopped in the browser.</strong> The connection was aborted from this tab. The engine may finish its current step server-side.</div></div>`}
      ${run.output ? `<div class="tape" style="margin-top:var(--s3)"><span class="tok">${esc(run.output)}</span></div>` : ""}
      ${run.output ? renderMeta(run, false) : ""}`;
  } else {
    body = `<div class="tape" id="pg-tape"><span class="tok">${esc(run.output)}</span></div>${renderMeta(run, false)}`;
  }
  return body;
}

function renderDirect() {
  const f = state.form;
  return `<div class="grid-side">
    <div class="panel stack-lg">
      <div class="panel-head">
        <div><p class="kicker">POST /api/v1/inference/stream</p><p class="panel-title">Prompt</p></div>
        <span class="badge ${loadedModel() ? "badge-accent" : "badge-warn"}">${esc(selectedModelLabel())}</span>
      </div>
      <form id="direct-form" class="form-grid" novalidate>
        <div class="field">
          <label for="pg-prompt">Prompt</label>
          <textarea class="textarea" id="pg-prompt" name="prompt" placeholder="Explain artificial intelligence in three plain sentences." required>${esc(f.prompt)}</textarea>
          <p class="field-error" data-error-for="prompt"></p>
        </div>
        <details ${f.systemPrompt ? "open" : ""}>
          <summary class="field-label" style="cursor:pointer;min-height:32px;display:flex;align-items:center">System instructions (optional)</summary>
          <div class="field" style="margin-top:var(--s2)">
            <label for="pg-system" class="field-label">System prompt</label>
            <textarea class="textarea" id="pg-system" name="systemPrompt" placeholder="Answer concisely and never invent facts.">${esc(f.systemPrompt)}</textarea>
          </div>
        </details>
        <div class="composer-actions">
          <button class="btn btn-primary" type="submit" id="pg-run" ${state.streaming ? "disabled" : ""}>${icon(state.streaming ? "activity" : "play")}<span>${state.streaming ? "Streaming…" : "Run stream"}</span></button>
          ${state.streaming ? `<button class="btn btn-danger" type="button" data-action="stop-generation">${icon("stop")}<span>Stop</span></button>` : ""}
          <span class="spacer"></span>
          <span class="hint">Ctrl / ⌘ + Enter to run</span>
        </div>
      </form>
    </div>
    <div class="stack-lg">
      <div class="panel">
        <div class="panel-head"><div><p class="kicker">Generation</p><p class="panel-title">Sampling controls</p></div></div>
        <div class="form-grid">
          <div class="form-row">
            <div class="field">
              <label for="pg-max">Max output tokens</label>
              <input class="input" id="pg-max" type="number" name="max_tokens" min="1" max="2048" step="1" value="${esc(f.max_tokens)}" data-form="direct" />
            </div>
            <div class="field">
              <label for="pg-seed">Seed (-1 = random)</label>
              <input class="input" id="pg-seed" type="number" name="seed" step="1" value="${esc(f.seed)}" data-form="direct" />
            </div>
          </div>
          <div class="form-row">
            <div class="field">
              <label for="pg-temp">Temperature</label>
              <input class="input" id="pg-temp" type="number" name="temperature" min="0" max="2" step="0.05" value="${esc(f.temperature)}" data-form="direct" />
            </div>
            <div class="field">
              <label for="pg-topp">Top-p</label>
              <input class="input" id="pg-topp" type="number" name="top_p" min="0.01" max="1" step="0.01" value="${esc(f.top_p)}" data-form="direct" />
            </div>
          </div>
          <div class="form-row">
            <div class="field">
              <label for="pg-repeat">Repetition penalty</label>
              <input class="input" id="pg-repeat" type="number" name="repetition_penalty" min="0.5" max="2" step="0.05" value="${esc(f.repetition_penalty)}" data-form="direct" />
            </div>
            <div class="field">
              <label for="pg-stop">Stop sequences</label>
              <input class="input" id="pg-stop" type="text" name="stop" placeholder="comma separated" value="${esc(f.stop)}" data-form="direct" />
            </div>
          </div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-head"><div><p class="kicker">Loaded runtime</p><p class="panel-title">Active engine</p></div></div>
        <dl class="kv">
          <dt>Model</dt><dd class="mono">${esc(loadedModel() || "none")}</dd>
          <dt>Backend</dt><dd>${esc(ctxRef.global.inference?.backend || "—")} ${ctxRef.global.inference?.backend_available ? pill("ok", "available") : pill("error", "unavailable")}</dd>
          <dt>Device</dt><dd>${esc(ctxRef.global.inference?.device || ctxRef.global.runtime?.device || "—")}</dd>
          <dt>Recent runs</dt><dd class="mono">${esc(String(ctxRef.global.inference?.recent_generations ?? 0))}</dd>
        </dl>
      </div>
    </div>
  </div>
  <div class="panel" id="pg-output-panel" style="margin-top:var(--s5)">
    <div class="panel-head">
      <div><p class="kicker">Measured output</p><p class="panel-title">Token tape</p></div>
      ${state.run.output ? `<button class="btn btn-quiet btn-sm" type="button" data-action="copy-output">${icon("copy", "icon-sm")}<span>Copy text</span></button>` : ""}
    </div>
    <div id="pg-output" aria-live="polite">${renderDirectOutput()}</div>
  </div>`;
}

function renderMessages() {
  if (state.messagesLoading) return `<div class="skeleton-grid" aria-hidden="true"><div class="skeleton-line" style="width:46%"></div><div class="skeleton-line" style="width:82%"></div><div class="skeleton-line" style="width:64%"></div><div class="skeleton-line" style="width:74%"></div></div>`;
  if (state.messagesError) return errorHTML(state.messagesError, { retry: "reload-messages" });
  if (!state.messages.length) {
    return emptyHTML("memory", "No turns in this session yet", "Send the first message below. The user turn and the model reply are stored in SQLite for this owner.", "");
  }
  return `<div class="chat" id="pg-chat" aria-live="polite">
    ${state.messages
      .map((m) => {
        const role = m.role || "assistant";
        const live = m.streaming ? ` id="chat-live-body"` : "";
        return `<div class="chat-msg ${esc(role)}">
          <div class="chat-role">${esc(role)}${m.tokens ? ` <span class="chat-meta">${esc(String(m.tokens))} tokens</span>` : ""}${m.optimistic ? ` <span class="chat-meta">sending…</span>` : ""}</div>
          <div class="chat-body"${live}>${esc(m.content || "")}${m.streaming ? '<span class="cursor-blink" aria-hidden="true"></span>' : ""}</div>
        </div>`;
      })
      .join("")}
  </div>`;
}

function renderContextBlock() {
  const s = activeSession();
  if (!s || !state.activeSessionId) {
    return `<div class="callout">${icon("info")}<div>Choose a session from the history panel, or create one, to inspect its budget and context window.</div></div>`;
  }
  const usage = [];
  if (s.strategy) usage.push(`<dt>Strategy</dt><dd class="mono">${esc(s.strategy)}</dd>`);
  if (s.max_context_tokens) usage.push(`<dt>Context budget</dt><dd class="mono">${esc(String(s.max_context_tokens))} tokens</dd>`);
  if (s.reserved_output_tokens !== null && s.reserved_output_tokens !== undefined) usage.push(`<dt>Reserved output</dt><dd class="mono">${esc(String(s.reserved_output_tokens))} tokens</dd>`);
  return `<dl class="kv">${usage.join("") || "<dt>Budget</dt><dd>Server defaults</dd>"}</dl>
    <div style="margin-top:var(--s3)">
      <button class="btn btn-sm" type="button" data-action="inspect-context" ${state.contextLoading ? "disabled" : ""}>${icon("layers", "icon-sm")}<span>${state.contextLoading ? "Building…" : "Preview context window"}</span></button>
    </div>
    ${state.contextError ? `<div style="margin-top:var(--s3)">${errorHTML(state.contextError, { retry: "inspect-context", compact: true })}</div>` : ""}
    ${state.contextWindow ? `<pre class="code-block" style="margin-top:var(--s3)" tabindex="0" aria-label="Context window returned by the API">${esc(JSON.stringify(state.contextWindow, null, 2))}</pre>` : ""}`;
}

function renderChat() {
  const s = activeSession();
  const cr = state.chatRun;
  const chatNotice = cr.phase === "error"
    ? errorHTML(cr.error, { retry: "retry-chat" })
    : cr.phase === "cancelled"
      ? `<div class="callout warn">${icon("alert")}<div><strong>Stopped in the browser.</strong> The reply may not be stored. Refresh the session to see what the server saved.</div></div>`
      : "";
  const doneMeta = cr.phase === "done"
    ? `<div class="tape-meta"><span>total <strong>${esc(formatMs(cr.latency))}</strong></span><span>TTFT (browser) <strong>${esc(cr.ttft === null ? "—" : formatMs(cr.ttft))}</strong></span>${cr.tokens !== null ? `<span>reply tokens <strong>${esc(String(cr.tokens))}</strong></span>` : ""}<span>measured in this browser</span></div>`
    : "";
  return `<div class="grid-side">
    <div class="panel stack-lg">
      <div class="panel-head">
        <div>
          <p class="kicker">POST /api/v1/conversations/sessions/{id}/stream</p>
          <p class="panel-title">${esc(s ? s.title || "Untitled session" : "No session selected")}</p>
        </div>
        <div class="view-actions">
          ${s ? `<button class="btn btn-sm" type="button" data-action="inspect-context">${icon("layers", "icon-sm")}<span>Context</span></button>
          <button class="btn btn-sm" type="button" data-action="reset-session">${icon("refresh", "icon-sm")}<span>Reset</span></button>
          <button class="btn btn-sm btn-danger" type="button" data-action="delete-session" data-id="${esc(s.session_id)}">${icon("trash", "icon-sm")}<span>Delete</span></button>` : ""}
        </div>
      </div>
      ${chatNotice}
      <div id="pg-chat-area">${state.activeSessionId ? renderMessages() : emptyHTML("memory", "Pick or start a conversation", "Select a stored session on the right, or send a message below and Studio will create a session for it.", `<button class="btn btn-primary btn-sm" type="button" data-action="new-session">${icon("plus", "icon-sm")}<span>New session</span></button>`)}</div>
      ${doneMeta}
      ${state.contextWindow || state.contextError ? `<div>${renderContextBlock()}</div>` : ""}
      <form id="chat-form" class="composer" novalidate>
        <label for="pg-chat-input" class="field-label">Message</label>
        <textarea class="textarea" id="pg-chat-input" name="content" placeholder="Ask a follow-up. The conversation's system instructions and history are applied server-side." ${state.streaming ? "disabled" : ""}>${esc(state.chat.content)}</textarea>
        <p class="field-error" data-error-for="content"></p>
        <div class="composer-actions">
          <button class="btn btn-primary" type="submit" ${state.streaming ? "disabled" : ""}>${icon(state.streaming ? "activity" : "send")}<span>${state.streaming ? "Streaming…" : "Send message"}</span></button>
          ${state.streaming ? `<button class="btn btn-danger" type="button" data-action="stop-generation">${icon("stop")}<span>Stop</span></button>` : ""}
          <span class="spacer"></span>
          <span class="hint">${state.activeSessionId ? "Stored under this session" : "Creates a new session on send"}</span>
        </div>
      </form>
    </div>
    <div class="panel">
      <div class="panel-head"><div><p class="kicker">Session budget</p><p class="panel-title">Context window</p></div></div>
      ${renderContextBlock()}
    </div>
  </div>`;
}

function renderSessions() {
  let body = "";
  if (state.sessionsLoading) {
    body = `<div class="skeleton-grid" aria-hidden="true"><div class="skeleton-line" style="width:80%"></div><div class="skeleton-line" style="width:66%"></div><div class="skeleton-line" style="width:74%"></div></div>`;
  } else if (state.sessionsError) {
    body = errorHTML(state.sessionsError, { retry: "load-sessions", compact: true });
  } else if (!state.sessions.length) {
    body = `<p class="hint">No stored sessions for owner <code>${esc(ctxRef.owner())}</code> yet. Create one to start a chat with history.</p>`;
  } else {
    body = `<div class="session-list">
      ${state.sessions
        .map((s) => `<div class="session-row">
          <button class="session-item ${s.session_id === state.activeSessionId ? "active" : ""}" type="button" data-action="select-session" data-id="${esc(s.session_id)}" aria-pressed="${s.session_id === state.activeSessionId}">
            <span class="session-title">${esc(s.title || "Untitled session")}</span>
            <span class="session-meta"><span>${esc(formatDate(s.updated_at))}</span><span>${esc(s.strategy || "default")}</span></span>
          </button>
          <button class="icon-btn" type="button" data-action="delete-session" data-id="${esc(s.session_id)}" aria-label="Delete session ${esc(s.title || s.session_id)}" title="Delete session">${icon("trash", "icon-sm")}</button>
        </div>`)
        .join("")}
    </div>`;
  }
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">Owner · ${esc(ctxRef.owner())}</p><p class="panel-title">Chat history</p></div>
      <button class="btn btn-sm btn-primary" type="button" data-action="new-session">${icon("plus", "icon-sm")}<span>New session</span></button>
    </div>
    ${body}
  </div>`;
}

function render() {
  const body = state.mode === "direct" ? renderDirect() : renderChat();
  section.querySelector("#playground-root").innerHTML = `
    <div class="panel" style="padding:var(--s3) var(--s4)">
      <div class="panel-head" style="margin-bottom:0;align-items:center">
        <div><p class="kicker" style="margin:0">Playground mode</p></div>
        ${renderModeSwitch()}
      </div>
    </div>
    ${renderNotices() ? `<div class="stack-lg">${renderNotices()}</div>` : ""}
    <div id="pg-mode-body">${body}</div>
    ${renderSessions()}`;
}

/* ---------- data ---------- */
async function loadSessions() {
  state.sessionsLoading = true;
  state.sessionsError = null;
  if (state.mode === "chat") render();
  try {
    const data = await api("/api/v1/conversations/sessions", { query: { owner_id: ctxRef.owner(), limit: 100 } });
    state.sessions = Array.isArray(data.sessions) ? data.sessions : [];
    if (state.activeSessionId && !state.sessions.some((s) => s.session_id === state.activeSessionId)) {
      state.activeSessionId = null;
      state.messages = [];
      state.sessionDetail = null;
    }
  } catch (err) {
    state.sessionsError = err;
  } finally {
    state.sessionsLoading = false;
  }
  render();
  if (state.mode === "chat" && state.activeSessionId && !state.messagesLoading) {
    await loadMessages(state.activeSessionId);
  }
}

async function loadMessages(sessionId) {
  if (!sessionId) return;
  state.messagesLoading = true;
  state.messagesError = null;
  if (state.mode === "chat") render();
  try {
    const data = await api(`/api/v1/conversations/sessions/${encodeURIComponent(sessionId)}/messages`, { query: { owner_id: ctxRef.owner(), limit: 500 } });
    state.messages = Array.isArray(data.messages) ? data.messages : [];
  } catch (err) {
    state.messagesError = err;
  } finally {
    state.messagesLoading = false;
  }
  render();
  scrollChatToBottom();
}

function scrollChatToBottom() {
  const chat = section.querySelector("#pg-chat");
  if (chat) chat.scrollTop = chat.scrollHeight;
}

async function createSession({ title, systemInstructions, strategy, maxContext, reservedOutput, switchMode = true } = {}) {
  const body = { owner_id: ctxRef.owner() };
  if (title) body.title = title;
  if (systemInstructions) body.system_instructions = systemInstructions;
  if (strategy) body.strategy = strategy;
  const maxTokens = optionalNumber(maxContext);
  if (maxTokens !== undefined) body.max_context_tokens = maxTokens;
  const reserved = optionalNumber(reservedOutput);
  if (reserved !== undefined) body.reserved_output_tokens = reserved;
  const session = await api("/api/v1/conversations/sessions", { method: "POST", body });
  state.activeSessionId = session.session_id;
  state.sessionDetail = session;
  state.messages = [];
  state.contextWindow = null;
  state.contextError = null;
  if (switchMode) state.mode = "chat";
  await loadSessions();
  await loadMessages(session.session_id);
  return session;
}

function promptNewSession() {
  openModal({
    title: "New conversation session",
    kicker: "POST /api/v1/conversations/sessions",
    submitLabel: "Create session",
    bodyHTML: `<div class="field">
        <label for="ns-title">Title</label>
        <input class="input" id="ns-title" name="title" maxlength="200" placeholder="e.g. Release checklist review" />
      </div>
      <div class="field">
        <label for="ns-system">System instructions</label>
        <textarea class="textarea" id="ns-system" name="system_instructions" maxlength="20000" placeholder="You are a careful assistant. If the answer is not in the conversation, say so."></textarea>
      </div>
      <div class="form-row">
        <div class="field">
          <label for="ns-strategy">Overflow strategy</label>
          <select class="select" id="ns-strategy" name="strategy">
            <option value="">Server default</option>
            <option value="drop_oldest">Drop oldest turns</option>
            <option value="summarise">Summarise older turns</option>
            <option value="error">Fail on overflow</option>
          </select>
        </div>
        <div class="field">
          <label for="ns-max">Max context tokens (optional)</label>
          <input class="input" id="ns-max" type="number" min="128" step="1" placeholder="server default" name="max_context_tokens" />
        </div>
        <div class="field">
          <label for="ns-reserved">Reserved output tokens (optional)</label>
          <input class="input" id="ns-reserved" type="number" min="0" step="1" placeholder="server default" name="reserved_output_tokens" />
        </div>
      </div>
      <p class="field-hint">Sessions are isolated by owner. Changing the owner in System Settings gives you a separate history.</p>`,
    async onSubmit(fd) {
      const result = await createSession({
        title: fd.get("title").trim(),
        systemInstructions: fd.get("system_instructions").trim(),
        strategy: fd.get("strategy"),
        maxContext: fd.get("max_context_tokens"),
        reservedOutput: fd.get("reserved_output_tokens"),
      });
      toast("Session created", { tone: "ok", sub: result.title || result.session_id });
      return true;
    },
  });
}

/* ---------- direct streaming ---------- */
function liveTick() {
  if (!state.streaming || state.run.phase !== "streaming") return;
  const start = state.run.startedAt;
  const cell = section.querySelector('[data-live="latency"]');
  if (cell && start) cell.textContent = formatMs(performance.now() - start);
}

function validateDirect() {
  const form = section.querySelector("#direct-form");
  const prompt = state.form.prompt.trim();
  fieldError(form, "prompt", prompt ? "" : "Enter a prompt before running the model.");
  if (!prompt) {
    const input = form.elements.prompt;
    if (input) input.focus();
    return false;
  }
  return true;
}

async function runDirect() {
  if (state.streaming) return;
  if (!validateDirect()) return;
  const f = state.form;
  const body = {
    prompt: f.prompt.trim(),
    system_prompt: f.systemPrompt.trim() || null,
    max_tokens: Math.max(1, Math.min(2048, Math.round(Number(f.max_tokens) || 160))),
    temperature: Math.max(0, Math.min(2, Number(f.temperature))),
    top_p: Math.max(0.01, Math.min(1, Number(f.top_p))),
    repetition_penalty: Math.max(0.5, Math.min(2, Number(f.repetition_penalty))),
    seed: Math.round(Number(f.seed) || -1),
    stop: listFromLines(f.stop),
  };
  const model = loadedModel();
  if (model) body.model_id = model;
  state.abort = new AbortController();
  state.run = {
    phase: "streaming", error: null, output: "", latency: null, ttft: null, stats: null, finish: null,
    model, device: ctxRef.global.inference?.device || ctxRef.global.runtime?.device || null
  };
  state.run.startedAt = performance.now();
  state.streaming = true;
  render();
  scrollToOutput();
  clearInterval(state.liveTimer);
  state.liveTimer = setInterval(liveTick, 100);
  try {
    await streamSSE("/api/v1/inference/stream", {
      body,
      signal: state.abort.signal,
      async onEvent(event, data) {
        if (event === "error") {
          throw new ApiError((data && data.message) || "The engine reported a streaming error.", { code: (data && data.code) || "stream_error", status: 500 });
        }
        if (!data || typeof data !== "object") return;
        if (typeof data.delta === "string" && data.delta) {
          if (state.run.ttft === null) state.run.ttft = performance.now() - state.run.startedAt;
          state.run.output += data.delta;
          const tapeText = section.querySelector("#pg-tape-text");
          const wait = section.querySelector("#pg-wait");
          if (wait) wait.hidden = true;
          if (tapeText) tapeText.textContent = state.run.output;
          scrollTape();
        }
        if (data.done) {
          state.run.stats = data.stats || null;
          state.run.finish = data.finish_reason || null;
        }
      },
    });
    state.run.latency = performance.now() - state.run.startedAt;
    state.run.phase = "done";
  } catch (err) {
    state.run.latency = performance.now() - state.run.startedAt;
    if (isAbort(err)) {
      state.run.phase = "cancelled";
    } else {
      state.run.phase = "error";
      state.run.error = err;
      toast("Generation failed", { tone: "error", sub: err.message });
    }
  } finally {
    clearInterval(state.liveTimer);
    state.liveTimer = null;
    state.streaming = false;
    state.abort = null;
    render();
    scrollToOutput();
    ctxRef.refreshGlobal({ quiet: true });
  }
}

function scrollToOutput() {
  const panel = section.querySelector("#pg-output-panel");
  if (panel) panel.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function scrollTape() {
  const tape = section.querySelector("#pg-tape");
  if (tape) tape.scrollTop = tape.scrollHeight;
}

function stopGeneration() {
  if (state.abort) {
    const btn = section.querySelector('[data-action="stop-generation"]');
    if (btn) setBusy(btn, true, "Stopping…");
    state.abort.abort();
  }
}

/* ---------- chat ---------- */
async function selectSession(id) {
  if (!id || state.streaming) return;
  state.mode = "chat";
  state.activeSessionId = id;
  state.messages = [];
  state.contextWindow = null;
  state.contextError = null;
  state.chatRun = { phase: "idle", error: null, latency: null, ttft: null, tokens: null };
  const s = state.sessions.find((x) => x.session_id === id);
  state.sessionDetail = s || null;
  render();
  await Promise.all([loadMessages(id), loadSessionDetail(id)]);
}

async function loadSessionDetail(id) {
  try {
    const detail = await api(`/api/v1/conversations/sessions/${encodeURIComponent(id)}`, { query: { owner_id: ctxRef.owner() } });
    if (state.activeSessionId === id) {
      state.sessionDetail = detail;
      if (state.mode === "chat") render();
    }
  } catch {
    /* list data is enough for display; detail errors are not blocking */
  }
}

async function inspectContext() {
  if (!state.activeSessionId) return;
  state.contextLoading = true;
  state.contextError = null;
  render();
  try {
    state.contextWindow = await api(`/api/v1/conversations/sessions/${encodeURIComponent(state.activeSessionId)}/context`, {
      method: "POST",
      body: { owner_id: ctxRef.owner(), prompt: "" },
    });
  } catch (err) {
    state.contextError = err;
    state.contextWindow = null;
  } finally {
    state.contextLoading = false;
    if (state.mode === "chat") render();
  }
}

async function resetSession() {
  if (!state.activeSessionId) return;
  const ok = await confirmAction({
    title: "Reset this session?",
    message: "All turns in this conversation will be removed. System instructions and session settings are kept.",
    confirmLabel: "Reset session",
  });
  if (!ok) return;
  try {
    await api(`/api/v1/conversations/sessions/${encodeURIComponent(state.activeSessionId)}/reset`, {
      method: "POST",
      body: { owner_id: ctxRef.owner() },
    });
    state.contextWindow = null;
    state.chatRun = { phase: "idle", error: null, latency: null, ttft: null, tokens: null };
    await loadMessages(state.activeSessionId);
    toast("Session reset", { tone: "ok" });
  } catch (err) {
    toast("Could not reset session", { tone: "error", sub: err.message });
  }
}

async function deleteSession(id) {
  if (!id || state.streaming) return;
  const target = state.sessions.find((s) => s.session_id === id);
  const ok = await confirmAction({
    title: "Delete this session?",
    message: `“${target?.title || "Untitled session"}” and its stored turns will be permanently deleted for owner ${ctxRef.owner()}.`,
    confirmLabel: "Delete session",
  });
  if (!ok) return;
  try {
    await api(`/api/v1/conversations/sessions/${encodeURIComponent(id)}`, { method: "DELETE", query: { owner_id: ctxRef.owner() } });
    if (state.activeSessionId === id) {
      state.activeSessionId = null;
      state.messages = [];
      state.sessionDetail = null;
      state.contextWindow = null;
    }
    toast("Session deleted", { tone: "ok" });
    await loadSessions();
  } catch (err) {
    toast("Could not delete session", { tone: "error", sub: err.message });
  }
}

async function sendChat() {
  if (state.streaming) return;
  const form = section.querySelector("#chat-form");
  const content = state.chat.content.trim();
  if (form) fieldError(form, "content", content ? "" : "Write a message before sending.");
  if (!content) {
    const input = section.querySelector("#pg-chat-input");
    if (input) input.focus();
    return;
  }
  const started = performance.now();
  state.abort = new AbortController();
  state.streaming = true;
  state.chatRun = { phase: "streaming", error: null, latency: null, ttft: null, tokens: null };
  let sessionId = state.activeSessionId;
  let createdHere = false;
  try {
    if (!sessionId) {
      const session = await createSession({ title: truncate(content, 60), switchMode: true });
      sessionId = session.session_id;
      createdHere = true;
      state.mode = "chat";
    }
    state.chat.content = "";
    state.contextWindow = null;
    state.messages = [
      ...state.messages,
      { role: "user", content, tokens: 0, optimistic: true },
      { role: "assistant", content: "", tokens: 0, streaming: true },
    ];
    render();
    scrollChatToBottom();
    let ttft = null;
    let liveText = "";
    await streamSSE(`/api/v1/conversations/sessions/${encodeURIComponent(sessionId)}/stream`, {
      body: { owner_id: ctxRef.owner(), content },
      signal: state.abort.signal,
      async onEvent(event, data) {
        if (event === "error") {
          throw new ApiError((data && data.message) || "The engine reported a streaming error.", { code: (data && data.code) || "stream_error", status: 500 });
        }
        if (!data || typeof data !== "object") return;
        if (typeof data.delta === "string" && data.delta) {
          if (ttft === null) ttft = performance.now() - started;
          liveText += data.delta;
          const bubble = section.querySelector("#chat-live-body");
          if (bubble) {
            bubble.textContent = liveText;
            const cursor = document.createElement("span");
            cursor.className = "cursor-blink";
            cursor.setAttribute("aria-hidden", "true");
            bubble.appendChild(cursor);
          }
          scrollChatToBottom();
        }
        if (data.done) {
          state.chatRun.tokens = data.reply && data.reply.tokens !== undefined ? data.reply.tokens : null;
        }
      },
    });
    state.chatRun.phase = "done";
    state.chatRun.latency = performance.now() - started;
    state.chatRun.ttft = ttft;
  } catch (err) {
    state.chatRun.latency = performance.now() - started;
    if (isAbort(err)) {
      state.chatRun.phase = "cancelled";
      state.chatRun.error = null;
    } else {
      state.chatRun.phase = "error";
      state.chatRun.error = err;
      state.chat.content = content;
      toast("Message failed", { tone: "error", sub: err.message });
    }
  } finally {
    state.streaming = false;
    state.abort = null;
    if (sessionId) {
      await loadSessions();
      await loadMessages(sessionId);
      if (!createdHere) await loadSessionDetail(sessionId);
    } else {
      render();
    }
  }
}

/* ---------- events ---------- */
function bindEvents() {
  section.addEventListener("input", (event) => {
    const el = event.target;
    if (!el.matches("[data-form='direct']")) return;
    const name = el.getAttribute("name");
    if (name in state.form) state.form[name] = el.value;
  });

  section.addEventListener("input", (event) => {
    const el = event.target;
    if (el.id === "pg-prompt") {
      state.form.prompt = el.value;
      const form = el.closest("form");
      if (form && el.value.trim()) fieldError(form, "prompt", "");
    } else if (el.id === "pg-system") {
      state.form.systemPrompt = el.value;
    } else if (el.id === "pg-chat-input") {
      state.chat.content = el.value;
      const form = el.closest("form");
      if (form && el.value.trim()) fieldError(form, "content", "");
    }
  });

  section.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      const form = event.target.closest("form");
      if (form) {
        event.preventDefault();
        form.requestSubmit();
      }
    }
  });

  section.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (event.target.id === "direct-form") await runDirect();
    else if (event.target.id === "chat-form") await sendChat();
  });

  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "set-mode") {
      if (state.streaming) {
        toast("Stop the current stream before switching modes", { tone: "warn" });
        return;
      }
      state.mode = btn.dataset.mode;
      render();
      if (state.mode === "chat" && state.activeSessionId && !state.messages.length) loadMessages(state.activeSessionId);
    } else if (action === "run-direct") {
      await runDirect();
    } else if (action === "retry-chat") {
      await sendChat();
    } else if (action === "stop-generation") {
      stopGeneration();
    } else if (action === "copy-output") {
      await copyText(state.run.output, "Generated text copied");
    } else if (action === "new-session") {
      if (state.streaming) return;
      promptNewSession();
    } else if (action === "select-session") {
      await selectSession(btn.dataset.id);
    } else if (action === "delete-session") {
      event.stopPropagation();
      await deleteSession(btn.dataset.id);
    } else if (action === "reset-session") {
      await resetSession();
    } else if (action === "inspect-context") {
      await inspectContext();
    } else if (action === "load-sessions") {
      await loadSessions();
    } else if (action === "reload-messages") {
      await loadMessages(state.activeSessionId);
    }
  });
}

/* ---------- public ---------- */
export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  state.run = { phase: "idle", error: null, output: "", latency: null, ttft: null, stats: null, finish: null, model: null, device: null };
  state.chatRun = { phase: "idle", error: null, latency: null, ttft: null, tokens: null };
  section.querySelector("#playground-root").innerHTML = `<div class="skeleton-grid"><div class="skeleton-line" style="width:32%"></div><div class="skeleton-line" style="width:88%"></div><div class="skeleton-line" style="width:64%"></div></div>`;
  bindEvents();
  window.addEventListener("mie:global", () => {
    if (!section || section.hidden || state.streaming) return;
    render();
  });
  state.sessionsLoading = true;
  render();
  await loadSessions();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  if (state.streaming) return;
  await loadSessions();
}
