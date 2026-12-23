import { api, streamSSE, isAbort } from "../api.js";
import {
  esc, icon, errorHTML, emptyHTML, pill, formatMs, formatNumber, formatDate, titleCase,
  toast, confirmAction, openModal, fieldError, optionalNumber, listFromLines, setBusy, truncate, copyText,
} from "../ui.js";

const initialState = () => ({
  mode: "chat",
  scope: `mie.studio.session.v1:${JSON.stringify([ctxRef.config().apiBase || window.location.origin, ctxRef.owner()])}`,
  drafts: new Map(),
  mutating: false,
  generationId: null,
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
  sessionsLoading: null,
  sessionsError: null,
  activeSessionId: null,
  messages: [],
  messagesLoading: null,
  messagesError: null,
  contextWindow: null,
  contextLoading: null,
  contextError: null,
  streaming: false,
  abort: null,
  liveTimer: null,
  run: { phase: "idle" },
  chatRun: { phase: "idle" },
});

let state;
let section;
let ctxRef;

function loadedModel() {
  return ctxRef.global.runtime?.loaded_model || null;
}

function backendReady() {
  const { runtime, inference } = ctxRef.global;
  return Boolean(loadedModel() && runtime.inference_ready && runtime.backend_available && inference?.backend_available !== false);
}

function busy() {
  return state.streaming || state.mutating;
}

function activeSession() {
  return state.sessions.find((s) => s.session_id === state.activeSessionId)
    || (state.activeSessionId ? { session_id: state.activeSessionId, title: "Saved conversation" } : null);
}

/* ---------- rendering ---------- */
function renderNotices() {
  if (backendReady()) return "";
  const { runtime, inference, errors } = ctxRef.global;
  if (!runtime) {
    return errors.runtime
      ? `<div class="callout danger" role="alert">${icon("alert")}<div>Couldn’t check the model. ${esc(errors.runtime.message)} <a href="#/settings">Check connection</a></div></div>`
      : `<p class="hint" role="status">Checking model readiness…</p>`;
  }
  if (!runtime.backend_available || inference?.backend_available === false) {
    const reason = !runtime.backend_available ? runtime.backend_reason : inference.backend_reason;
    return `<div class="callout danger" role="alert">${icon("alert")}<div><strong>Model engine unavailable.</strong> ${esc(reason)} <a href="#/settings">Check connection</a></div></div>`;
  }
  const message = ["loading", "unloading"].includes(runtime.model_state)
    ? `Model ${runtime.model_state}. Refresh when it finishes.`
    : runtime.runtime_error || (loadedModel() ? "The model isn’t ready. Reload it to continue." : "Choose an installed model and select Load to start generating replies.");
  return `<div class="callout warn" role="status">${icon("alert")}<div>${esc(message)} <a href="#/models">Open Model Manager →</a></div></div>`;
}

function renderModeSwitch() {
  return `<div class="segmented" role="group" aria-label="Playground mode">
    <button type="button" data-action="set-mode" data-mode="chat" aria-pressed="${state.mode === "chat"}" ${busy() ? "disabled" : ""}>Chat session</button>
    <button type="button" data-action="set-mode" data-mode="direct" aria-pressed="${state.mode === "direct"}" ${busy() ? "disabled" : ""}>Direct stream</button>
  </div>`;
}

function renderMeta(run, live = false) {
  const stats = run.stats || {};
  const lat = run.latency;
  const ttft = run.ttft;
  const items = [];
  items.push(`<span>total <strong data-live="latency">${lat === null || lat === undefined ? (live ? "measuring…" : "—") : esc(formatMs(lat))}</strong></span>`);
  items.push(`<span>First token <strong>${ttft === null || ttft === undefined ? "—" : esc(formatMs(ttft))}</strong></span>`);
  if (stats.time_to_first_token_ms !== null && stats.time_to_first_token_ms !== undefined) items.push(`<span>First token (engine) <strong>${esc(formatMs(stats.time_to_first_token_ms))}</strong></span>`);
  if (stats.duration_ms !== null && stats.duration_ms !== undefined) items.push(`<span>engine <strong>${esc(formatMs(stats.duration_ms))}</strong></span>`);
  if (stats.completion_tokens !== null && stats.completion_tokens !== undefined) items.push(`<span>tokens out <strong>${esc(String(stats.completion_tokens))}</strong></span>`);
  if (stats.prompt_tokens !== null && stats.prompt_tokens !== undefined) items.push(`<span>tokens in <strong>${esc(String(stats.prompt_tokens))}</strong></span>`);
  if (stats.tokens_per_second !== null && stats.tokens_per_second !== undefined) items.push(`<span>tok/s <strong>${esc(formatNumber(stats.tokens_per_second, 2))}</strong></span>`);
  if (run.finish) items.push(`<span>finish <strong>${esc(run.finish)}</strong></span>`);
  if (run.model) items.push(`<span>model <strong>${esc(run.model)}</strong></span>`);
  if (run.device) items.push(`<span>device <strong>${esc(run.device)}</strong></span>`);
  if (stats.usage_source) items.push(`<span>usage <strong>${esc(stats.usage_source)}</strong></span>`);
  return `<div class="tape-meta" id="pg-meta">${items.join("")}</div>`;
}

function renderDirectOutput() {
  const run = state.run;
  if (run.phase === "idle") {
    return emptyHTML("terminal", "No output yet", "Run a prompt to see the response and generation time.");
  }
  let body = "";
  if (run.phase === "streaming") {
    body = `<div class="tape" id="pg-tape"><span class="tok" id="pg-tape-text">${esc(run.output)}</span><span class="dim" id="pg-wait" ${run.output ? "hidden" : ""}>waiting for first token… </span><span class="cursor-blink" aria-hidden="true"></span></div>
      ${renderMeta(run, true)}`;
  } else if (run.phase === "error" || run.phase === "cancelled") {
    body = `${run.phase === "error" ? errorHTML(run.error, { retry: "run-direct" }) : `<div class="callout warn">${icon("alert")}<div>Stream stopped. Any text received so far is shown below.</div></div>`}
      ${run.output ? `<div class="u-mt-3 tape"><span class="tok">${esc(run.output)}</span></div>` : ""}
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
        <div><p class="kicker">Single request</p><p class="panel-title">Prompt</p></div>
      </div>
      <form id="direct-form" class="form-grid" novalidate>
        <div class="field">
          <label for="pg-prompt">Prompt</label>
          <textarea class="textarea" id="pg-prompt" name="prompt" maxlength="100000" placeholder="Explain artificial intelligence in three plain sentences." required>${esc(f.prompt)}</textarea>
          <p class="field-error" data-error-for="prompt"></p>
        </div>
        <details ${f.systemPrompt ? "open" : ""}>
          <summary class="u-summary-toggle field-label">System instructions (optional)</summary>
          <div class="u-mt-2 field">
            <label for="pg-system" class="field-label">System prompt</label>
            <textarea class="textarea" id="pg-system" name="systemPrompt" maxlength="10000" placeholder="Answer concisely and never invent facts.">${esc(f.systemPrompt)}</textarea>
          </div>
        </details>
        <div class="composer-actions">
          <button class="btn btn-primary" type="submit" id="pg-run" ${busy() || !backendReady() ? "disabled" : ""}>${icon(state.streaming ? "activity" : "play")}<span>${state.streaming ? "Streaming…" : "Run stream"}</span></button>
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
              <input class="input" id="pg-max" type="number" form="direct-form" required name="max_tokens" min="1" max="8192" step="1" value="${esc(f.max_tokens)}" data-form="direct" />
            </div>
            <div class="field">
              <label for="pg-seed">Seed (-1 = random)</label>
              <input class="input" id="pg-seed" type="number" form="direct-form" required name="seed" min="-1" step="1" value="${esc(f.seed)}" data-form="direct" />
            </div>
          </div>
          <div class="form-row">
            <div class="field">
              <label for="pg-temp">Temperature</label>
              <input class="input" id="pg-temp" type="number" form="direct-form" required name="temperature" min="0" max="2" step="any" value="${esc(f.temperature)}" data-form="direct" />
            </div>
            <div class="field">
              <label for="pg-topp">Top-p</label>
              <input class="input" id="pg-topp" type="number" form="direct-form" required name="top_p" min="0.000001" max="1" step="any" value="${esc(f.top_p)}" data-form="direct" />
            </div>
          </div>
          <div class="form-row">
            <div class="field">
              <label for="pg-repeat">Repetition penalty</label>
              <input class="input" id="pg-repeat" type="number" form="direct-form" required name="repetition_penalty" min="0.5" max="2" step="any" value="${esc(f.repetition_penalty)}" data-form="direct" />
            </div>
            <div class="field">
              <label for="pg-stop">Stop sequences</label>
              <input class="input" id="pg-stop" type="text" form="direct-form" name="stop" placeholder="Up to 8, comma separated" value="${esc(f.stop)}" data-form="direct" />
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
  <div class="u-mt-5 panel" id="pg-output-panel">
    <div class="panel-head">
      <div><p class="kicker">Measured output</p><p class="panel-title">Response</p></div>
      ${state.run.output ? `<button class="btn btn-quiet btn-sm" type="button" data-action="copy-output">${icon("copy", "icon-sm")}<span>Copy text</span></button>` : ""}
    </div>
    <div id="pg-output" aria-live="polite">${renderDirectOutput()}</div>
  </div>`;
}

function renderMessages() {
  if (state.messagesLoading) return `<div class="skeleton-grid" aria-hidden="true"><div class="u-skeleton-46 skeleton-line"></div><div class="u-skeleton-82 skeleton-line"></div><div class="u-skeleton-64 skeleton-line"></div><div class="u-skeleton-74 skeleton-line"></div></div>`;
  if (state.messagesError) return errorHTML(state.messagesError, { retry: "reload-messages" });
  if (!state.messages.length) {
    return emptyHTML("memory", "Start the conversation", "Your messages and replies are saved in this session.", "");
  }
  return `<div class="chat" id="pg-chat" role="log" aria-label="Conversation">
    ${state.messages
      .map((m) => {
        const role = m.role || "assistant";
        const live = m.streaming ? ` id="chat-live-body"` : "";
        return `<div class="chat-msg ${esc(role)}">
          <div class="chat-role">${role === "user" ? "You" : esc(titleCase(role))}${m.tokens ? ` <span class="chat-meta">${esc(String(m.tokens))} tokens</span>` : ""}${m.optimistic ? ` <span class="chat-meta">sending…</span>` : ""}</div>
          <div class="chat-body"${live}>${esc(m.content || "")}${m.streaming ? '<span class="cursor-blink" aria-hidden="true"></span>' : ""}</div>
        </div>`;
      })
      .join("")}
  </div>`;
}

function renderContextBlock(session) {
  const preview = state.contextWindow;
  const usage = preview?.usage;
  return `<div class="panel">
    <div class="panel-head"><p class="panel-title">Context window</p></div>
    <dl class="kv">
      <dt>When full</dt><dd>${esc(titleCase(session.strategy || "Server default"))}</dd>
      <dt>Context budget</dt><dd>${esc(session.max_context_tokens ?? usage?.max_context_tokens ?? "Server default")}</dd>
      <dt>Reserved output</dt><dd>${esc(session.reserved_output_tokens ?? usage?.reserved_output_tokens ?? "Server default")}</dd>
      ${usage ? `<dt>Tokens used</dt><dd>${esc(usage.total_tokens)}${usage.estimated ? " (estimated)" : ""}</dd>
      <dt>Tokens remaining</dt><dd>${esc(usage.remaining_tokens)}</dd>` : ""}
    </dl>
    <div class="u-mt-3">
      <button class="btn btn-sm" type="button" data-action="inspect-context" ${busy() || state.contextLoading || state.messagesLoading ? "disabled" : ""}>${icon("layers", "icon-sm")}<span>${state.contextLoading ? "Building…" : "Preview context window"}</span></button>
    </div>
    ${state.contextError ? errorHTML(state.contextError, { retry: "inspect-context", compact: true }) : ""}
    ${preview ? `<pre class="u-mt-3 code-block" tabindex="0" aria-label="Model context">${esc(preview.prompt)}</pre>` : ""}
  </div>`;
}

function canSendChat() {
  return backendReady() && !busy() && !state.messagesLoading && !state.messagesError;
}

function renderChat() {
  const session = activeSession();
  const cr = state.chatRun;
  const chatNotice = cr.phase === "error"
    ? errorHTML(cr.error, { retry: canSendChat() ? "retry-chat" : "", compact: true })
    : cr.phase === "cancelled"
      ? `<div class="callout warn" role="status">${icon("alert")}<div>Stream stopped. Check the saved messages before sending again.</div></div>`
      : "";
  const doneMeta = cr.phase === "done"
    ? `<div class="tape-meta"><span>Response <strong>${esc(formatMs(cr.latency))}</strong></span>${cr.ttft === null ? "" : `<span>First token <strong>${esc(formatMs(cr.ttft))}</strong></span>`}</div>`
    : "";
  return `<div class="grid-side">
    <div class="panel stack-lg">
      <div class="panel-head">
        <p class="panel-title">${esc(session ? session.title || "Untitled session" : "New conversation")}</p>
        ${session ? `<div class="view-actions">
          <button class="btn btn-sm" type="button" data-action="reset-session" ${busy() ? "disabled" : ""}>${icon("refresh", "icon-sm")}<span>Reset</span></button>
          <button class="btn btn-sm btn-danger" type="button" data-action="delete-session" data-id="${esc(session.session_id)}" ${busy() ? "disabled" : ""}>${icon("trash", "icon-sm")}<span>Delete</span></button>
        </div>` : ""}
      </div>
      ${chatNotice}
      <div id="pg-chat-area">${state.activeSessionId ? renderMessages() : emptyHTML("memory", "What would you like to ask?", "Your first message starts a saved session. Choose New session to set instructions first.")}</div>
      ${doneMeta}
      <form id="chat-form" class="composer" novalidate>
        <div class="field">
          <label for="pg-chat-input">Message</label>
          <textarea class="textarea" id="pg-chat-input" name="content" maxlength="200000" placeholder="${state.messages.length ? "Ask a follow-up…" : "Write a message…"}" ${busy() ? "disabled" : ""}>${esc(state.chat.content)}</textarea>
          <p class="field-error" data-error-for="content"></p>
        </div>
        <div class="composer-actions">
          <button class="btn btn-primary" type="submit" ${canSendChat() ? "" : "disabled"}>${icon(state.streaming ? "activity" : "send")}<span>${state.streaming ? "Streaming…" : "Send message"}</span></button>
          ${state.streaming ? `<button class="btn btn-danger" type="button" data-action="stop-generation">${icon("stop")}<span>Stop</span></button>` : ""}
          <span class="spacer"></span>
          <span class="hint">Ctrl / ⌘ + Enter to send</span>
        </div>
      </form>
    </div>
    <div class="stack-lg">
      ${renderSessions()}
      ${session ? renderContextBlock(session) : ""}
    </div>
  </div>`;
}

function renderSessions() {
  let body = "";
  if (state.sessionsLoading) {
    body = `<div class="skeleton-grid" aria-hidden="true"><div class="u-skeleton-80 skeleton-line"></div><div class="u-skeleton-66 skeleton-line"></div><div class="u-skeleton-74 skeleton-line"></div></div>`;
  } else if (state.sessionsError) {
    body = errorHTML(state.sessionsError, { retry: "load-sessions", compact: true });
  } else if (!state.sessions.length) {
    body = `<p class="hint">Your saved sessions will appear here.</p>`;
  } else {
    body = `<div class="session-list">
      ${state.sessions
        .map((s) => `<div class="session-row">
          <button class="session-item ${s.session_id === state.activeSessionId ? "active" : ""}" type="button" data-action="select-session" data-id="${esc(s.session_id)}" aria-pressed="${s.session_id === state.activeSessionId}" ${busy() ? "disabled" : ""}>
            <span class="session-title">${esc(s.title || "Untitled session")}</span>
            <span class="session-meta"><span>${esc(formatDate(s.updated_at))}</span><span>${esc(s.message_count ?? 0)} messages</span></span>
          </button>
          <button class="icon-btn" type="button" data-action="delete-session" data-id="${esc(s.session_id)}" aria-label="Delete session ${esc(s.title || s.session_id)}" title="Delete session" ${busy() ? "disabled" : ""}>${icon("trash", "icon-sm")}</button>
        </div>`)
        .join("")}
    </div>`;
  }
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">Owner · ${esc(ctxRef.owner())}</p><p class="panel-title">Chat history</p></div>
      <button class="btn btn-sm btn-primary" type="button" data-action="new-session" ${busy() ? "disabled" : ""}>${icon("plus", "icon-sm")}<span>New session</span></button>
    </div>
    ${body}
  </div>`;
}

function render() {
  const focused = section.contains(document.activeElement) ? document.activeElement : null;
  const previousScroll = section.querySelector("#pg-chat")?.scrollTop;
  const body = state.mode === "direct" ? renderDirect() : renderChat();
  section.querySelector("#playground-root").innerHTML = `
    <div class="u-compact-panel panel">
      <div class="u-mb-0 u-align-center panel-head">
        ${renderModeSwitch()}
        <span class="badge ${backendReady() ? "badge-accent" : "badge-warn"}">${esc(loadedModel() || "No model loaded")}</span>
      </div>
    </div>
    ${renderNotices()}
    <div id="pg-mode-body">${body}</div>`;
  const chat = section.querySelector("#pg-chat");
  if (chat && previousScroll !== undefined) chat.scrollTop = previousScroll;
  if (focused?.id && !section.hidden) {
    const input = document.getElementById(focused.id);
    input?.focus({ preventScroll: true });
    if (input && focused.selectionStart != null) input.setSelectionRange(focused.selectionStart, focused.selectionEnd);
  }
}

/* ---------- data ---------- */
// Only the selected ID is persisted. Drafts stay in this tab and belong to one session.
function changeSession(id) {
  if (state.chat.content) state.drafts.set(state.activeSessionId, state.chat.content);
  else state.drafts.delete(state.activeSessionId);
  state.messagesLoading?.abort();
  state.messagesLoading = null;
  state.messagesError = null;
  state.messages = [];
  clearContext();
  state.activeSessionId = id;
  state.chat.content = state.drafts.get(id) || "";
  state.chatRun = { phase: "idle" };
  try {
    if (id) localStorage.setItem(state.scope, id);
    else localStorage.removeItem(state.scope);
  } catch {
    // Private browsing can disable storage.
  }
}

function clearContext() {
  state.contextLoading?.abort();
  state.contextLoading = null;
  state.contextError = null;
  state.contextWindow = null;
}

function rememberSession(session) {
  state.sessionsLoading?.abort();
  state.sessionsLoading = null;
  state.sessions = [session, ...state.sessions.filter((s) => s.session_id !== session.session_id)];
}

async function loadSessions() {
  state.sessionsLoading?.abort();
  const request = new AbortController();
  state.sessionsLoading = request;
  state.sessionsError = null;
  render();
  try {
    const data = await api("/api/v1/conversations/sessions", {
      query: { owner_id: ctxRef.owner(), limit: 200 }, signal: request.signal,
    });
    if (request === state.sessionsLoading) state.sessions = data.sessions;
  } catch (err) {
    if (request === state.sessionsLoading) state.sessionsError = err;
  } finally {
    if (request === state.sessionsLoading) {
      state.sessionsLoading = null;
      render();
    }
  }
}

async function loadMessages(id) {
  if (!id || id !== state.activeSessionId) return;
  state.messagesLoading?.abort();
  const request = new AbortController();
  state.messagesLoading = request;
  state.messagesError = null;
  render();
  try {
    const data = await api(`/api/v1/conversations/sessions/${encodeURIComponent(id)}/messages`, {
      query: { owner_id: ctxRef.owner(), limit: 1000 }, signal: request.signal,
    });
    if (request === state.messagesLoading) state.messages = data.messages;
  } catch (err) {
    if (request !== state.messagesLoading) return;
    if (err.status === 404) {
      const draft = state.chat.content;
      changeSession(null);
      if (draft) state.chat.content = draft;
      state.drafts.delete(id);
      state.sessions = state.sessions.filter((s) => s.session_id !== id);
      render();
      toast("This session is no longer available", { tone: "warn" });
    } else {
      state.messagesError = err;
    }
  } finally {
    if (request === state.messagesLoading) {
      state.messagesLoading = null;
      render();
      scrollChatToBottom();
    }
  }
}

function scrollChatToBottom() {
  const chat = section.querySelector("#pg-chat");
  if (chat) chat.scrollTop = chat.scrollHeight;
}

async function createSession({ title, systemInstructions, strategy, maxContext, reservedOutput }, signal) {
  const current = state;
  const session = await api("/api/v1/conversations/sessions", {
    method: "POST",
    signal,
    body: {
      owner_id: ctxRef.owner(),
      title: title || undefined,
      system_instructions: systemInstructions || undefined,
      strategy: strategy || undefined,
      max_context_tokens: optionalNumber(maxContext),
      reserved_output_tokens: optionalNumber(reservedOutput),
    },
  });
  if (current !== state || signal?.aborted) return null;
  rememberSession(session);
  if (!state.activeSessionId) state.chat.content = "";
  changeSession(session.session_id);
  return session;
}

function promptNewSession() {
  const current = state;
  openModal({
    title: "New conversation session",
    kicker: "Chat history",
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
          <input class="input" id="ns-max" type="number" min="128" max="1048576" step="1" placeholder="server default" name="max_context_tokens" />
        </div>
        <div class="field">
          <label for="ns-reserved">Reserved output tokens (optional)</label>
          <input class="input" id="ns-reserved" type="number" min="0" max="1048576" step="1" placeholder="server default" name="reserved_output_tokens" />
        </div>
      </div>
      <p class="field-hint">Sessions are isolated by owner. Changing the owner in System Settings gives you a separate history.</p>`,
    async onSubmit(fd) {
      if (current !== state || busy()) return false;
      const draft = !state.activeSessionId ? state.chat.content : "";
      state.mutating = true;
      render();
      try {
        const result = await createSession({
          title: fd.get("title").trim(),
          systemInstructions: fd.get("system_instructions").trim(),
          strategy: fd.get("strategy"),
          maxContext: fd.get("max_context_tokens"),
          reservedOutput: fd.get("reserved_output_tokens"),
        });
        if (!result) return false;
        state.chat.content = draft;
        toast("Session created", { tone: "ok", sub: result.title || "Untitled session" });
        return true;
      } finally {
        if (state === current) {
          state.mutating = false;
          render();
        }
      }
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
    form.elements.prompt.focus();
    return false;
  }
  const stop = form.elements.stop;
  stop.setCustomValidity(listFromLines(stop.value).length > 8 ? "Enter up to eight stop sequences." : "");
  return form.reportValidity();
}

async function runDirect() {
  if (busy() || !backendReady() || !validateDirect()) return;
  const f = state.form;
  const body = {
    prompt: f.prompt.trim(),
    system_prompt: f.systemPrompt.trim() || null,
    model_id: loadedModel(),
    max_tokens: Number(f.max_tokens),
    temperature: Number(f.temperature),
    top_p: Number(f.top_p),
    repetition_penalty: Number(f.repetition_penalty),
    seed: Number(f.seed),
    stop: listFromLines(f.stop),
  };
  const controller = new AbortController();
  state.abort = controller;
  const run = {
    phase: "streaming", output: "", latency: null, ttft: null, startedAt: performance.now(),
    model: body.model_id, device: ctxRef.global.runtime.device,
  };
  state.run = run;
  state.streaming = true;
  render();
  scrollToOutput();
  state.liveTimer = setInterval(liveTick, 100);
  try {
    await streamSSE("/api/v1/inference/stream", {
      body,
      signal: controller.signal,
      onGenerationId(id) {
        if (controller === state.abort) state.generationId = id;
      },
      onEvent(event, data) {
        if (controller !== state.abort || controller.signal.aborted || !data) return;
        if (data.delta) {
          if (run.ttft === null) run.ttft = performance.now() - run.startedAt;
          run.output += data.delta;
          const tapeText = section.querySelector("#pg-tape-text");
          const wait = section.querySelector("#pg-wait");
          if (wait) wait.hidden = true;
          if (tapeText) tapeText.textContent = run.output;
          scrollTape();
        }
        if (data.done) {
          run.stats = data.stats;
          run.finish = data.finish_reason;
        }
      },
    });
    run.phase = controller.signal.aborted || run.finish === "cancelled" ? "cancelled" : "done";
  } catch (err) {
    if (controller !== state.abort) return;
    if (isAbort(err) || controller.signal.aborted) {
      run.phase = "cancelled";
    } else {
      run.phase = "error";
      run.error = err;
    }
  } finally {
    if (controller === state.abort) {
      run.latency = performance.now() - run.startedAt;
      clearInterval(state.liveTimer);
      state.liveTimer = null;
      state.streaming = false;
      state.abort = null;
      state.generationId = null;
      render();
      if (!section.hidden) scrollToOutput();
      ctxRef.refreshGlobal({ quiet: true });
    }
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
  if (!state.abort || state.abort.signal.aborted) return;
  setBusy(section.querySelector('[data-action="stop-generation"]'), true, "Stopping…");
  if (state.generationId) {
    // The server may have already finished by the time the cancellation arrives.
    api(`/api/v1/inference/stream/${encodeURIComponent(state.generationId)}`, { method: "DELETE", timeout: 5000 })
      .catch((err) => {
        if (err.status !== 404) toast("Stream closed. The model may still be running.", { tone: "warn" });
      });
  }
  state.abort.abort();
}

/* ---------- chat ---------- */
async function selectSession(id) {
  if (!id || busy() || id === state.activeSessionId) return;
  changeSession(id);
  await loadMessages(id);
}

async function inspectContext() {
  if (!state.activeSessionId || busy() || state.contextLoading) return;
  const request = new AbortController();
  state.contextLoading = request;
  state.contextError = null;
  render();
  try {
    const preview = await api(`/api/v1/conversations/sessions/${encodeURIComponent(state.activeSessionId)}/context`, {
      method: "POST", signal: request.signal,
      body: { owner_id: ctxRef.owner() },
    });
    if (request === state.contextLoading) state.contextWindow = preview;
  } catch (err) {
    if (request === state.contextLoading) {
      state.contextError = err;
      state.contextWindow = null;
    }
  } finally {
    if (request === state.contextLoading) {
      state.contextLoading = null;
      render();
    }
  }
}

async function editSession(id, remove) {
  if (!id || busy()) return;
  const current = state;
  const target = state.sessions.find((s) => s.session_id === id);
  const ok = await confirmAction(remove ? {
    title: "Delete this session?",
    message: `“${target?.title || "Untitled session"}” and its saved messages will be permanently deleted for ${ctxRef.owner()}.`,
    confirmLabel: "Delete session",
  } : {
    title: "Reset this session?",
    message: "All messages will be removed. System instructions and session settings are kept.",
    confirmLabel: "Reset session",
  });
  if (!ok || state !== current || busy()) return;
  state.mutating = true;
  render();
  const path = `/api/v1/conversations/sessions/${encodeURIComponent(id)}`;
  const owner_id = ctxRef.owner();
  try {
    if (remove) {
      await api(path, { method: "DELETE", query: { owner_id } });
      if (current !== state) return;
      state.sessionsLoading?.abort();
      state.sessionsLoading = null;
      state.sessions = state.sessions.filter((s) => s.session_id !== id);
      if (id === state.activeSessionId) changeSession(null);
      state.drafts.delete(id);
    } else {
      const session = await api(`${path}/reset`, { method: "POST", body: { owner_id } });
      if (current !== state) return;
      rememberSession(session);
      changeSession(id);
    }
    toast(remove ? "Session deleted" : "Session reset", { tone: "ok" });
  } catch (err) {
    if (current === state) toast(remove ? "Could not delete session" : "Could not reset session", { tone: "error", sub: err.message });
  } finally {
    if (current === state) {
      state.mutating = false;
      render();
    }
  }
}

async function sendChat() {
  if (!canSendChat()) return;
  const draft = state.chat.content;
  const content = draft.trim();
  const form = section.querySelector("#chat-form");
  fieldError(form, "content", content ? "" : "Write a message before sending.");
  if (!content) {
    form.elements.content.focus();
    return;
  }

  const started = performance.now();
  const controller = new AbortController();
  const previous = state.messages;
  const run = { phase: "streaming", ttft: null };
  state.abort = controller;
  state.streaming = true;
  clearContext();
  let sessionId = state.activeSessionId;
  let reply;
  try {
    if (!sessionId) {
      render();
      const session = await createSession({ title: truncate(content, 60) }, controller.signal);
      if (controller.signal.aborted) throw controller.signal.reason;
      if (!session) return;
      sessionId = session.session_id;
    }
    state.chatRun = run;
    state.chat.content = "";
    const live = { role: "assistant", content: "", streaming: true };
    state.messages = [...previous, { role: "user", content, optimistic: true }, live];
    render();
    scrollChatToBottom();
    await streamSSE(`/api/v1/conversations/sessions/${encodeURIComponent(sessionId)}/stream`, {
      body: { owner_id: ctxRef.owner(), content },
      signal: controller.signal,
      onEvent(event, data) {
        if (state.abort !== controller || controller.signal.aborted) return;
        if (data?.delta) {
          if (run.ttft === null) run.ttft = performance.now() - started;
          live.content += data.delta;
          const bubble = section.querySelector("#chat-live-body");
          if (bubble) {
            const cursor = bubble.querySelector(".cursor-blink");
            bubble.textContent = live.content;
            if (cursor) bubble.appendChild(cursor);
          }
          scrollChatToBottom();
        }
        if (data?.done && data.session_id === sessionId) reply = data.reply;
      },
    });
    if (controller.signal.aborted) throw controller.signal.reason;
    if (!reply?.content) throw new Error("The stream ended before the reply was saved.");
    if (controller !== state.abort) return;
    run.phase = "done";
    run.latency = performance.now() - started;
    state.messages = [...previous, { role: "user", content }, reply];
    const session = activeSession();
    rememberSession({ ...session, session_id: sessionId, updated_at: reply.created_at, message_count: (session?.message_count ?? previous.length) + 2 });
  } catch (err) {
    if (controller !== state.abort) return;
    state.messages = previous;
    state.chat.content = draft;
    state.chatRun = { phase: isAbort(err) || controller.signal.aborted ? "cancelled" : "error", error: err };
  } finally {
    if (controller === state.abort) {
      state.streaming = false;
      state.abort = null;
      if (run.phase !== "done") {
        // A lost connection can hide the final event after both turns were saved.
        const failedRun = state.chatRun;
        await Promise.all([loadSessions(), loadMessages(sessionId)]);
        if (failedRun === state.chatRun && sessionId && !state.messagesError) {
          const [sent, saved] = state.messages.slice(-2);
          if (sent?.role === "user" && sent.content === content && saved?.role === "assistant" &&
              saved.id > (previous.at(-1)?.id ?? 0) && state.chat.content === draft) {
            state.chat.content = "";
            state.chatRun = { phase: "idle" };
          }
        }
        ctxRef.refreshGlobal({ quiet: true });
      }
      render();
      if (state.activeSessionId === sessionId && !section.hidden && state.mode === "chat") {
        scrollChatToBottom();
        section.querySelector("#pg-chat-input")?.focus({ preventScroll: true });
      }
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
    if (!event.repeat && !event.isComposing && event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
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
    if (action === "stop-generation") {
      stopGeneration();
      return;
    }
    if (busy()) return;
    if (action === "refresh-playground") {
      setBusy(btn, true, "Refreshing…");
      try {
        await Promise.all([ctxRef.refreshGlobal(), refresh(section, ctxRef)]);
      } finally {
        setBusy(btn, false);
      }
    } else if (action === "set-mode") {
      state.mode = btn.dataset.mode;
      render();
      if (state.mode === "chat") scrollChatToBottom();
    } else if (action === "run-direct") {
      await runDirect();
    } else if (action === "retry-chat") {
      await sendChat();
    } else if (action === "copy-output") {
      await copyText(state.run.output, "Generated text copied");
    } else if (action === "new-session") {
      promptNewSession();
    } else if (action === "select-session") {
      await selectSession(btn.dataset.id);
    } else if (action === "delete-session") {
      event.stopPropagation();
      await editSession(btn.dataset.id, true);
    } else if (action === "reset-session") {
      await editSession(state.activeSessionId, false);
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
function resetPlayground() {
  if (state) {
    state.abort?.abort();
    state.messagesLoading?.abort();
    state.sessionsLoading?.abort();
    state.contextLoading?.abort();
    clearInterval(state.liveTimer);
  }
  state = initialState();
  try {
    state.activeSessionId = localStorage.getItem(state.scope);
  } catch {
    // History is still available when storage is blocked.
  }
}

export async function init(root, ctx) {
  const firstInit = !section;
  const newRoot = section !== root;
  section = root;
  ctxRef = ctx;
  if (newRoot) bindEvents();
  if (firstInit) {
    resetPlayground();
    window.addEventListener("mie:config", resetPlayground);
    window.addEventListener("mie:global", () => {
      if (!section.hidden && !busy()) render();
    });
  }
  await refresh(root, ctx);
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  if (busy()) return;
  clearContext();
  await Promise.all([loadSessions(), loadMessages(state.activeSessionId)]);
}
