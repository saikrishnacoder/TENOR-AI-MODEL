import { api } from "../api.js";
import {
  esc, icon, errorHTML, emptyHTML, skeletonCards, skeletonPanel, formatNumber, formatDate, titleCase,
  toast, confirmAction, openModal, fieldError, optionalNumber, listFromLines,
} from "../ui.js";

const CATEGORIES = ["short_term", "long_term", "preference", "project", "knowledge", "summary"];

const state = {
  tab: "memories",
  loading: true,
  error: null,
  stats: null,
  memories: [],
  memoriesError: null,
  filterCategory: "",
  settings: null,
  settingsError: null,
  sessions: [],
  sessionsError: null,
  activeSessionId: null,
  messages: [],
  messagesLoading: false,
  messagesError: null,
  summary: null,
  summaryError: null,
  summaryLoading: false,
  recall: { query: "", categories: [], limit: 10, min_score: 0.01, loading: false, result: null, error: null },
};

let section;
let ctxRef;

function rememberCategoryOptions(selected = "") {
  return CATEGORIES.map((c) => `<option value="${c}" ${selected === c ? "selected" : ""}>${esc(titleCase(c))}</option>`).join("");
}

/* ---------- render ---------- */
function renderStats() {
  if (!state.stats) return skeletonCards(4);
  const s = state.stats;
  return `<div class="grid-4">
    <div class="stat accent"><p class="stat-label">Stored memories</p><p class="stat-value">${esc(String(s.total))}</p><p class="stat-sub">owner ${esc(s.owner_id)}</p></div>
    <div class="stat"><p class="stat-label">Active</p><p class="stat-value">${esc(String(s.active))}</p><p class="stat-sub">not expired</p></div>
    <div class="stat"><p class="stat-label">Pinned</p><p class="stat-value">${esc(String(s.pinned))}</p><p class="stat-sub">protected from pruning</p></div>
    <div class="stat ${s.enabled ? "" : "warn"}"><p class="stat-label">Memory engine</p><p class="stat-value" style="font-size:var(--fs-lg)">${s.enabled ? "Enabled" : "Disabled"}</p><p class="stat-sub">${esc(String(s.expired))} expired</p></div>
  </div>
  ${Object.keys(s.by_category || {}).length ? `<div class="chips" style="margin-top:var(--s3)">${Object.entries(s.by_category).map(([c, n]) => `<span class="chip">${esc(titleCase(c))}: ${esc(String(n))}</span>`).join("")}</div>` : ""}`;
}

function memoryBadges(m) {
  return `<span class="badge badge-info">${esc(titleCase(m.category))}</span>
    ${m.pinned ? `<span class="badge badge-accent">pinned</span>` : ""}
    <span class="badge">importance ${esc(formatNumber(m.importance, 2))}</span>
    <span class="badge">${esc(m.source)}</span>
    ${m.session_id ? `<span class="chip">session ${esc(m.session_id.slice(0, 12))}…</span>` : ""}
    ${m.expires_at ? `<span class="chip">expires ${esc(formatDate(m.expires_at))}</span>` : ""}
    ${m.tags && m.tags.length ? m.tags.map((t) => `<span class="chip chip-accent">#${esc(t)}</span>`).join("") : ""}`;
}

function renderMemoryCard(m, { showActions = true } = {}) {
  return `<article class="memory-card ${m.pinned ? "pinned" : ""}">
    <p class="memory-content">${esc(m.content)}</p>
    <div class="memory-meta">${memoryBadges(m)}</div>
    <div class="memory-meta"><span>id ${esc(m.id)}</span><span>updated ${esc(formatDate(m.updated_at))}</span><span>accessed ${esc(String(m.access_count ?? 0))}×</span>${m.last_accessed_at ? `<span>last ${esc(formatDate(m.last_accessed_at))}</span>` : ""}</div>
    ${showActions ? `<div class="memory-actions">
      <button class="btn btn-sm" type="button" data-action="edit-memory" data-id="${esc(m.id)}">${icon("edit", "icon-sm")}<span>Edit</span></button>
      <button class="btn btn-sm btn-danger" type="button" data-action="delete-memory" data-id="${esc(m.id)}">${icon("trash", "icon-sm")}<span>Forget</span></button>
    </div>` : ""}
  </article>`;
}

function renderMemoriesTab() {
  let body = "";
  if (state.memoriesError) body = errorHTML(state.memoriesError, { retry: "load-memory" });
  else if (state.loading) body = skeletonPanel(5);
  else if (!state.memories.length) {
    body = emptyHTML("memory", state.filterCategory ? `No ${titleCase(state.filterCategory)} memories` : "No memories stored yet", "Create one explicitly with “Add memory”. Memory retrieval never invents records that are not stored here.", `<button class="btn btn-primary btn-sm" type="button" data-action="add-memory">${icon("plus", "icon-sm")}<span>Add memory</span></button>`);
  } else {
    body = `<div class="stack-lg">${state.memories.map((m) => renderMemoryCard(m)).join("")}</div>`;
  }
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">GET /api/v1/memory/memories</p><p class="panel-title">Long-term memory records</p></div>
      <div class="view-actions">
        <select class="select" id="mem-filter" aria-label="Filter memories by category" style="min-height:36px;width:auto">
          <option value="">All categories</option>
          ${rememberCategoryOptions(state.filterCategory)}
        </select>
        <button class="btn btn-sm" type="button" data-action="expire-memories">Expire now</button>
        <button class="btn btn-sm btn-primary" type="button" data-action="add-memory">${icon("plus", "icon-sm")}<span>Add memory</span></button>
      </div>
    </div>
    ${body}
  </div>`;
}

function renderRecallTab() {
  const r = state.recall;
  let resultHtml = "";
  if (r.error) resultHtml = errorHTML(r.error, { retry: "run-recall", retryLabel: "Retry recall" });
  else if (r.loading) resultHtml = skeletonPanel(4);
  else if (r.result) {
    const hits = Array.isArray(r.result.hits) ? r.result.hits : [];
    if (!r.result.found || !hits.length) {
      resultHtml = emptyHTML("search", "No stored memory matched", `Retrieval ran for “${r.result.query || r.query}” and found nothing above the score threshold. Try fewer words or a lower minimum score.`);
    } else {
      resultHtml = `<div class="panel-head"><div><p class="kicker">${esc(String(hits.length))} hit(s) above threshold</p><p class="panel-title">Ranked recall</p></div></div>
        <div class="stack-lg">${hits
          .map((h) => `<article class="memory-card">
            <div class="memory-meta"><span class="badge badge-accent">score ${esc(formatNumber(h.score, 3))}</span>${h.matched_terms && h.matched_terms.length ? h.matched_terms.map((t) => `<span class="chip">${esc(t)}</span>`).join("") : ""}</div>
            <p class="memory-content">${esc(h.memory.content)}</p>
            ${h.explanation ? `<p class="hint">${esc(h.explanation)}</p>` : ""}
            <div class="memory-meta">${memoryBadges(h.memory)}</div>
          </article>`)
          .join("")}</div>`;
    }
  } else {
    resultHtml = emptyHTML("search", "Test what MIE can recall", "Recall is scored only against memories stored for this owner. Results show the score, matched terms and the server's explanation.");
  }
  return `<div class="grid-side">
    <div class="panel">
      <div class="panel-head"><div><p class="kicker">POST /api/v1/memory/memories/retrieve</p><p class="panel-title">Recall test</p></div></div>
      <form id="recall-form" class="form-grid" novalidate>
        <div class="field">
          <label for="recall-query">Query</label>
          <textarea class="textarea" id="recall-query" name="query" placeholder="e.g. preferred report format" required>${esc(r.query)}</textarea>
          <p class="field-error" data-error-for="query"></p>
        </div>
        <fieldset class="field" style="border:0;padding:0;margin:0">
          <legend class="field-label" style="margin-bottom:6px">Categories (all when none ticked)</legend>
          <div class="chips">${CATEGORIES.map((c) => `<label class="checkbox-row"><input type="checkbox" name="categories" value="${c}" ${r.categories.includes(c) ? "checked" : ""} />${esc(titleCase(c))}</label>`).join("")}</div>
        </fieldset>
        <div class="form-row">
          <div class="field"><label for="recall-limit">Limit</label><input class="input" id="recall-limit" name="limit" type="number" min="1" max="100" value="${esc(String(r.limit))}" /></div>
          <div class="field"><label for="recall-score">Min score</label><input class="input" id="recall-score" name="min_score" type="number" min="0" max="1" step="0.01" value="${esc(String(r.min_score))}" /></div>
        </div>
        <div class="composer-actions">
          <button class="btn btn-primary" type="submit">${icon("search")}<span>Retrieve memories</span></button>
        </div>
      </form>
    </div>
    <div>${resultHtml}</div>
  </div>`;
}

function renderMessages() {
  if (!state.activeSessionId) return `<p class="hint">Select a session above to inspect its stored turns.</p>`;
  if (state.messagesLoading) return skeletonPanel(4);
  if (state.messagesError) return errorHTML(state.messagesError, { retry: "load-messages", compact: true });
  if (!state.messages.length) return emptyHTML("memory", "No turns stored", "This session has no messages yet. Chat in AI Playground to add turns, then summarise them here.");
  return `<div class="chat">${state.messages.map((m) => `<div class="chat-msg ${esc(m.role || "assistant")}"><div class="chat-role">${esc(m.role || "assistant")}${m.tokens ? ` <span class="chat-meta">${esc(String(m.tokens))} tokens</span>` : ""}</div><div class="chat-body">${esc(m.content)}</div></div>`).join("")}</div>`;
}

function renderSessionsTab() {
  const list = state.sessionsError
    ? errorHTML(state.sessionsError, { retry: "load-memory", compact: true })
    : !state.sessions.length
      ? emptyHTML("memory", "No conversation sessions", "Sessions created in AI Playground appear here for inspection and summarisation.")
      : `<div class="session-list">${state.sessions
          .map((s) => `<button class="session-item ${s.session_id === state.activeSessionId ? "active" : ""}" type="button" data-action="pick-session" data-id="${esc(s.session_id)}" aria-pressed="${s.session_id === state.activeSessionId}">
            <span class="session-title">${esc(s.title || "Untitled session")}</span>
            <span class="session-meta"><span>${esc(formatDate(s.updated_at))}</span><span>${esc(s.strategy || "default")}</span></span>
          </button>`)
          .join("")}</div>`;
  const active = state.sessions.find((s) => s.session_id === state.activeSessionId);
  return `<div class="grid-side">
    <div class="panel">
      <div class="panel-head"><div><p class="kicker">GET /api/v1/conversations/sessions</p><p class="panel-title">Session history</p></div></div>
      ${list}
    </div>
    <div class="panel stack-lg">
      <div class="panel-head" style="margin-bottom:0">
        <div><p class="kicker">${active ? esc(active.session_id) : "No session selected"}</p><p class="panel-title">${esc(active ? active.title || "Untitled session" : "Turns & summary")}</p></div>
        <button class="btn btn-sm" type="button" data-action="summarise-session" ${!active || state.summaryLoading ? "disabled" : ""}>${icon("file", "icon-sm")}<span>${state.summaryLoading ? "Summarising…" : "Summarise"}</span></button>
      </div>
      ${state.summaryError ? errorHTML(state.summaryError, { retry: "summarise-session", compact: true }) : ""}
      ${state.summary ? `<div class="answer-model">
        <div class="answer-heading">${icon("file", "icon-sm")} ${state.summary.persisted ? "Stored summary memory" : "Preview only (not stored)"}</div>
        <p style="white-space:pre-wrap;overflow-wrap:anywhere">${esc(state.summary.summary_text || "No summary text returned.")}</p>
        <div class="tape-meta"><span>sources <strong>${esc(String(state.summary.source_count ?? state.summary.sources_forgotten ?? "—"))}</strong></span><span>persisted <strong>${state.summary.persisted ? "yes" : "no"}</strong></span></div>
      </div>` : ""}
      ${renderMessages()}
    </div>
  </div>`;
}

function renderPolicyTab() {
  if (state.settingsError) return errorHTML(state.settingsError, { retry: "load-memory" });
  if (!state.settings) return skeletonPanel(6);
  const s = state.settings;
  const ttlFields = ["short_term", "long_term", "preference", "project", "knowledge", "summary"];
  const disabled = Array.isArray(s.disabled_categories) ? s.disabled_categories : [];
  return `<div class="panel">
    <div class="panel-head"><div><p class="kicker">GET / PUT /api/v1/memory/settings</p><p class="panel-title">Memory policy for owner ${esc(s.owner_id)}</p></div></div>
    <form id="policy-form" class="form-grid" novalidate>
      <div class="grid-2">
        <label class="switch"><input type="checkbox" name="enabled" ${s.enabled ? "checked" : ""} /><span class="switch-track" aria-hidden="true"></span><span>Memory engine enabled</span></label>
        <label class="switch"><input type="checkbox" name="summarise_sessions" ${s.summarise_sessions ? "checked" : ""} /><span class="switch-track" aria-hidden="true"></span><span>Allow session summarisation</span></label>
      </div>
      <fieldset class="field" style="border:0;padding:0;margin:0">
        <legend class="field-label" style="margin-bottom:6px">Disabled categories (refused on create and hidden from recall)</legend>
        <div class="chips">${CATEGORIES.map((c) => `<label class="checkbox-row"><input type="checkbox" name="disabled" value="${c}" ${disabled.includes(c) ? "checked" : ""} />${esc(titleCase(c))}</label>`).join("")}</div>
      </fieldset>
      <div class="field" style="max-width:260px">
        <label for="policy-max">Maximum stored memories</label>
        <input class="input" id="policy-max" name="max_memories" type="number" min="1" max="1000000" value="${esc(String(s.max_memories ?? 10000))}" />
      </div>
      <fieldset class="field" style="border:0;padding:0;margin:0">
        <legend class="field-label" style="margin-bottom:6px">TTL in hours (blank = never expires)</legend>
        <div class="form-row">
          ${ttlFields
            .map((f) => `<div class="field"><label for="ttl-${f}">${esc(titleCase(f))}</label><input class="input" id="ttl-${f}" name="ttl_${f}" type="number" min="0.01" step="0.5" placeholder="no expiry" value="${esc(s[`${f}_ttl_hours`] ?? "")}" /></div>`)
            .join("")}
        </div>
      </fieldset>
      <div class="composer-actions">
        <button class="btn btn-primary" type="submit">${icon("check")}<span>Save policy</span></button>
        <span class="hint">Changing policy never deletes existing memories; it changes what is accepted, retrieved and expired.</span>
      </div>
    </form>
  </div>`;
}

function render() {
  const root = section.querySelector("#memory-root");
  if (state.error) {
    root.innerHTML = errorHTML(state.error, { retry: "load-memory" });
    return;
  }
  const tabs = [
    ["memories", "Memories"],
    ["recall", "Recall test"],
    ["sessions", "Sessions & summaries"],
    ["policy", "Policy"],
  ];
  const body =
    state.tab === "memories" ? renderMemoriesTab() :
    state.tab === "recall" ? renderRecallTab() :
    state.tab === "sessions" ? renderSessionsTab() : renderPolicyTab();
  root.innerHTML = `
    ${renderStats()}
    <div class="panel" style="padding:var(--s3) var(--s4)">
      <div class="panel-head" style="margin-bottom:0;align-items:center">
        <div><p class="kicker" style="margin:0">Memory workspace</p></div>
        <div class="segmented" role="group" aria-label="Memory sections">
          ${tabs.map(([key, label]) => `<button type="button" data-action="set-tab" data-tab="${key}" aria-pressed="${state.tab === key}">${esc(label)}</button>`).join("")}
        </div>
      </div>
    </div>
    ${body}`;
}

/* ---------- data ---------- */
async function loadMemories() {
  try {
    const data = await api("/api/v1/memory/memories", { query: { owner_id: ctxRef.owner(), category: state.filterCategory || undefined, limit: 200 } });
    state.memories = Array.isArray(data.memories) ? data.memories : [];
    state.memoriesError = null;
  } catch (err) {
    state.memoriesError = err;
  }
}

async function load() {
  if (!state.stats) render();
  const [statsRes, memoriesRes, settingsRes, sessionsRes] = await Promise.allSettled([
    api("/api/v1/memory/stats", { query: { owner_id: ctxRef.owner() } }),
    api("/api/v1/memory/memories", { query: { owner_id: ctxRef.owner(), category: state.filterCategory || undefined, limit: 200 } }),
    api("/api/v1/memory/settings", { query: { owner_id: ctxRef.owner() } }),
    api("/api/v1/conversations/sessions", { query: { owner_id: ctxRef.owner(), limit: 100 } }),
  ]);
  if (statsRes.status === "fulfilled") {
    state.stats = statsRes.value;
    state.error = null;
  } else {
    state.error = statsRes.reason;
  }
  if (memoriesRes.status === "fulfilled") {
    state.memories = memoriesRes.value.memories || [];
    state.memoriesError = null;
  } else state.memoriesError = memoriesRes.reason;
  if (settingsRes.status === "fulfilled") {
    state.settings = settingsRes.value;
    state.settingsError = null;
  } else state.settingsError = settingsRes.reason;
  if (sessionsRes.status === "fulfilled") {
    state.sessions = sessionsRes.value.sessions || [];
    state.sessionsError = null;
  } else state.sessionsError = sessionsRes.reason;
  if (state.activeSessionId && !state.sessions.some((s) => s.session_id === state.activeSessionId)) {
    state.activeSessionId = null;
    state.messages = [];
  }
  state.loading = false;
  render();
  if (state.tab === "sessions" && state.activeSessionId) await loadMessages(state.activeSessionId);
}

async function loadMessages(id) {
  state.messagesLoading = true;
  state.messagesError = null;
  render();
  try {
    const data = await api(`/api/v1/conversations/sessions/${encodeURIComponent(id)}/messages`, { query: { owner_id: ctxRef.owner(), limit: 500 } });
    state.messages = data.messages || [];
  } catch (err) {
    state.messagesError = err;
  } finally {
    state.messagesLoading = false;
    render();
  }
}

/* ---------- actions ---------- */
function memoryFormHTML(m = {}) {
  return `<div class="field">
      <label for="mm-content">Memory content</label>
      <textarea class="textarea" id="mm-content" name="content" maxlength="8000" required placeholder="Write one concrete fact, preference or project note.">${esc(m.content || "")}</textarea>
    </div>
    <div class="form-row">
      <div class="field"><label for="mm-category">Category</label><select class="select" id="mm-category" name="category">${rememberCategoryOptions(m.category || "long_term")}</select></div>
      <div class="field"><label for="mm-importance">Importance (0–1)</label><input class="input" id="mm-importance" name="importance" type="number" min="0" max="1" step="0.05" value="${esc(String(m.importance ?? 0.5))}" /></div>
    </div>
    <div class="form-row">
      <div class="field"><label for="mm-tags">Tags (comma separated)</label><input class="input" id="mm-tags" name="tags" value="${esc((m.tags || []).join(", "))}" placeholder="reporting, preferences" /></div>
      <div class="field"><label for="mm-session">Session ID (optional)</label><input class="input mono" id="mm-session" name="session_id" value="${esc(m.session_id || "")}" placeholder="leave blank for owner-wide memory" /></div>
    </div>
    <div class="form-row">
      <div class="field"><label for="mm-expires">Expires at (optional)</label><input class="input" id="mm-expires" name="expires_at" type="datetime-local" /></div>
      <label class="checkbox-row" style="align-self:end"><input type="checkbox" name="pinned" ${m.pinned ? "checked" : ""} /> Pinned</label>
    </div>`;
}

function parseMemoryForm(fd) {
  const content = String(fd.get("content") || "").trim();
  if (!content) return { error: "Memory content is required." };
  const importance = Number(fd.get("importance"));
  if (!Number.isFinite(importance) || importance < 0 || importance > 1) return { error: "Importance must be between 0 and 1." };
  const expiresRaw = String(fd.get("expires_at") || "");
  let expires_at = null;
  if (expiresRaw) {
    const d = new Date(expiresRaw);
    if (Number.isNaN(d.getTime())) return { error: "Expiry date is not valid." };
    expires_at = d.toISOString();
  }
  return {
    payload: {
      content,
      category: fd.get("category"),
      importance,
      tags: listFromLines(fd.get("tags")),
      session_id: String(fd.get("session_id") || "").trim() || null,
      pinned: fd.get("pinned") === "on",
      expires_at,
    },
  };
}

function openCreateMemory() {
  openModal({
    title: "Add a memory",
    kicker: "POST /api/v1/memory/memories",
    submitLabel: "Store memory",
    bodyHTML: memoryFormHTML(),
    async onSubmit(fd) {
      const parsed = parseMemoryForm(fd);
      if (parsed.error) return parsed.error;
      await api("/api/v1/memory/memories", { method: "POST", body: { owner_id: ctxRef.owner(), ...parsed.payload } });
      toast("Memory stored", { tone: "ok", sub: `owner ${ctxRef.owner()}` });
      await load();
      return true;
    },
  });
}

function openEditMemory(id) {
  const m = state.memories.find((x) => x.id === id);
  if (!m) return;
  openModal({
    title: "Edit memory",
    kicker: "PATCH /api/v1/memory/memories/{id}",
    submitLabel: "Save changes",
    bodyHTML: memoryFormHTML(m),
    onOpen(form) {
      if (m.expires_at) {
        const d = new Date(m.expires_at);
        if (!Number.isNaN(d.getTime())) {
          const local = new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
          const input = form.querySelector("#mm-expires");
          if (input) input.value = local;
        }
      }
    },
    async onSubmit(fd) {
      const parsed = parseMemoryForm(fd);
      if (parsed.error) return parsed.error;
      await api(`/api/v1/memory/memories/${encodeURIComponent(id)}`, { method: "PATCH", query: { owner_id: ctxRef.owner() }, body: parsed.payload });
      toast("Memory updated", { tone: "ok", sub: id });
      await load();
      return true;
    },
  });
}

async function deleteMemory(id) {
  const m = state.memories.find((x) => x.id === id);
  const ok = await confirmAction({
    title: "Forget this memory?",
    message: `“${m ? m.content.slice(0, 140) : id}” will be permanently deleted for owner ${ctxRef.owner()}.`,
    confirmLabel: "Forget memory",
  });
  if (!ok) return;
  try {
    await api(`/api/v1/memory/memories/${encodeURIComponent(id)}`, { method: "DELETE", query: { owner_id: ctxRef.owner() } });
    toast("Memory forgotten", { tone: "ok" });
    await load();
  } catch (err) {
    toast("Could not delete memory", { tone: "error", sub: err.message });
  }
}

async function runRecall() {
  const form = section.querySelector("#recall-form");
  if (!form) return;
  const query = state.recall.query.trim();
  fieldError(form, "query", query ? "" : "Enter a query to test recall.");
  if (!query) {
    form.elements.query.focus();
    return;
  }
  const limit = Math.max(1, Math.min(100, Math.round(Number(state.recall.limit) || 10)));
  const minScore = Math.max(0, Math.min(1, Number(state.recall.min_score) || 0));
  const body = { owner_id: ctxRef.owner(), query, limit, min_score: minScore };
  if (state.recall.categories.length) body.categories = state.recall.categories;
  state.recall.loading = true;
  state.recall.error = null;
  render();
  try {
    state.recall.result = await api("/api/v1/memory/memories/retrieve", { method: "POST", body });
  } catch (err) {
    state.recall.error = err;
    state.recall.result = null;
  } finally {
    state.recall.loading = false;
    render();
  }
}

async function savePolicy() {
  const form = section.querySelector("#policy-form");
  if (!form) return;
  const fd = new FormData(form);
  const payload = {
    owner_id: ctxRef.owner(),
    enabled: fd.get("enabled") === "on",
    summarise_sessions: fd.get("summarise_sessions") === "on",
    disabled_categories: fd.getAll("disabled"),
    max_memories: Math.max(1, Math.round(Number(fd.get("max_memories")) || 10000)),
  };
  for (const f of CATEGORIES) {
    const raw = fd.get(`ttl_${f}`);
    payload[`${f}_ttl_hours`] = raw === "" ? null : Number(raw);
    if (raw !== "" && (!Number.isFinite(Number(raw)) || Number(raw) <= 0)) {
      toast("TTL values must be positive numbers or blank", { tone: "error" });
      return;
    }
  }
  const btn = form.querySelector('button[type="submit"]');
  if (btn) btn.disabled = true;
  try {
    state.settings = await api("/api/v1/memory/settings", { method: "PUT", body: payload });
    toast("Memory policy saved", { tone: "ok" });
    await load();
  } catch (err) {
    toast("Could not save policy", { tone: "error", sub: err.message });
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function summariseSession() {
  if (!state.activeSessionId) return;
  state.summaryLoading = true;
  state.summaryError = null;
  state.summary = null;
  render();
  try {
    state.summary = await api(`/api/v1/memory/sessions/${encodeURIComponent(state.activeSessionId)}/summary`, {
      method: "POST",
      body: { owner_id: ctxRef.owner(), max_chars: 1000, persist: true, forget_sources: false },
    });
    toast("Session summarised", { tone: "ok", sub: state.summary.persisted ? "Stored as a summary memory" : "Preview only" });
    await load();
  } catch (err) {
    state.summaryError = err;
    toast("Summarisation failed", { tone: "error", sub: err.message });
  } finally {
    state.summaryLoading = false;
    render();
  }
}

async function expireNow() {
  try {
    const result = await api("/api/v1/memory/memories/expire", { method: "POST", body: { owner_id: ctxRef.owner() } });
    toast("Expired memories purged", { tone: "ok", sub: `${result.purged} removed` });
    await load();
  } catch (err) {
    toast("Expire failed", { tone: "error", sub: err.message });
  }
}

/* ---------- events ---------- */
function bind() {
  section.addEventListener("input", (event) => {
    const el = event.target;
    if (el.id === "recall-query") state.recall.query = el.value;
    else if (el.id === "recall-limit") state.recall.limit = Number(el.value);
    else if (el.id === "recall-score") state.recall.min_score = Number(el.value);
  });
  section.addEventListener("change", async (event) => {
    const el = event.target;
    if (el.id === "mem-filter") {
      state.filterCategory = el.value;
      await loadMemories();
      render();
    } else if (el.name === "categories" && el.closest("#recall-form")) {
      state.recall.categories = Array.from(section.querySelectorAll('#recall-form input[name="categories"]:checked')).map((x) => x.value);
    }
  });
  section.addEventListener("submit", async (event) => {
    if (event.target.id === "recall-form") {
      event.preventDefault();
      await runRecall();
    } else if (event.target.id === "policy-form") {
      event.preventDefault();
      await savePolicy();
    }
  });
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "set-tab") {
      state.tab = btn.dataset.tab;
      render();
      if (state.tab === "sessions" && state.activeSessionId) await loadMessages(state.activeSessionId);
    } else if (action === "load-memory") {
      state.error = null;
      state.memoriesError = null;
      state.settingsError = null;
      await load();
    } else if (action === "add-memory") openCreateMemory();
    else if (action === "edit-memory") openEditMemory(btn.dataset.id);
    else if (action === "delete-memory") await deleteMemory(btn.dataset.id);
    else if (action === "expire-memories") await expireNow();
    else if (action === "run-recall") await runRecall();
    else if (action === "pick-session") {
      state.activeSessionId = btn.dataset.id;
      state.summary = null;
      state.summaryError = null;
      render();
      await loadMessages(state.activeSessionId);
    } else if (action === "load-messages") await loadMessages(state.activeSessionId);
    else if (action === "summarise-session") await summariseSession();
  });
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  bind();
  state.loading = true;
  render();
  await load();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  await load();
}
