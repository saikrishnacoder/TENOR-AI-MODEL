import { api } from "../api.js";
import {
  esc, icon, errorHTML, emptyHTML, pill, skeletonPanel, formatDate, formatNumber, titleCase,
  toast, fieldError, optionalNumber, copyText, truncate,
} from "../ui.js";

function recentKey() {
  const base = ctxRef.config().apiBase || window.location.origin;
  return "mie.studio.tasks.v2:" + JSON.stringify([base, ctxRef.owner()]);
}

const state = {
  form: { goal: "", context: "", max_steps: 5, max_tokens: 512, temperature: 0, seed: 42 },
  submitting: false,
  submitError: null,
  fieldErrors: {},
  current: null,
  currentLoading: false,
  currentError: null,
  polling: false,
  pollTimer: null,
  recent: [],
};

let section;
let ctxRef;

function loadRecent() {
  try {
    const raw = localStorage.getItem(recentKey());
    const parsed = raw ? JSON.parse(raw) : [];
    state.recent = Array.isArray(parsed) ? parsed : [];
  } catch {
    state.recent = [];
  }
}

function saveRecent() {
  try {
    localStorage.setItem(recentKey(), JSON.stringify(state.recent.slice(0, 12)));
  } catch {
    /* ignore */
  }
}

function remember(task) {
  state.recent = [
    { task_id: task.task_id, goal: task.goal, status: task.status, created_at: task.created_at },
    ...state.recent.filter((t) => t.task_id !== task.task_id),
  ].slice(0, 12);
  saveRecent();
}

function loadedModel() {
  const { runtime, inference } = ctxRef.global;
  return runtime?.inference_ready && inference?.backend_available !== false ? runtime.loaded_model : null;
}

function isActive(task) {
  return Boolean(task && ["queued", "running"].includes(task.status));
}

/* ---------- render ---------- */
function renderForm() {
  const f = state.form;
  const backendDown = ctxRef.global.inference && ctxRef.global.inference.backend_available === false;
  const noModel = !loadedModel();
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="panel-title">New planning task</p></div>
      <span class="badge ${loadedModel() ? "badge-accent" : "badge-warn"}">${esc(loadedModel() || "no model loaded")}</span>
    </div>
    ${noModel ? `<div class="u-mb-4 callout warn">${icon("alert")}<div><strong>A ready model is required.</strong> Load a model to generate plan steps. <a href="#/models">Open Model Manager →</a></div></div>` : ""}
    ${backendDown ? `<div class="u-mb-4 callout danger">${icon("alert")}<div><strong>Inference backend unavailable.</strong> ${esc(ctxRef.global.inference.backend_reason || "Planning cannot run until the backend is ready.")}</div></div>` : ""}
    <form id="task-form" class="form-grid" novalidate>
      <div class="field">
        <label for="task-goal">Goal</label>
        <textarea class="textarea" id="task-goal" name="goal" maxlength="4000" placeholder="e.g. Prepare a weekly project status report for a two-person engineering team." required>${esc(f.goal)}</textarea>
        <p class="field-hint">${esc(String(f.goal.length))} / 4000 characters · minimum 3 characters</p>
        <p class="field-error" data-error-for="goal">${esc(state.fieldErrors.goal || "")}</p>
      </div>
      <div class="field">
        <label for="task-context">Context (optional)</label>
        <textarea class="textarea" id="task-context" name="context" maxlength="8000" placeholder="Constraints, audience, tools available, deadline. Passed to the model with the goal.">${esc(f.context)}</textarea>
      </div>
      <div class="form-row">
        <div class="field"><label for="task-steps">Max steps (1–20)</label><input class="input" id="task-steps" name="max_steps" type="number" min="1" max="20" value="${esc(String(f.max_steps))}" /></div>
        <div class="field"><label for="task-tokens">Max tokens (64–4096)</label><input class="input" id="task-tokens" name="max_tokens" type="number" min="64" max="4096" value="${esc(String(f.max_tokens))}" /></div>
        <div class="field"><label for="task-temp">Temperature</label><input class="input" id="task-temp" name="temperature" type="number" min="0" max="2" step="0.05" value="${esc(String(f.temperature))}" /></div>
        <div class="field"><label for="task-seed">Seed</label><input class="input" id="task-seed" name="seed" type="number" min="-1" step="1" value="${esc(String(f.seed))}" /></div>
      </div>
      ${state.submitError ? `<div class="error-state" role="alert"><div class="error-state-title">${icon("alert")}<span>Task was not queued — ${esc(titleCase(state.submitError.code || "error"))}</span></div><p>${esc(state.submitError.message)}</p></div>` : ""}
      <div class="composer-actions">
        <button class="btn btn-primary" type="submit" ${state.submitting || noModel ? "disabled" : ""}>${icon(state.submitting ? "activity" : "list")}<span>${state.submitting ? "Queueing…" : "Queue planning task"}</span></button>
        <span class="hint">The model's plan is validated before it is stored. Invalid model output fails the task instead of inventing steps.</span>
      </div>
    </form>
  </div>`;
}

function renderTaskDetail() {
  if (state.currentLoading) return `<div class="panel">${skeletonPanel(6)}</div>`;
  if (state.currentError) return `<div class="panel">${errorHTML(state.currentError, { retry: "poll-current", retryLabel: "Retry task fetch" })}</div>`;
  const t = state.current;
  if (!t) {
    return `<div class="panel">${emptyHTML("list", "No task selected", "Queue a goal on the left, or pick a recent task from this browser. Each task is stored server-side and readable only by its owner.", `<button class="btn btn-sm" type="button" data-action="focus-goal">Write a goal</button>`)}</div>`;
  }
  const steps = Array.isArray(t.plan) ? t.plan : [];
  let planBody = "";
  if (isActive(t)) {
    planBody = `<div class="callout">${icon("activity")}<div><strong>${t.status === "queued" ? "Queued." : "Planning."}</strong> The background worker is asking <code>${esc(t.model_id || "the loaded model")}</code> for a JSON plan. This view polls <code>GET /api/v1/tasks/{task_id}</code> every second.</div></div>
      <div class="u-mt-3 skeleton-grid" aria-hidden="true"><div class="u-skeleton-46 skeleton-line"></div><div class="u-skeleton-78 skeleton-line"></div><div class="u-skeleton-64 skeleton-line"></div><div class="u-skeleton-70 skeleton-line"></div></div>`;
  } else if (t.status === "failed") {
    planBody = `<div class="error-state" role="alert">
      <div class="error-state-title">${icon("alert")}<span>Planning failed — ${esc(titleCase(t.error?.code || "failed"))}</span></div>
      <p>${esc(t.error?.message || "The task failed without an error message.")}</p>
      ${t.error?.code === "model_not_loaded" || t.error?.code === "no_model" ? `<div class="error-state-actions"><a class="btn btn-sm btn-primary" href="#/models">Load a model</a></div>` : ""}
    </div>`;
  } else if (steps.length) {
    planBody = `<div class="timeline">${steps
      .map((s) => `<div class="timeline-item done">
        <div class="timeline-dot"><span class="dot"></span></div>
        <div class="timeline-body">
          <p class="timeline-title"><span class="chip chip-accent">Step ${esc(String(s.index))}</span> ${esc(s.title)}</p>
          <p class="u-pre-wrap timeline-detail">${esc(s.detail)}</p>
          ${s.tool ? `<div class="chips"><span class="chip">tool: ${esc(s.tool)}</span></div>` : ""}
        </div>
      </div>`)
      .join("")}</div>`;
  } else {
    planBody = emptyHTML("list", "Task completed without steps", "The server marked this task succeeded but returned an empty plan. No steps are shown because none were stored.");
  }
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="panel-title">${esc(truncate(t.goal, 72))}</p></div>
      <div class="chips">
        ${pill(t.status)}
        ${isActive(t) && state.polling ? `<span class="badge badge-info">polling</span>` : ""}
        <button class="btn btn-sm btn-quiet" type="button" data-action="copy-task" title="Copy task ID">${icon("copy", "icon-sm")}<span>Copy ID</span></button>
      </div>
    </div>
    ${t.error && t.status !== "failed" ? `<div class="u-mb-3 callout warn">${icon("alert")}<div>${esc(t.error.code)}: ${esc(t.error.message)}</div></div>` : ""}
    <dl class="u-mb-4 kv">
      <dt>Task ID</dt><dd class="mono">${esc(t.task_id)}</dd>
      <dt>Owner</dt><dd class="mono">${esc(t.owner_id)}</dd>
      <dt>Model</dt><dd class="mono">${esc(t.model_id || "not assigned")}</dd>
      <dt>Step limit</dt><dd class="mono">${esc(String(t.max_steps))}</dd>
      <dt>Created</dt><dd>${esc(formatDate(t.created_at))}</dd>
      <dt>Started</dt><dd>${esc(t.started_at ? formatDate(t.started_at) : "—")}</dd>
      <dt>Finished</dt><dd>${esc(t.finished_at ? formatDate(t.finished_at) : "—")}</dd>
    </dl>
    <div class="u-mb-4 callout">${icon("info")}<div><strong>Goal:</strong> ${esc(t.goal)}</div></div>
    <p class="u-mb-3 field-label">Stored plan</p>
    ${planBody}
  </div>`;
}

function renderRecent() {
  if (!state.recent.length) return `<p class="hint">Tasks submitted from this browser are listed here. They are convenience links only; each task is fetched again from the API by ID and owner.</p>`;
  return `<div class="session-list">${state.recent
    .map((t) => `<button class="session-item ${state.current && state.current.task_id === t.task_id ? "active" : ""}" type="button" data-action="open-task" data-id="${esc(t.task_id)}" aria-pressed="${Boolean(state.current && state.current.task_id === t.task_id)}">
      <span class="session-title">${esc(truncate(t.goal, 64))}</span>
      <span class="session-meta"><span>${esc(formatDate(t.created_at))}</span><span>${esc(t.task_id)}</span></span>
    </button>`)
    .join("")}</div>`;
}

function render() {
  const root = section.querySelector("#tasks-root");
  root.innerHTML = `
    <div class="grid-side">
      <div class="stack-lg">${renderForm()}</div>
      <div class="panel">
        <div class="panel-head"><div><p class="kicker">Local shortcuts</p><p class="panel-title">Recent tasks</p></div><button class="btn btn-sm btn-quiet" type="button" data-action="clear-recent">Clear</button></div>
        ${renderRecent()}
      </div>
    </div>
    <div id="task-detail">${renderTaskDetail()}</div>`;
}

/* ---------- polling ---------- */
function stopPolling() {
  state.polling = false;
  clearTimeout(state.pollTimer);
  state.pollTimer = null;
}

function schedulePoll() {
  clearTimeout(state.pollTimer);
  state.pollTimer = null;
  if (!isActive(state.current)) {
    state.polling = false;
    return;
  }
  state.polling = true;
  state.pollTimer = setTimeout(pollOnce, section.hidden ? 2000 : 1000);
}

async function pollOnce() {
  const t = state.current;
  if (!t || !isActive(t)) {
    state.polling = false;
    return;
  }
  try {
    const fresh = await api(`/api/v1/tasks/${encodeURIComponent(t.task_id)}`, { query: { owner_id: ctxRef.owner() } });
    if (t !== state.current || state.currentLoading) return;
    const wasActive = isActive(state.current);
    state.current = fresh;
    state.currentError = null;
    remember(fresh);
    if (wasActive && fresh.status === "succeeded") {
      toast("Plan ready", { tone: "ok", sub: `${fresh.plan?.length || 0} step(s) · ${fresh.task_id}` });
    } else if (wasActive && fresh.status === "failed") {
      toast("Planning task failed", { tone: "error", sub: `${fresh.error?.code || "failed"}: ${fresh.error?.message || ""}` });
    }
  } catch (err) {
    if (t !== state.current || state.currentLoading) return;
    state.currentError = err;
    stopPolling();
    if (!section.hidden) render();
    return;
  }
  if (!section.hidden) render();
  if (isActive(state.current)) schedulePoll();
  else state.polling = false;
}

async function openTask(id, { quiet = false } = {}) {
  stopPolling();
  state.currentLoading = true;
  state.currentError = null;
  if (!quiet) render();
  try {
    state.current = await api(`/api/v1/tasks/${encodeURIComponent(id)}`, { query: { owner_id: ctxRef.owner() } });
    remember(state.current);
  } catch (err) {
    state.current = null;
    state.currentError = err;
  } finally {
    state.currentLoading = false;
  }
  render();
  if (isActive(state.current)) schedulePoll();
}

async function submitTask() {
  const f = state.form;
  const goal = f.goal.trim();
  state.fieldErrors = {};
  state.submitError = null;
  if (goal.length < 3) {
    state.fieldErrors.goal = "Write a goal of at least 3 characters.";
    render();
    const el = section.querySelector("#task-goal");
    if (el) el.focus();
    return;
  }
  const body = {
    owner_id: ctxRef.owner(),
    goal,
    context: f.context.trim() || null,
    max_steps: Math.max(1, Math.min(20, Math.round(Number(f.max_steps) || 5))),
    max_tokens: Math.max(64, Math.min(4096, Math.round(Number(f.max_tokens) || 512))),
    temperature: Math.max(0, Math.min(2, Number(f.temperature) || 0)),
    seed: Math.round(Number(f.seed) || 0),
  };
  const model = loadedModel();
  if (model) body.model_id = model;
  state.submitting = true;
  render();
  try {
    const task = await api("/api/v1/tasks/plan", { method: "POST", body, timeout: 60000 });
    state.current = task;
    state.currentError = null;
    remember(task);
    toast("Task queued", { tone: "ok", sub: `${task.task_id} · poll for the plan` });
    state.submitting = false;
    render();
    if (isActive(task)) schedulePoll();
  } catch (err) {
    state.submitting = false;
    state.submitError = err;
    toast("Could not queue task", { tone: "error", sub: err.message });
    render();
  }
}

/* ---------- events ---------- */
function bind() {
  section.addEventListener("input", (event) => {
    const el = event.target;
    const map = { "task-goal": "goal", "task-context": "context", "task-steps": "max_steps", "task-tokens": "max_tokens", "task-temp": "temperature", "task-seed": "seed" };
    if (map[el.id]) {
      state.form[map[el.id]] = el.value;
      if (el.id === "task-goal" && state.fieldErrors.goal && el.value.trim().length >= 3) {
        state.fieldErrors.goal = "";
        const slot = section.querySelector('[data-error-for="goal"]');
        if (slot) slot.textContent = "";
      }
    }
  });
  section.addEventListener("submit", async (event) => {
    if (event.target.id !== "task-form") return;
    event.preventDefault();
    if (state.submitting || !loadedModel()) return;
    await submitTask();
  });
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "refresh-tasks") {
      btn.disabled = true;
      try {
        await ctxRef.refreshGlobal();
        await refresh(section, ctxRef);
      } finally {
        btn.disabled = false;
      }
    } else if (action === "open-task") {
      await openTask(btn.dataset.id);
    } else if (action === "copy-task") {
      if (state.current) await copyText(state.current.task_id, "Task ID copied");
    } else if (action === "poll-current") {
      if (state.current) await openTask(state.current.task_id);
      else if (state.recent.length) await openTask(state.recent[0].task_id);
    } else if (action === "focus-goal") {
      const el = section.querySelector("#task-goal");
      if (el) el.focus();
    } else if (action === "clear-recent") {
      state.recent = [];
      saveRecent();
      render();
    }
  });
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  loadRecent();
  bind();
  window.addEventListener("mie:global", () => {
    if (!section.hidden && !state.submitting) render();
  });
  render();
  if (state.recent.length) {
    await openTask(state.recent[0].task_id, { quiet: true });
  }
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  if (state.current) await openTask(state.current.task_id, { quiet: true });
  else if (state.recent.length) await openTask(state.recent[0].task_id, { quiet: true });
  else render();
}
