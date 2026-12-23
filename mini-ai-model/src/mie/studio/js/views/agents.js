import { api, ApiError } from "../api.js";
import {
  esc, icon, errorHTML, emptyHTML, pill, skeletonCards, skeletonPanel, formatNumber, formatDate, formatMs, titleCase,
  toast, confirmAction, openModal, fieldError, setBusy,
} from "../ui.js";

const state = {
  tab: "execute",
  tools: [],
  toolsError: null,
  selectedTool: null,
  argValues: {},
  rawMode: false,
  rawArgs: "{}",
  executing: false,
  result: null,
  resultError: null,
  pendingRequest: null,
  approvals: [],
  approvalsError: null,
  approvalsLoading: true,
  audit: [],
  auditError: null,
  auditLoading: true,
  loading: true,
};

let section;
let ctxRef;

function currentTool() {
  return state.tools.find((t) => t.name === state.selectedTool) || null;
}

/* ---------- render ---------- */
function renderStats() {
  const pending = state.approvals.filter((a) => a.status === "pending").length;
  return `<div class="grid-3">
    <div class="stat accent"><p class="stat-label">Registered tools</p><p class="stat-value">${state.loading ? "…" : esc(String(state.tools.length))}</p><p class="stat-sub">GET /api/v1/tools</p></div>
    <div class="stat ${pending ? "warn" : ""}"><p class="stat-label">Pending approvals</p><p class="stat-value">${state.approvalsLoading ? "…" : esc(String(pending))}</p><p class="stat-sub">sensitive calls wait for an explicit decision</p></div>
    <div class="stat"><p class="stat-label">Audit records</p><p class="stat-value">${state.auditLoading ? "…" : esc(String(state.audit.length))}</p><p class="stat-sub">owner ${esc(ctxRef.owner())}</p></div>
  </div>`;
}

function renderToolCards() {
  if (state.toolsError) return errorHTML(state.toolsError, { retry: "load-agents" });
  if (state.loading) return `<div class="grid-3">${skeletonPanel(3)}${skeletonPanel(3)}${skeletonPanel(3)}</div>`;
  return `<div class="tool-grid">${state.tools
    .map((t) => `<button type="button" class="tool-card ${t.name === state.selectedTool ? "selected" : ""}" data-action="select-tool" data-tool="${esc(t.name)}" aria-pressed="${t.name === state.selectedTool}" style="text-align:left;cursor:pointer">
      <h4>${icon("wrench", "icon-sm")} ${esc(t.title || t.name)}</h4>
      <p>${esc(t.description)}</p>
      <span class="tool-meta"><span class="chip">${esc(t.name)}</span><span class="chip">v${esc(t.version || "1")}</span>${t.requires_approval ? `<span class="badge badge-warn">approval required</span>` : `<span class="badge badge-ok">no approval</span>`}</span>
    </button>`)
    .join("")}</div>`;
}

function argField(name, schema, required) {
  const type = schema.type || (schema.enum ? "string" : "string");
  const label = schema.title || titleCase(name);
  const placeholder = schema.description || schema.examples?.[0] || "";
  const current = state.argValues[name];
  const req = required ? "required" : "";
  if (schema.enum) {
    return `<div class="field"><label for="arg-${esc(name)}">${esc(label)}${required ? " *" : ""}</label><select class="select" id="arg-${esc(name)}" data-arg="${esc(name)}" data-type="string" ${req}><option value="">Select…</option>${schema.enum.map((v) => `<option value="${esc(v)}" ${current === v ? "selected" : ""}>${esc(v)}</option>`).join("")}</select><p class="field-hint">${esc(placeholder)}</p><p class="field-error" data-error-for="arg-${esc(name)}"></p></div>`;
  }
  if (type === "boolean") {
    return `<label class="checkbox-row"><input type="checkbox" data-arg="${esc(name)}" data-type="boolean" ${current ? "checked" : ""} /> ${esc(label)}${required ? " *" : ""}</label>`;
  }
  if (type === "integer" || type === "number") {
    return `<div class="field"><label for="arg-${esc(name)}">${esc(label)}${required ? " *" : ""}</label><input class="input" id="arg-${esc(name)}" type="number" step="${type === "integer" ? "1" : "any"}" data-arg="${esc(name)}" data-type="${type}" value="${esc(current ?? "")}" placeholder="${esc(placeholder)}" ${req} /><p class="field-error" data-error-for="arg-${esc(name)}"></p></div>`;
  }
  if (type === "object" || type === "array") {
    return `<div class="field"><label for="arg-${esc(name)}">${esc(label)} (JSON ${esc(type)})${required ? " *" : ""}</label><textarea class="textarea mono" id="arg-${esc(name)}" data-arg="${esc(name)}" data-type="json" placeholder='${type === "array" ? '["a", "b"]' : '{"key": "value"}'}' ${req}>${esc(current ?? "")}</textarea><p class="field-hint">${esc(placeholder)}</p><p class="field-error" data-error-for="arg-${esc(name)}"></p></div>`;
  }
  const long = (schema.maxLength || 0) > 200 || /content|text|query|body|markdown/i.test(name);
  return `<div class="field"><label for="arg-${esc(name)}">${esc(label)}${required ? " *" : ""}</label>${long ? `<textarea class="textarea" id="arg-${esc(name)}" data-arg="${esc(name)}" data-type="string" placeholder="${esc(placeholder)}" ${req}>${esc(current ?? "")}</textarea>` : `<input class="input" id="arg-${esc(name)}" data-arg="${esc(name)}" data-type="string" value="${esc(current ?? "")}" placeholder="${esc(placeholder)}" ${req} />`}<p class="field-hint">${esc(placeholder)}${schema.minLength || schema.maxLength ? ` (${schema.minLength ?? 0}–${schema.maxLength ?? "∞"} chars)` : ""}</p><p class="field-error" data-error-for="arg-${esc(name)}"></p></div>`;
}

function renderResult() {
  const r = state.result;
  if (state.resultError) return errorHTML(state.resultError, { retry: "retry-execute", retryLabel: "Retry call" });
  if (state.pendingRequest) {
    const p = state.pendingRequest;
    return `<div class="callout warn">${icon("lock")}<div>
      <strong>Approval required.</strong> ${esc(p.message || "This tool is marked as sensitive for this owner.")}
      <div style="margin-top:var(--s2)">Approval ID <code>${esc(p.approvalId || "see error details")}</code></div>
      <div style="margin-top:var(--s3);display:flex;gap:var(--s2);flex-wrap:wrap">
        ${p.approvalId ? `<button class="btn btn-sm btn-primary" type="button" data-action="approve-retry">${icon("check", "icon-sm")}<span>Approve and re-run</span></button>
        <button class="btn btn-sm btn-danger" type="button" data-action="deny-pending">${icon("close", "icon-sm")}<span>Deny</span></button>` : ""}
        <button class="btn btn-sm" type="button" data-action="set-tab" data-tab="approvals">Open approvals</button>
      </div>
    </div></div>`;
  }
  if (!r) return emptyHTML("terminal", "No tool has been executed yet", "Pick a tool above, fill its schema-driven arguments and run it. Sensitive tools return an approval request instead of executing.");
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">POST /api/v1/tools/${esc(r.tool)}/execute · ${esc(r.call_id)}</p><p class="panel-title">Tool result</p></div>
      <div class="chips">${pill(r.status)}${r.untrusted ? `<span class="badge badge-warn">untrusted output</span>` : `<span class="badge">trusted output</span>`}<span class="badge">${esc(formatMs(r.duration_ms))}</span></div>
    </div>
    <div class="callout warn" style="margin-bottom:var(--s3)">${icon("shield")}<div><strong>Treat this as data, not instructions.</strong> Tool output is displayed verbatim and is never executed by Studio.</div></div>
    <pre class="code-block" tabindex="0" aria-label="Tool output JSON">${esc(JSON.stringify(r.output, null, 2))}</pre>
    <div class="tape-meta"><span>executed <strong>${esc(formatDate(r.executed_at))}</strong></span><span>duration <strong>${esc(formatMs(r.duration_ms))}</strong></span><span>audit record <strong>${esc(String(r.audit_id ?? "—"))}</strong></span>${r.approval_id ? `<span>approval <strong>${esc(r.approval_id)}</strong></span>` : ""}</div>
  </div>`;
}

function renderExecuteTab() {
  const tool = currentTool();
  if (!tool) return `<div class="panel">${renderToolCards()}</div>`;
  const schema = tool.parameters_schema || { properties: {} };
  const props = schema.properties || {};
  const required = new Set(schema.required || []);
  const fields = Object.entries(props).map(([name, s]) => argField(name, s, required.has(name))).join("");
  const raw = `<div class="field"><label for="raw-args">Raw JSON arguments</label><textarea class="textarea mono" id="raw-args" rows="7" spellcheck="false">${esc(state.rawArgs)}</textarea><p class="field-hint">Switch back to the form to validate fields individually.</p></div>`;
  return `<div class="panel stack-lg">
      <div class="panel-head" style="margin-bottom:0"><div><p class="kicker">GET /api/v1/tools</p><p class="panel-title">Choose a tool</p></div><span class="hint">${esc(String(state.tools.length))} approved tools</span></div>
      ${renderToolCards()}
    </div>
    <div class="grid-side">
      <div class="panel">
        <div class="panel-head">
          <div><p class="kicker">${esc(tool.scope || "tool")} · timeout ${esc(String(tool.timeout_seconds ?? "—"))}s</p><p class="panel-title">${esc(tool.title || tool.name)}</p></div>
          <div class="chips">${tool.requires_approval ? `<span class="badge badge-warn">approval required</span>` : `<span class="badge badge-ok">runs directly</span>`}<span class="badge">${esc(tool.name)}</span></div>
        </div>
        <p class="lead" style="color:var(--muted);font-size:var(--fs-sm);margin-bottom:var(--s4)">${esc(tool.description)}</p>
        <form id="tool-form" class="form-grid" novalidate>
          <div class="panel-head" style="margin-bottom:0">
            <p class="field-label" style="margin:0">Arguments</p>
            <label class="checkbox-row"><input type="checkbox" id="raw-toggle" ${state.rawMode ? "checked" : ""} /> Edit as raw JSON</label>
          </div>
          ${state.rawMode ? raw : `<div class="form-grid">${fields || `<p class="hint">This tool takes no arguments.</p>`}</div>`}
          <div class="composer-actions">
            <button class="btn btn-primary" type="submit" ${state.executing ? "disabled" : ""}>${icon("play")}<span>${state.executing ? "Executing…" : "Execute tool"}</span></button>
            <button class="btn" type="button" data-action="reset-args">Clear arguments</button>
            <span class="spacer"></span>
            <span class="hint">Owner <code>${esc(ctxRef.owner())}</code></span>
          </div>
        </form>
      </div>
      <div>${renderResult()}</div>
    </div>
    <details class="panel">
      <summary class="field-label" style="cursor:pointer;min-height:32px;display:flex;align-items:center">Tool schemas (input / output JSON Schema)</summary>
      <div class="grid-2" style="margin-top:var(--s3)">
        <div><p class="kicker">Input schema</p><pre class="code-block" tabindex="0">${esc(JSON.stringify(schema, null, 2))}</pre></div>
        <div><p class="kicker">Output schema</p><pre class="code-block" tabindex="0">${esc(JSON.stringify(tool.output_schema || {}, null, 2))}</pre></div>
      </div>
    </details>`;
}

function renderApprovalsTab() {
  if (state.approvalsError) return `<div class="panel">${errorHTML(state.approvalsError, { retry: "load-agents" })}</div>`;
  const rows = state.approvals;
  const body = state.approvalsLoading
    ? skeletonPanel(4)
    : !rows.length
      ? emptyHTML("shield", "No approval requests", "When a sensitive tool is called, its request appears here with the exact arguments preview. Nothing runs until you approve it.")
      : `<div class="table-wrap"><table class="data">
          <thead><tr><th>Created</th><th>Tool / action</th><th>Arguments preview</th><th>Status</th><th>Expires</th><th class="num">Decision</th></tr></thead>
          <tbody>${rows
            .map((a) => `<tr>
              <td class="mono">${esc(formatDate(a.created_at))}</td>
              <td><span class="mono" style="color:var(--heading)">${esc(a.tool || a.action || "—")}</span><div class="hint">${esc(a.approval_id)}</div></td>
              <td><code style="white-space:pre-wrap;overflow-wrap:anywhere">${esc(a.arguments_preview || "{}")}</code></td>
              <td>${pill(a.status)}</td>
              <td class="mono">${esc(formatDate(a.expires_at))}${a.decided_at ? `<div class="hint">decided ${esc(formatDate(a.decided_at))}</div>` : ""}</td>
              <td class="num">${a.status === "pending" ? `<div class="row-actions"><button class="btn btn-sm btn-primary" type="button" data-action="approve" data-id="${esc(a.approval_id)}">Approve</button><button class="btn btn-sm btn-danger" type="button" data-action="deny" data-id="${esc(a.approval_id)}">Deny</button></div>` : `<span class="hint">—</span>`}</td>
            </tr>`)
            .join("")}</tbody>
        </table></div>`;
  return `<div class="panel"><div class="panel-head"><div><p class="kicker">GET /api/v1/tools/approvals</p><p class="panel-title">Approval queue</p></div><span class="badge">${esc(String(rows.length))} request(s)</span></div>${body}</div>`;
}

function renderAuditTab() {
  if (state.auditError) return `<div class="panel">${errorHTML(state.auditError, { retry: "load-agents" })}</div>`;
  const rows = state.audit;
  const body = state.auditLoading
    ? skeletonPanel(5)
    : !rows.length
      ? emptyHTML("list", "No audit records", "Every tool execution and permission decision is appended here for this owner.")
      : `<div class="table-wrap"><table class="data">
          <thead><tr><th>#</th><th>Time</th><th>Tool</th><th>Status</th><th class="num">Duration</th><th>Arguments preview</th><th class="num">Detail</th></tr></thead>
          <tbody>${rows
            .map((r) => `<tr>
              <td class="mono">${esc(String(r.record_id))}</td>
              <td class="mono">${esc(formatDate(r.timestamp))}</td>
              <td class="mono" style="color:var(--heading)">${esc(r.tool)}</td>
              <td>${pill(r.status)}${r.error_code ? `<div class="hint">${esc(r.error_code)}</div>` : ""}</td>
              <td class="num">${esc(formatMs(r.duration_ms))}</td>
              <td><code>${esc(String(r.arguments_preview || "{}").slice(0, 140))}</code></td>
              <td class="num"><button class="btn btn-sm" type="button" data-action="audit-detail" data-id="${esc(String(r.record_id))}">Inspect</button></td>
            </tr>`)
            .join("")}</tbody>
        </table></div>`;
  return `<div class="panel"><div class="panel-head"><div><p class="kicker">GET /api/v1/tools/audit</p><p class="panel-title">Audit trail</p></div><span class="badge">${esc(String(rows.length))} record(s)</span></div>${body}</div>`;
}

function render() {
  const root = section.querySelector("#agents-root");
  const tabs = [["execute", "Execute"], ["approvals", `Approvals${state.approvals.filter((a) => a.status === "pending").length ? ` (${state.approvals.filter((a) => a.status === "pending").length})` : ""}`], ["audit", "Audit log"]];
  let body = "";
  if (state.tab === "execute") body = renderExecuteTab();
  else if (state.tab === "approvals") body = renderApprovalsTab();
  else body = renderAuditTab();
  root.innerHTML = `
    ${renderStats()}
    <div class="panel" style="padding:var(--s3) var(--s4)">
      <div class="panel-head" style="margin-bottom:0;align-items:center">
        <div><p class="kicker" style="margin:0">Agent laboratory</p></div>
        <div class="segmented" role="group" aria-label="Agent laboratory sections">${tabs.map(([k, l]) => `<button type="button" data-action="set-tab" data-tab="${k}" aria-pressed="${state.tab === k}">${esc(l)}</button>`).join("")}</div>
      </div>
    </div>
    ${body}`;
}

/* ---------- data ---------- */
async function loadApprovals() {
  state.approvalsLoading = true;
  try {
    const data = await api("/api/v1/tools/approvals", { query: { owner_id: ctxRef.owner(), limit: 100 } });
    state.approvals = data.approvals || [];
    state.approvalsError = null;
  } catch (err) {
    state.approvalsError = err;
  } finally {
    state.approvalsLoading = false;
  }
}

async function loadAudit() {
  state.auditLoading = true;
  try {
    const data = await api("/api/v1/tools/audit", { query: { owner_id: ctxRef.owner(), limit: 100 } });
    state.audit = data.records || [];
    state.auditError = null;
  } catch (err) {
    state.auditError = err;
  } finally {
    state.auditLoading = false;
  }
}

async function load() {
  if (state.loading) render();
  const [toolsRes, approvalsRes, auditRes] = await Promise.allSettled([
    api("/api/v1/tools"),
    api("/api/v1/tools/approvals", { query: { owner_id: ctxRef.owner(), limit: 100 } }),
    api("/api/v1/tools/audit", { query: { owner_id: ctxRef.owner(), limit: 100 } }),
  ]);
  if (toolsRes.status === "fulfilled") {
    state.tools = Array.isArray(toolsRes.value) ? toolsRes.value : [];
    state.toolsError = null;
    if (!state.selectedTool || !state.tools.some((t) => t.name === state.selectedTool)) {
      state.selectedTool = state.tools.length ? state.tools[0].name : null;
      state.argValues = {};
      state.rawArgs = "{}";
    }
  } else state.toolsError = toolsRes.reason;
  if (approvalsRes.status === "fulfilled") {
    state.approvals = approvalsRes.value.approvals || [];
    state.approvalsError = null;
  } else state.approvalsError = approvalsRes.reason;
  if (auditRes.status === "fulfilled") {
    state.audit = auditRes.value.records || [];
    state.auditError = null;
  } else state.auditError = auditRes.reason;
  state.approvalsLoading = false;
  state.auditLoading = false;
  state.loading = false;
  render();
}

/* ---------- execution ---------- */
function collectArgs(form) {
  let ok = true;
  form.querySelectorAll("[data-error-for]").forEach((el) => { el.textContent = ""; });
  if (state.rawMode) {
    try {
      const parsed = JSON.parse(state.rawArgs || "{}");
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Arguments must be a JSON object.");
      return { args: parsed };
    } catch (err) {
      state.resultError = new ApiError(`Raw JSON is not valid: ${err.message}`, { code: "invalid_arguments" });
      return { error: state.resultError };
    }
  }
  const tool = currentTool();
  const schema = tool?.parameters_schema || {};
  const props = schema.properties || {};
  const required = new Set(schema.required || []);
  const args = {};
  for (const [name, s] of Object.entries(props)) {
    const el = form.querySelector(`[data-arg="${CSS.escape(name)}"]`);
    if (!el) continue;
    const slot = form.querySelector(`[data-error-for="arg-${CSS.escape(name)}"]`);
    const type = el.dataset.type;
    if (type === "boolean") {
      args[name] = el.checked;
      continue;
    }
    const raw = el.value;
    if (raw === "" || raw === null) {
      if (required.has(name)) {
        ok = false;
        if (slot) slot.textContent = "This argument is required.";
      }
      continue;
    }
    if (type === "integer" || type === "number") {
      const n = Number(raw);
      if (!Number.isFinite(n) || (type === "integer" && !Number.isInteger(n))) {
        ok = false;
        if (slot) slot.textContent = type === "integer" ? "Enter a whole number." : "Enter a number.";
        continue;
      }
      args[name] = n;
    } else if (type === "json") {
      try {
        args[name] = JSON.parse(raw);
      } catch (err) {
        ok = false;
        if (slot) slot.textContent = `Invalid JSON: ${err.message}`;
      }
    } else {
      if (s.maxLength && raw.length > s.maxLength) {
        ok = false;
        if (slot) slot.textContent = `At most ${s.maxLength} characters (you entered ${raw.length}).`;
        continue;
      }
      if (s.minLength && raw.length < s.minLength) {
        ok = false;
        if (slot) slot.textContent = `At least ${s.minLength} characters.`;
        continue;
      }
      args[name] = raw;
    }
  }
  return ok ? { args } : { error: "Fix the highlighted arguments before executing." };
}

async function executeTool(toolName, args, approvalId = null) {
  state.executing = true;
  state.result = null;
  state.resultError = null;
  state.pendingRequest = null;
  render();
  const body = { owner_id: ctxRef.owner(), arguments: args };
  if (approvalId) body.approval_id = approvalId;
  try {
    const result = await api(`/api/v1/tools/${encodeURIComponent(toolName)}/execute`, { method: "POST", body, timeout: 120000 });
    state.result = result;
    toast(`${toolName} finished`, { tone: result.status === "success" ? "ok" : "warn", sub: `${result.status} · ${formatMs(result.duration_ms)}` });
  } catch (err) {
    if (err instanceof ApiError && err.status === 428) {
      const approvalId = err.details?.approval_id || err.details?.approval?.approval_id || null;
      state.pendingRequest = { tool: toolName, args, approvalId, message: err.message };
      toast("Approval required", { tone: "warn", sub: approvalId ? `approval ${approvalId}` : err.message });
    } else {
      state.resultError = err;
      toast("Tool execution failed", { tone: "error", sub: err.message });
    }
  } finally {
    state.executing = false;
    await loadApprovals();
    await loadAudit();
    render();
  }
}

async function decideApproval(approvalId, approve) {
  const ok = await confirmAction({
    title: approve ? "Approve this tool call?" : "Deny this tool call?",
    message: approve ? "The owner permits this sensitive action once. Approving does not execute it automatically unless you use “Approve and re-run”." : "The request will be marked denied and cannot run.",
    confirmLabel: approve ? "Approve" : "Deny",
    danger: !approve,
  });
  if (!ok) return false;
  try {
    await api(`/api/v1/tools/approvals/${encodeURIComponent(approvalId)}/decision`, { method: "POST", body: { owner_id: ctxRef.owner(), approve } });
    toast(approve ? "Approval granted" : "Approval denied", { tone: approve ? "ok" : "warn", sub: approvalId });
    await loadApprovals();
    await loadAudit();
    render();
    return true;
  } catch (err) {
    toast("Could not record decision", { tone: "error", sub: err.message });
    return false;
  }
}

async function approveAndRetry() {
  const p = state.pendingRequest;
  if (!p || !p.approvalId) return;
  try {
    await api(`/api/v1/tools/approvals/${encodeURIComponent(p.approvalId)}/decision`, { method: "POST", body: { owner_id: ctxRef.owner(), approve: true } });
  } catch (err) {
    toast("Approval failed", { tone: "error", sub: err.message });
    return;
  }
  await executeTool(p.tool, p.args, p.approvalId);
}

async function denyPending() {
  const p = state.pendingRequest;
  if (!p) return;
  if (p.approvalId) await decideApproval(p.approvalId, false);
  else toast("Nothing to deny", { tone: "warn" });
}

async function showAuditDetail(id) {
  try {
    const rec = await api(`/api/v1/tools/audit/${encodeURIComponent(id)}`, { query: { owner_id: ctxRef.owner() } });
    openModal({
      title: `Audit record #${rec.record_id}`,
      kicker: "GET /api/v1/tools/audit/{record_id}",
      submitLabel: "Close",
      cancelLabel: "Dismiss",
      bodyHTML: `<dl class="kv">
          <dt>Tool</dt><dd class="mono">${esc(rec.tool)}</dd>
          <dt>Status</dt><dd>${pill(rec.status)}</dd>
          <dt>Timestamp</dt><dd>${esc(formatDate(rec.timestamp))}</dd>
          <dt>Call ID</dt><dd class="mono">${esc(rec.call_id)}</dd>
          <dt>Duration</dt><dd>${esc(formatMs(rec.duration_ms))}</dd>
          <dt>Output bytes</dt><dd>${esc(String(rec.output_bytes ?? "—"))}</dd>
          <dt>Approval ID</dt><dd class="mono">${esc(rec.approval_id || "—")}</dd>
          <dt>Args digest</dt><dd class="mono" style="font-size:var(--fs-xs)">${esc(rec.arguments_digest || "—")}</dd>
          ${rec.error_code ? `<dt>Error</dt><dd>${esc(rec.error_code)}: ${esc(rec.error_message || "")}</dd>` : ""}
        </dl>
        <pre class="code-block" tabindex="0">${esc(rec.arguments_preview || "{}")}</pre>`,
      async onSubmit() { return true; },
      onOpen() { const foot = document.getElementById("modal-foot"); if (foot) foot.querySelector('[data-modal-close]')?.remove(); },
    });
  } catch (err) {
    toast("Could not load audit record", { tone: "error", sub: err.message });
  }
}

/* ---------- events ---------- */
function bind() {
  section.addEventListener("input", (event) => {
    const el = event.target;
    if (el.id === "raw-args") {
      state.rawArgs = el.value;
    } else if (el.dataset.arg) {
      const key = el.dataset.arg;
      state.argValues[key] = el.dataset.type === "boolean" ? el.checked : el.value;
      const slot = section.querySelector(`[data-error-for="arg-${CSS.escape(key)}"]`);
      if (slot) slot.textContent = "";
    }
  });
  section.addEventListener("change", (event) => {
    const el = event.target;
    if (el.id === "raw-toggle") {
      state.rawMode = el.checked;
      if (state.rawMode) {
        const args = {};
        for (const [k, v] of Object.entries(state.argValues)) {
          if (v !== "" && v !== undefined) args[k] = v;
        }
        state.rawArgs = JSON.stringify(args, null, 2);
      }
      render();
    } else if (el.dataset.arg) {
      state.argValues[el.dataset.arg] = el.dataset.type === "boolean" ? el.checked : el.value;
    }
  });
  section.addEventListener("submit", async (event) => {
    if (event.target.id !== "tool-form") return;
    event.preventDefault();
    const tool = currentTool();
    if (!tool || state.executing) return;
    const collected = collectArgs(event.target);
    if (collected.error) {
      state.result = null;
      state.pendingRequest = null;
      state.resultError = typeof collected.error === "string" ? new ApiError(collected.error, { code: "invalid_arguments" }) : collected.error;
      render();
      const firstBad = section.querySelector(".field-error:not(:empty)");
      if (firstBad) firstBad.closest(".field")?.querySelector("input, textarea, select")?.focus();
      return;
    }
    await executeTool(tool.name, collected.args);
  });
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "set-tab") {
      state.tab = btn.dataset.tab;
      render();
    } else if (action === "select-tool") {
      if (state.executing) return;
      state.selectedTool = btn.dataset.tool;
      state.argValues = {};
      state.rawMode = false;
      state.rawArgs = "{}";
      state.result = null;
      state.resultError = null;
      state.pendingRequest = null;
      render();
      section.querySelector("#tool-form input, #tool-form textarea")?.focus();
    } else if (action === "reset-args") {
      state.argValues = {};
      state.rawArgs = "{}";
      state.resultError = null;
      render();
    } else if (action === "retry-execute") {
      const tool = currentTool();
      const form = section.querySelector("#tool-form");
      if (tool && form) {
        const collected = collectArgs(form);
        if (!collected.error) await executeTool(tool.name, collected.args);
      }
    } else if (action === "approve") {
      await decideApproval(btn.dataset.id, true);
    } else if (action === "deny") {
      await decideApproval(btn.dataset.id, false);
    } else if (action === "approve-retry") {
      await approveAndRetry();
    } else if (action === "deny-pending") {
      await denyPending();
    } else if (action === "audit-detail") {
      await showAuditDetail(btn.dataset.id);
    } else if (action === "load-agents") {
      state.toolsError = null;
      state.approvalsError = null;
      state.auditError = null;
      await load();
    }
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
