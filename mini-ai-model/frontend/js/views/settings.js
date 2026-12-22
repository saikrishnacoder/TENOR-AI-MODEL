import { api } from "../api.js";
import { getConfig, saveConfig, setToken } from "../store.js";
import {
  esc, icon, errorHTML, emptyHTML, skeletonPanel, formatDate, formatDuration, formatNumber,
  titleCase, toast, openModal, confirmAction, fieldError,
} from "../ui.js";

const state = {
  permsLoading: true,
  permsError: null,
  permissions: null,
  dirsLoading: true,
  dirsError: null,
  dirs: null,
  busyTools: new Set(),
  busyDir: null,
  testResult: null,
  testError: null,
  testing: false,
  savedAt: null,
};

let section;
let ctxRef;

function owner() {
  return ctxRef.owner();
}

async function loadPolicy() {
  state.permsLoading = true;
  state.dirsLoading = true;
  state.permsError = null;
  state.dirsError = null;
  renderPolicy();
  const o = owner();
  const [perms, dirs] = await Promise.allSettled([
    api("/api/v1/tools/permissions", { query: { owner_id: o } }),
    api("/api/v1/tools/directories", { query: { owner_id: o } }),
  ]);
  if (perms.status === "fulfilled") {
    state.permissions = perms.value;
    state.permsError = null;
  } else {
    state.permsError = perms.reason;
  }
  if (dirs.status === "fulfilled") {
    state.dirs = dirs.value;
    state.dirsError = null;
  } else {
    state.dirsError = dirs.reason;
  }
  state.permsLoading = false;
  state.dirsLoading = false;
  renderPolicy();
}

async function togglePermission(tool, patch) {
  state.busyTools.add(tool);
  renderPolicy();
  try {
    const updated = await api("/api/v1/tools/permissions", {
      method: "PUT",
      body: { owner_id: owner(), tool, ...patch },
    });
    state.permissions = updated;
    state.permsError = null;
    toast("Permission updated", { tone: "ok", sub: `${tool}: ${Object.entries(patch).map(([k, v]) => `${k.replace("_", " ")}=${v}`).join(", ")}` });
  } catch (err) {
    state.permsError = err;
    toast("Permission change failed", { tone: "error", sub: err.message });
    await loadPolicy();
  } finally {
    state.busyTools.delete(tool);
    renderPolicy();
  }
}

function openAddDirectory() {
  openModal({
    title: "Approve a directory",
    kicker: "POST /api/v1/tools/directories",
    submitLabel: "Request approval",
    bodyHTML: `<div class="form-grid">
      <div class="field">
        <label for="dir-path">Absolute directory path</label>
        <input class="input" id="dir-path" name="path" type="text" required maxlength="1024" placeholder="e.g. C:\\Users\\you\\Documents\\reports" autocomplete="off">
        <p class="field-hint">Only files inside directories you approve here can be read by <code>file_metadata</code> and <code>document_reader</code>. Shell and network access stay disabled.</p>
        <p class="field-error" data-error-for="path"></p>
      </div>
      <div class="callout">${icon("shield")}<div>Adding a directory is a sensitive action: MIE creates an approval request first. You confirm it before the directory becomes available.</div></div>
    </div>`,
    onSubmit: async (_fd, form) => {
      const path = form.elements.path.value.trim();
      fieldError(form, "path", path ? "" : "A directory path is required.");
      if (!path) return false;
      try {
        await api("/api/v1/tools/directories", { method: "POST", body: { owner_id: owner(), path } });
        await loadPolicy();
        toast("Directory approved", { tone: "ok", sub: path });
        return true;
      } catch (err) {
        if (err.status === 428) {
          const approvalId = err.details && (err.details.approval_id || err.details.approvalId);
          if (!approvalId) return "Approval is required, but the engine did not return an approval id.";
          setTimeout(async () => {
            const ok = await confirmAction({
              title: "Approve this directory?",
              message: `Grant ${owner()} read access to files under:\n${path}\n\nApproval id: ${approvalId}`,
              confirmLabel: "Approve directory",
              danger: false,
            });
            if (!ok) {
              toast("Directory not added", { tone: "info", sub: "The approval request was left undecided." });
              return;
            }
            try {
              await api("/api/v1/tools/directories", { method: "POST", body: { owner_id: owner(), path, approval_id: approvalId } });
              await loadPolicy();
              toast("Directory approved", { tone: "ok", sub: path });
            } catch (inner) {
              toast("Directory was not added", { tone: "error", sub: inner.message });
              await loadPolicy();
            }
          }, 0);
          return true;
        }
        if (err.fieldErrors) {
          for (const [k, m] of Object.entries(err.fieldErrors)) fieldError(form, k, m);
        }
        return err.message || "Could not request the directory.";
      }
    },
  });
}

async function removeDirectory(dir) {
  const ok = await confirmAction({
    title: "Remove approved directory?",
    message: `Tools will no longer be able to read files under:\n${dir.path}`,
    confirmLabel: "Remove directory",
    danger: true,
  });
  if (!ok) return;
  state.busyDir = dir.directory_id;
  renderPolicy();
  try {
    await api(`/api/v1/tools/directories/${encodeURIComponent(dir.directory_id)}`, {
      method: "DELETE",
      query: { owner_id: owner() },
    });
    toast("Directory removed", { tone: "ok", sub: dir.path });
  } catch (err) {
    toast("Could not remove directory", { tone: "error", sub: err.message });
  } finally {
    state.busyDir = null;
    await loadPolicy();
  }
}

/* ---------- connection form ---------- */
function connectionValues() {
  const cfg = getConfig();
  const baseInput = section.querySelector("#set-api-base");
  const ownerInput = section.querySelector("#set-owner");
  const tokenInput = section.querySelector("#set-token");
  return {
    apiBase: (baseInput ? baseInput.value : cfg.apiBase).trim().replace(/\/+$/, ""),
    ownerId: (ownerInput ? ownerInput.value : cfg.ownerId).trim() || cfg.ownerId,
    token: tokenInput ? tokenInput.value.trim() : "",
    tokenDirty: tokenInput ? tokenInput.dataset.dirty === "true" : false,
  };
}

async function testConnection(values) {
  state.testing = true;
  state.testResult = null;
  state.testError = null;
  renderConnection();
  const base = values.apiBase || "";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  const started = performance.now();
  try {
    const target = `${base}/health`;
    let res;
    try {
      res = await fetch(target, { headers: { Accept: "application/json" }, signal: controller.signal });
    } catch (firstErr) {
      if (firstErr.name === "AbortError") throw firstErr;
      // Same-origin relative targets and CORS-restricted bases fail here.
      // If the base is absolute, try direct fetch to distinguish network failure.
      throw firstErr;
    }
    const text = await res.text();
    let body = null;
    try {
      body = text ? JSON.parse(text) : null;
    } catch {
      body = null;
    }
    if (!res.ok) {
      state.testError = { message: `GET ${target} returned HTTP ${res.status}.`, status: res.status };
    } else if (!body || typeof body !== "object") {
      state.testResult = { body: null, ms: performance.now() - started, status: res.status, note: "The endpoint answered but the body was not JSON — is this the MIE API?" };
    } else {
      state.testResult = { body, ms: performance.now() - started, status: res.status };
    }
  } catch (err) {
    state.testError = err.name === "AbortError"
      ? { message: "The health check timed out after 8 seconds.", code: "timeout" }
      : { message: err.message || "Could not reach the API base.", code: "network" };
  } finally {
    clearTimeout(timer);
    state.testing = false;
    renderConnection();
  }
}

function saveConnection(values, form) {
  fieldError(form, "apiBase", "");
  const raw = values.apiBase;
  if (raw && !/^https?:\/\//i.test(raw)) {
    fieldError(form, "apiBase", "Use a full URL starting with http:// or https://, or leave empty for same-origin.");
    return;
  }
  if (!values.ownerId) {
    fieldError(form, "ownerId", "Owner ID is required.");
    return;
  }
  saveConfig({ apiBase: raw, ownerId: values.ownerId });
  if (values.tokenDirty) setToken(values.token);
  state.savedAt = new Date().toISOString();
  toast("Connection saved", { tone: "ok", sub: `${raw || "same-origin"} · owner ${values.ownerId}` });
  window.dispatchEvent(new CustomEvent("mie:config"));
}

/* ---------- render ---------- */
function renderConnection() {
  const host = section && section.querySelector("#set-connection");
  if (!host) return;
  const cfg = getConfig();
  const hasToken = Boolean(cfg.token);
  const test = state.testResult;
  const testErr = state.testError;
  const health = test && test.body ? test.body : null;
  host.innerHTML = `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">Browser storage · localStorage + sessionStorage</p><p class="panel-title">API connection</p></div>
      <span class="badge">${esc(cfg.apiBase || "same-origin")}</span>
    </div>
    <form id="connection-form" novalidate>
      <div class="form-grid cols-2">
        <div class="field">
          <label for="set-api-base">API base URL</label>
          <input class="input" id="set-api-base" name="apiBase" type="url" inputmode="url" value="${esc(cfg.apiBase)}" placeholder="(empty = same origin)" autocomplete="off" spellcheck="false">
          <p class="field-hint">Empty means requests go to the origin serving Studio. Otherwise enter e.g. <code>http://127.0.0.1:8000</code>; cross-origin calls need that origin in <code>MIE_CORS_ORIGINS</code>.</p>
          <p class="field-error" data-error-for="apiBase"></p>
        </div>
        <div class="field">
          <label for="set-owner">Owner ID</label>
          <input class="input" id="set-owner" name="ownerId" type="text" value="${esc(cfg.ownerId)}" maxlength="120" autocomplete="off" spellcheck="false" required>
          <p class="field-hint">Every request is scoped to this owner. Memories, documents, runs and tasks for other owners are never returned.</p>
          <p class="field-error" data-error-for="ownerId"></p>
        </div>
      </div>
      <div class="field" style="margin-top:var(--s4)">
        <label for="set-token">Bearer token (optional)</label>
        <div style="display:flex;gap:var(--s2);flex-wrap:wrap">
          <input class="input" id="set-token" name="token" type="password" value="" placeholder="${hasToken ? "•••••••• (stored for this browser tab)" : "No token set"}" autocomplete="off" spellcheck="false" style="flex:1 1 220px">
          <button class="btn" type="button" data-action="toggle-token" aria-pressed="false">${icon("search", "icon-sm")}<span>Show</span></button>
          <button class="btn" type="button" data-action="clear-token" ${hasToken ? "" : "disabled"}>${icon("trash", "icon-sm")}<span>Clear token</span></button>
        </div>
        <p class="field-hint">Held in <code>sessionStorage</code> for this tab only (or supplied by the server as <code>&lt;meta name="mie-token"&gt;</code>). Required only when the engine runs with <code>MIE_API_TOKEN</code>.</p>
      </div>
      <div style="display:flex;gap:var(--s2);flex-wrap:wrap;margin-top:var(--s5)">
        <button class="btn btn-primary" type="submit">${icon("check", "icon-sm")}<span>Save connection</span></button>
        <button class="btn" type="button" data-action="test-connection" ${state.testing ? "disabled" : ""}>${icon("activity", "icon-sm")}<span>${state.testing ? "Testing…" : "Test connection"}</span></button>
        <a class="btn" href="${esc((cfg.apiBase || "") + "/docs")}" target="_blank" rel="noopener">${icon("book", "icon-sm")}<span>Open API docs</span></a>
      </div>
      <p class="field-hint" style="margin-top:var(--s3)">“Test connection” calls <code>GET ${esc((cfg.apiBase || "") || "")}${cfg.apiBase ? "/health" : "/health"}</code> with the values currently typed, without saving them.</p>
    </form>
    ${state.testing ? `<div style="margin-top:var(--s4)">${skeletonPanel(2)}</div>` : ""}
    ${testErr ? `<div class="callout danger" style="margin-top:var(--s4)">${icon("alert")}<div><strong>Connection test failed.</strong> ${esc(testErr.message)}${testErr.status ? ` (HTTP ${esc(String(testErr.status))})` : ""}${state.testError && state.testError.code === "network" && cfg.apiBase ? " Check that the MIE server is running, the URL includes the port, and this origin is allowed by CORS." : ""}</div></div>` : ""}
    ${test ? `<div class="callout ${health && health.status ? "ok" : "warn"}" style="margin-top:var(--s4)">${icon(health && health.status ? "check" : "alert")}<div>
      <strong>${health && health.status ? "API reachable" : "Unexpected health response"}</strong> in ${esc(formatNumber(test.ms, 0))} ms (HTTP ${esc(String(test.status))}).
      ${health ? `<div class="kv" style="margin-top:var(--s2)">
        ${Object.entries(health).filter(([, v]) => v !== null && typeof v !== "object").map(([k, v]) => `<div><span class="kv-key">${esc(titleCase(k))}</span><span class="kv-val">${esc(String(v))}</span></div>`).join("")}
      </div>` : `<div style="margin-top:var(--s1)">${esc(test.note || "No JSON body.")}</div>`}
      ${test.note && health ? `<div style="margin-top:var(--s1)">${esc(test.note)}</div>` : ""}
    </div></div>` : ""}
    ${state.savedAt ? `<p class="field-hint" style="margin-top:var(--s3)">Last saved ${esc(formatDate(state.savedAt))}. Changing the owner reloads every view for the new identity.</p>` : ""}
  </div>`;
}

function renderRuntime() {
  const host = section && section.querySelector("#set-runtime");
  if (!host) return;
  const g = ctxRef.global || {};
  const health = g.health;
  const inf = g.inference;
  const hw = g.hardware;
  const errs = g.errors || {};
  const errCount = Object.keys(errs).length;
  host.innerHTML = `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">Live runtime · refreshed ${esc(g.loadedAt ? formatDate(g.loadedAt) : "—")}</p><p class="panel-title">Engine status</p></div>
      <button class="btn btn-sm" type="button" data-action="refresh-runtime" ${g.loading ? "disabled" : ""}>${icon("refresh", "icon-sm")}<span>${g.loading ? "Refreshing…" : "Refresh runtime"}</span></button>
    </div>
    <div class="grid-3">
      <div class="stat ${health ? "accent" : "warn"}">
        <p class="stat-label">Health</p>
        <p class="stat-value" style="font-size:var(--fs-lg)">${esc(health ? (health.status || "ok") : "unreachable")}</p>
        <p class="stat-sub">${health ? `${esc(health.service || health.app || "MIE API")} ${esc(health.version || "")}${health.uptime_seconds != null ? ` · up ${esc(formatDuration(health.uptime_seconds * 1000))}` : health.uptime != null ? ` · up ${esc(String(health.uptime))}` : ""}` : esc(errs.health ? errs.health.message || "GET /health failed" : "No /health response")}</p>
      </div>
      <div class="stat ${inf && inf.backend_available ? "accent" : "warn"}">
        <p class="stat-label">Inference backend</p>
        <p class="stat-value" style="font-size:var(--fs-lg)">${inf && inf.backend_available ? esc(inf.backend || inf.backend_name || "available") : "unavailable"}</p>
        <p class="stat-sub">${esc(inf ? (inf.reason || inf.backend_reason || (inf.loaded_model ? `loaded: ${inf.loaded_model.model_id || inf.loaded_model}` : "no model loaded")) : "GET /api/v1/inference/status failed")}</p>
      </div>
      <div class="stat">
        <p class="stat-label">Hardware snapshot</p>
        <p class="stat-value" style="font-size:var(--fs-lg)">${hw ? esc(String(hw.cpu?.cores ?? hw.cpu?.logical_cores ?? hw.cpu_count ?? "—")) + " cores" : "unavailable"}</p>
        <p class="stat-sub">${hw ? `${esc(formatNumber((hw.memory?.total_bytes ?? hw.memory?.total ?? 0) / 1073741824, 1))} GB RAM${hw.gpu && hw.gpu.available ? " · GPU detected" : " · CPU only"}` : "GET /api/v1/system/hardware failed"}</p>
      </div>
    </div>
    ${errCount ? `<div class="callout warn" style="margin-top:var(--s4)">${icon("alert")}<div><strong>Some runtime endpoints failed.</strong><ul style="margin:var(--s1) 0 0 var(--s4)">${Object.entries(errs).map(([k, e]) => `<li><code>${esc(k)}</code>: ${esc(e.message || String(e))}</li>`).join("")}</ul></div></div>` : ""}
    <p class="field-hint" style="margin-top:var(--s4)">These values come from <code>GET /health</code>, <code>/api/v1/inference/status</code> and <code>/api/v1/system/hardware</code>. Nothing here is cached beyond the last successful response in this tab.</p>
  </div>`;
}

function renderPolicy() {
  const host = section && section.querySelector("#set-policy");
  if (!host) return;
  const p = state.permissions;
  const d = state.dirs;
  let permHTML;
  if (state.permsError && !p) permHTML = errorHTML(state.permsError, { retry: "policy-reload" });
  else if (state.permsLoading && !p) permHTML = skeletonPanel(4);
  else if (!p) permHTML = emptyHTML("shield", "No permission data", "The engine returned no permission records for this owner.");
  else {
    permHTML = `<div class="table-wrap"><table class="data">
      <thead><tr><th>Tool</th><th>Allowed</th><th>Needs approval</th><th>Default</th></tr></thead>
      <tbody>${p.tools.map((t) => {
        const busy = state.busyTools.has(t.tool);
        return `<tr>
          <td><strong>${esc(t.tool)}</strong><br><span class="field-hint">${t.allowed ? "enabled for this owner" : "blocked for this owner"}</span></td>
          <td><label class="switch"><input type="checkbox" data-action="perm-toggle" data-tool="${esc(t.tool)}" data-field="allowed" aria-label="Allow ${esc(t.tool)}" ${t.allowed ? "checked" : ""} ${busy ? "disabled" : ""}><span class="switch-track" aria-hidden="true"></span></label></td>
          <td><label class="switch"><input type="checkbox" data-action="perm-toggle" data-tool="${esc(t.tool)}" data-field="requires_approval" aria-label="Require approval for ${esc(t.tool)}" ${t.requires_approval ? "checked" : ""} ${busy ? "disabled" : ""}><span class="switch-track" aria-hidden="true"></span></label></td>
          <td><span class="field-hint">allowed ${t.default_allowed ? "yes" : "no"} · approval ${t.default_requires_approval ? "yes" : "no"}</span></td>
        </tr>`;
      }).join("")}</tbody>
    </table></div>
    <div class="callout" style="margin-top:var(--s4)">${icon("lock")}<div><strong>Hard limits:</strong> shell access ${p.shell_access ? "enabled" : "disabled"} · network access ${p.network_access ? "enabled" : "disabled"}. Model-generated shell commands are never executed, and tool output is treated as untrusted input.</div></div>`;
  }

  let dirsHTML;
  if (state.dirsError && !d) dirsHTML = errorHTML(state.dirsError, { retry: "policy-reload" });
  else if (state.dirsLoading && !d) dirsHTML = skeletonPanel(3);
  else if (!d) dirsHTML = emptyHTML("folder", "No directory data", "The engine returned no approved directory list for this owner.");
  else {
    const rows = d.directories.map((dir) => `<tr>
      <td style="overflow-wrap:anywhere"><code>${esc(dir.path)}</code></td>
      <td>${esc(formatDate(dir.created_at))}</td>
      <td><button class="btn btn-sm btn-danger" type="button" data-action="remove-directory" data-id="${esc(dir.directory_id)}" ${state.busyDir === dir.directory_id ? "disabled" : ""}>${icon("trash", "icon-sm")}<span>${state.busyDir === dir.directory_id ? "Removing…" : "Remove"}</span></button></td>
    </tr>`).join("");
    dirsHTML = `${d.global_directories && d.global_directories.length ? `<p class="field-hint" style="margin-bottom:var(--s3)">Global tool directory: ${d.global_directories.map((x) => `<code>${esc(x)}</code>`).join(", ")}</p>` : ""}
      ${d.directories.length ? `<div class="table-wrap"><table class="data">
        <thead><tr><th>Approved directory</th><th>Approved at</th><th></th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>` : emptyHTML("folder", "No directories approved for this owner", "Add a directory to let file_metadata and document_reader read files inside it. Each addition needs your explicit approval.")}
      <div style="margin-top:var(--s4)"><button class="btn btn-accent btn-sm" type="button" data-action="add-directory">${icon("plus", "icon-sm")}<span>Approve a directory</span></button></div>`;
  }

  host.innerHTML = `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">GET/PUT /api/v1/tools/permissions · owner ${esc(owner())}</p><p class="panel-title">Tool permissions</p></div>
      <button class="btn btn-sm" type="button" data-action="policy-reload">${icon("refresh", "icon-sm")}<span>Reload policy</span></button>
    </div>
    ${permHTML}
    ${state.permsError && p ? `<div style="margin-top:var(--s3)">${errorHTML(state.permsError, { compact: true })}</div>` : ""}
  </div>
  <div class="panel" id="set-directories">
    <div class="panel-head">
      <div><p class="kicker">GET/POST/DELETE /api/v1/tools/directories · owner ${esc(owner())}</p><p class="panel-title">Approved directories</p></div>
      <span class="badge">${d ? esc(String(d.count ?? d.directories.length)) : "…"} approved</span>
    </div>
    ${dirsHTML}
    ${state.dirsError && d ? `<div style="margin-top:var(--s3)">${errorHTML(state.dirsError, { compact: true })}</div>` : ""}
  </div>`;
}

function render() {
  if (!section) return;
  const root = section.querySelector("#settings-root");
  if (!root) return;
  if (!root.querySelector("#set-connection")) {
    root.innerHTML = `<div id="set-connection"></div><div id="set-runtime"></div><div id="set-policy" class="stack-lg"></div>`;
  }
  renderConnection();
  renderRuntime();
  renderPolicy();
}

/* ---------- events ---------- */
function bind() {
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "refresh-settings") {
      render();
      await Promise.all([ctxRef.refreshGlobal(), loadPolicy()]);
      render();
    } else if (action === "toggle-token") {
      const input = section.querySelector("#set-token");
      if (!input) return;
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.setAttribute("aria-pressed", String(show));
      btn.querySelector("span").textContent = show ? "Hide" : "Show";
    } else if (action === "clear-token") {
      setToken("");
      const input = section.querySelector("#set-token");
      if (input) {
        input.value = "";
        input.dataset.dirty = "true";
      }
      toast("Token cleared", { tone: "ok", sub: "It will be removed when you save the connection." });
      renderConnection();
    } else if (action === "test-connection") {
      await testConnection(connectionValues());
    } else if (action === "refresh-runtime" || action === "refresh-global") {
      await ctxRef.refreshGlobal();
      renderRuntime();
    } else if (action === "policy-reload" || action === "tools-load") {
      await loadPolicy();
    } else if (action === "add-directory") openAddDirectory();
    else if (action === "remove-directory") {
      const dir = state.dirs && state.dirs.directories.find((x) => x.directory_id === btn.dataset.id);
      if (dir) await removeDirectory(dir);
    }
  });
  section.addEventListener("submit", (event) => {
    if (event.target.id !== "connection-form") return;
    event.preventDefault();
    saveConnection(connectionValues(), event.target);
  });
  section.addEventListener("input", (event) => {
    if (event.target.id === "set-token") event.target.dataset.dirty = "true";
  });
  section.addEventListener("change", async (event) => {
    const box = event.target.closest('[data-action="perm-toggle"]');
    if (!box) return;
    await togglePermission(box.dataset.tool, { [box.dataset.field]: box.checked });
  });
  window.addEventListener("mie:global", () => {
    if (section && !section.hidden) renderRuntime();
  });
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  bind();
  render();
  await loadPolicy();
  render();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  render();
  await loadPolicy();
  render();
}
