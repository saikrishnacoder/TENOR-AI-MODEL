import { api } from "../api.js";
import { getConfig, saveConfig, getToken, getTokenOverride, normalizeBase, normalizeOwner } from "../store.js";
import {
  esc, icon, errorHTML, emptyHTML, skeletonPanel, formatDate, formatDuration, formatNumber,
  toast, openModal, confirmAction, fieldError,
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
    kicker: "MIE Studio",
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
              await api(`/api/v1/tools/approvals/${encodeURIComponent(approvalId)}/decision`, {
                method: "POST", body: { owner_id: owner(), approve: true },
              });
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
function connectionValues(form) {
  const fields = form.elements;
  return {
    apiBase: normalizeBase(fields.apiBase.value),
    ownerId: normalizeOwner(fields.ownerId.value),
    token: fields.token.dataset.dirty ? fields.token.value.trim() : undefined,
  };
}

function feedback(message, error = false) {
  const result = section.querySelector("#connection-result");
  result.className = error ? "field-error" : "field-hint";
  result.textContent = message;
}

async function testConnection(form) {
  if (!form.reportValidity()) return;
  const button = form.querySelector('[data-action="test-connection"]');
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  const started = performance.now();
  const fields = form.querySelector("fieldset");
  try {
    const { apiBase, token } = connectionValues(form);
    const credential = getToken(token);
    fields.disabled = true;
    feedback("Checking the engine…");
    const response = await fetch(`${apiBase}/api/v1/system/health`, {
      headers: { Accept: "application/json", ...(credential && { Authorization: `Bearer ${credential}` }) },
      redirect: "error", signal: controller.signal,
    });
    if (response.status === 401) throw new Error("The engine requires a valid token.");
    if (!response.ok) throw new Error(`Connection failed (HTTP ${response.status}).`);
    const data = await response.json();
    if (!data?.version || !data?.status) throw new Error("The server did not return a valid engine status.");
    feedback(`Engine v${data.version} · ${data.status} · ${Math.round(performance.now() - started)} ms. Settings unchanged.`);
  } catch (err) {
    feedback(err.name === "AbortError" ? "The connection timed out." : err.message, true);
  } finally {
    clearTimeout(timer);
    fields.disabled = false;
    button.focus({ preventScroll: true });
  }
}

function saveConnection(form) {
  try {
    saveConfig(connectionValues(form));
    feedback("Connection saved.");
  } catch (err) {
    feedback(err.message, true);
  }
}

function renderConnection() {
  const cfg = getConfig();
  const override = getTokenOverride();
  const placeholder = override ? "Token saved in this tab" : getToken() ? "Using local server token" : "No token set";
  section.querySelector("#set-connection").innerHTML = `<form id="connection-form" class="panel">
    <div class="panel-head"><h3 class="panel-title">Connection</h3></div>
    <fieldset class="connection-fields form-grid">
      <div class="grid-2">
        <div class="field">
          <label for="set-owner">Owner ID</label>
          <input class="input" id="set-owner" name="ownerId" required maxlength="128" value="${esc(cfg.ownerId)}" autocomplete="off" spellcheck="false">
          <p class="field-hint">Switching owners reloads Studio and changes which records you see.</p>
        </div>
        <div class="field">
          <label for="set-api-base">API base URL</label>
          <input class="input" id="set-api-base" type="url" name="apiBase" value="${esc(cfg.apiBase)}" placeholder="${esc(window.location.origin)}" autocomplete="off" spellcheck="false">
          <p class="field-hint">Leave blank for this server, or enter a URL on the same origin.</p>
        </div>
      </div>
      <div class="field">
        <label for="set-token">Bearer token (optional)</label>
        <div class="chips token-field">
          <input class="input" id="set-token" name="token" type="password" placeholder="${placeholder}" autocomplete="off" spellcheck="false">
          <button class="btn" type="button" data-action="toggle-token" aria-pressed="false"><span>Show</span></button>
          <button class="btn" type="button" data-action="clear-token" ${override ? "" : "disabled"}>Clear token</button>
        </div>
        <p class="field-hint">A manual token stays in this tab. Test the connection before saving.</p>
      </div>
      <div class="chips">
        <button class="btn btn-primary" type="submit">${icon("check", "icon-sm")}<span>Save connection</span></button>
        <button class="btn" type="button" data-action="test-connection">${icon("activity", "icon-sm")}<span>Test connection</span></button>
      </div>
    </fieldset>
    <p id="connection-result" role="status"></p>
  </form>`;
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
        <p class="u-text-lg stat-value">${esc(health ? (health.status || "ok") : "unreachable")}</p>
        <p class="stat-sub">${health ? `${esc(health.app_name || "MIE API")} ${esc(health.version || "")}${health.uptime_seconds != null ? ` · up ${esc(formatDuration(health.uptime_seconds))}` : health.uptime != null ? ` · up ${esc(String(health.uptime))}` : ""}` : esc(errs.health ? errs.health.message || "GET /health failed" : "No /health response")}</p>
      </div>
      <div class="stat ${inf && inf.backend_available ? "accent" : "warn"}">
        <p class="stat-label">Inference backend</p>
        <p class="u-text-lg stat-value">${inf && inf.backend_available ? esc(inf.backend || inf.backend_name || "available") : "unavailable"}</p>
        <p class="stat-sub">${esc(inf ? (inf.reason || inf.backend_reason || (inf.loaded_model ? `loaded: ${inf.loaded_model.model_id || inf.loaded_model}` : "no model loaded")) : "GET /api/v1/inference/status failed")}</p>
      </div>
      <div class="stat">
        <p class="stat-label">Hardware snapshot</p>
        <p class="u-text-lg stat-value">${hw ? esc(String(hw.cpu?.logical_cores ?? "—")) + " threads" : "unavailable"}</p>
        <p class="stat-sub">${hw ? `${esc(formatNumber(hw.memory?.total_gb, 1))} GB RAM${hw.gpu && hw.gpu.available ? " · GPU detected" : " · CPU only"}` : "GET /api/v1/system/hardware failed"}</p>
      </div>
    </div>
    ${errCount ? `<div class="u-mt-4 callout warn">${icon("alert")}<div><strong>Some runtime endpoints failed.</strong><ul class="u-list-indent">${Object.entries(errs).map(([k, e]) => `<li><code>${esc(k)}</code>: ${esc(e.message || String(e))}</li>`).join("")}</ul></div></div>` : ""}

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
    <div class="u-mt-4 callout">${icon("lock")}<div><strong>Hard limits:</strong> shell access ${p.shell_access ? "enabled" : "disabled"} · network access ${p.network_access ? "enabled" : "disabled"}. Model-generated shell commands are never executed, and tool output is treated as untrusted input.</div></div>`;
  }

  let dirsHTML;
  if (state.dirsError && !d) dirsHTML = errorHTML(state.dirsError, { retry: "policy-reload" });
  else if (state.dirsLoading && !d) dirsHTML = skeletonPanel(3);
  else if (!d) dirsHTML = emptyHTML("folder", "No directory data", "The engine returned no approved directory list for this owner.");
  else {
    const rows = d.directories.map((dir) => `<tr>
      <td class="u-break-anywhere"><code>${esc(dir.path)}</code></td>
      <td>${esc(formatDate(dir.created_at))}</td>
      <td><button class="btn btn-sm btn-danger" type="button" data-action="remove-directory" data-id="${esc(dir.directory_id)}" ${state.busyDir === dir.directory_id ? "disabled" : ""}>${icon("trash", "icon-sm")}<span>${state.busyDir === dir.directory_id ? "Removing…" : "Remove"}</span></button></td>
    </tr>`).join("");
    dirsHTML = `${d.global_directories && d.global_directories.length ? `<p class="u-mb-3 field-hint">Global tool directory: ${d.global_directories.map((x) => `<code>${esc(x)}</code>`).join(", ")}</p>` : ""}
      ${d.directories.length ? `<div class="table-wrap"><table class="data">
        <thead><tr><th>Approved directory</th><th>Approved at</th><th></th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>` : emptyHTML("folder", "No directories approved for this owner", "Add a directory to let file_metadata and document_reader read files inside it. Each addition needs your explicit approval.")}
      <div class="u-mt-4"><button class="btn btn-accent btn-sm" type="button" data-action="add-directory">${icon("plus", "icon-sm")}<span>Approve a directory</span></button></div>`;
  }

  host.innerHTML = `<div class="panel">
    <div class="panel-head">
      <div><p class="panel-title">Tool permissions</p></div>
      <button class="btn btn-sm" type="button" data-action="policy-reload">${icon("refresh", "icon-sm")}<span>Reload policy</span></button>
    </div>
    ${permHTML}
    ${state.permsError && p ? `<div class="u-mt-3">${errorHTML(state.permsError, { compact: true })}</div>` : ""}
  </div>
  <div class="panel" id="set-directories">
    <div class="panel-head">
      <div><p class="panel-title">Approved directories</p></div>
      <span class="badge">${d ? esc(String(d.count ?? d.directories.length)) : "…"} approved</span>
    </div>
    ${dirsHTML}
    ${state.dirsError && d ? `<div class="u-mt-3">${errorHTML(state.dirsError, { compact: true })}</div>` : ""}
  </div>`;
}

function render() {
  if (!section) return;
  const root = section.querySelector("#settings-root");
  if (!root) return;
  if (!root.querySelector("#set-connection")) {
    root.innerHTML = `<div id="set-connection"></div><div id="set-runtime"></div><div id="set-policy" class="stack-lg"></div>`;
    renderConnection();
  }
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
      const input = section.querySelector("#set-token");
      if (input) {
        input.value = "";
        input.dataset.dirty = "true";
      }
      input.placeholder = getToken("") ? "Use local server token" : "No token set";
      btn.disabled = true;
      feedback("Save to remove the manual token from this tab.");
    } else if (action === "test-connection") {
      await testConnection(btn.form);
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
    saveConnection(event.target);
  });
  section.addEventListener("input", (event) => {
    if (event.target.form?.id !== "connection-form") return;
    feedback("");
    if (event.target.id === "set-token") {
      event.target.dataset.dirty = "true";
      section.querySelector('[data-action="clear-token"]').disabled = !event.target.value;
    }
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
