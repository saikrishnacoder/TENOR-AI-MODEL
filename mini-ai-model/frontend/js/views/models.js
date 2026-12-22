import { api } from "../api.js";
import {
  esc, icon, pill, errorHTML, emptyHTML, skeletonPanel, skeletonCards, formatBytes, formatNumber, formatDate,
  titleCase, toast, confirmAction, openModal, setBusy,
} from "../ui.js";

const state = {
  models: null,
  storage: null,
  loading: true,
  error: null,
  storageError: null,
  pollTimer: null,
  discovery: null,
};

let section;
let ctxRef;

function anyDownloading() {
  return Boolean(state.models && state.models.models && state.models.models.some((m) => m.state === "downloading"));
}

function renderStorage() {
  if (state.storageError && !state.storage) {
    return errorHTML(state.storageError, { retry: "models-load", compact: true });
  }
  if (!state.storage) return skeletonCards(3);
  const s = state.storage;
  return `<div class="grid-4">
    <div class="stat">
      <p class="stat-label">Model directory</p>
      <p class="stat-value" style="font-size:var(--fs-sm);overflow-wrap:anywhere">${esc(s.model_dir || "—")}</p>
      <p class="stat-sub">${s.exists ? "folder exists" : "folder missing — it is created on first download"}</p>
    </div>
    <div class="stat">
      <p class="stat-label">Tracked weights</p>
      <p class="stat-value">${esc(formatBytes(s.total_bytes))}</p>
      <p class="stat-sub">${esc(formatBytes(s.partial_bytes || 0))} partial · ${esc(String(s.untracked_files || 0))} untracked file(s)</p>
    </div>
    <div class="stat">
      <p class="stat-label">Disk free</p>
      <p class="stat-value">${s.free_gb === null || s.free_gb === undefined ? "—" : `${esc(formatNumber(s.free_gb, 1))} GB`}</p>
      <p class="stat-sub">of ${s.total_gb === null || s.total_gb === undefined ? "—" : `${esc(formatNumber(s.total_gb, 1))} GB`} total</p>
    </div>
    <div class="stat ${s.over_quota ? "danger" : ""}">
      <p class="stat-label">Storage quota</p>
      <p class="stat-value">${s.quota_gb === null || s.quota_gb === undefined ? "No limit" : `${esc(formatNumber(s.quota_gb, 1))} GB`}</p>
      <p class="stat-sub">${s.over_quota ? "over quota" : s.quota_gb === null || s.quota_gb === undefined ? "MIE_MODEL_QUOTA_GB not set" : "within quota"}</p>
    </div>
  </div>`;
}

function renderModelRow(m) {
  const busy = ["loading", "unloading"].includes(m.state);
  const downloading = m.state === "downloading";
  const canDownload = !m.installed && m.download_available;
  const actions = [];
  if (m.installed) {
    if (m.state === "ready") actions.push(`<button class="btn btn-sm" type="button" data-action="unload" data-id="${esc(m.model_id)}">Unload</button>`);
    else actions.push(`<button class="btn btn-sm btn-primary" type="button" data-action="load" data-id="${esc(m.model_id)}" ${busy || downloading ? "disabled" : ""}>${busy ? "Working…" : m.update_available ? "Load new version" : "Load"}</button>`);
    actions.push(`<button class="btn btn-sm" type="button" data-action="verify" data-id="${esc(m.model_id)}" ${busy || downloading ? "disabled" : ""}>Verify</button>`);
    actions.push(`<button class="btn btn-sm" type="button" data-action="config" data-id="${esc(m.model_id)}">Config</button>`);
    actions.push(`<button class="btn btn-sm btn-danger" type="button" data-action="delete" data-id="${esc(m.model_id)}" ${busy || downloading ? "disabled" : ""}>Delete</button>`);
  } else if (downloading) {
    actions.push(`<button class="btn btn-sm btn-danger" type="button" data-action="cancel-download" data-id="${esc(m.model_id)}">Cancel download</button>`);
  } else if (canDownload) {
    actions.push(`<button class="btn btn-sm btn-primary" type="button" data-action="download" data-id="${esc(m.model_id)}">${icon("download", "icon-sm")}<span>Download</span></button>`);
  } else {
    actions.push(`<span class="badge" title="This catalogue entry has no automatic download source. Place the GGUF file in the model folder and scan.">manual install only</span>`);
  }
  const progress = downloading
    ? `<div style="margin-top:var(--s2)">
        <div class="progress" role="img" aria-label="Download progress ${esc(m.model_id)}: ${formatNumber(m.percent || 0, 1)} percent"><div class="progress-bar" style="width:${Math.max(0, Math.min(100, Number(m.percent) || 0))}%"></div></div>
        <div class="progress-label"><span>${esc(formatBytes(m.bytes_downloaded || 0))} / ${esc(formatBytes(m.total_bytes || m.size_bytes))}</span><span>${esc(formatNumber(m.percent || 0, 1))}%</span></div>
      </div>`
    : "";
  return `<tr>
    <td>
      <div class="mono" style="color:var(--heading);font-size:var(--fs-md)">${esc(m.display_name || m.model_id)}</div>
      <div class="chips" style="margin-top:6px">
        <span class="chip">${esc(m.model_id)}</span>
        ${m.recommended ? `<span class="chip chip-accent">recommended</span>` : ""}
        ${m.update_available ? `<span class="badge badge-warn">update available</span>` : ""}
      </div>
      ${m.notes ? `<p class="hint" style="margin-top:6px;max-width:52ch">${esc(m.notes)}</p>` : ""}
    </td>
    <td>${pill(m.state)}${m.detail ? `<div class="hint" style="margin-top:4px">${esc(m.detail)}</div>` : ""}${m.error_message ? `<div class="field-error" style="margin-top:4px">${esc(m.error_message)}</div>` : ""}${progress}</td>
    <td class="num">${esc(formatBytes(m.installed ? m.size_bytes : m.total_bytes || m.size_bytes))}<div class="hint">${m.params_b !== undefined ? `${esc(String(m.params_b))}B` : ""}${m.quantization ? ` · ${esc(m.quantization)}` : ""}</div></td>
    <td class="num">${m.context_length ? `${esc(Number(m.context_length).toLocaleString())}` : "—"}<div class="hint">tokens</div></td>
    <td>
      <div class="mono" style="font-size:var(--fs-xs)">${esc(m.installed_version || "not installed")}${m.version && m.version !== m.installed_version ? ` → ${esc(m.version)}` : ""}</div>
      <div style="margin-top:4px">${m.licence_spdx ? `<span class="chip">${esc(m.licence_spdx)}</span>` : `<span class="chip">licence unspecified</span>`}</div>
      ${m.source_url ? `<a class="hint" href="${esc(m.source_url)}" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin-top:4px">Source ↗</a>` : ""}
    </td>
    <td><div class="row-actions" style="flex-wrap:wrap;max-width:280px">${actions.join("")}</div></td>
  </tr>`;
}

function renderModels() {
  if (state.loading && !state.models) return skeletonPanel(6);
  if (state.error && !state.models) {
    return errorHTML(state.error, { retry: "models-load", retryLabel: "Reload registry" });
  }
  const data = state.models;
  const list = data && Array.isArray(data.models) ? data.models : [];
  if (!list.length) {
    return emptyHTML("box", "The registry is empty", "No model entries were returned by GET /api/v1/models.", `<button class="btn btn-sm btn-primary" type="button" data-action="discover">Scan model folder</button>`);
  }
  return `<div class="panel">
    <div class="panel-head">
      <div>
        <p class="kicker">GET /api/v1/models · ${esc(String(list.length))} entries</p>
        <p class="panel-title">Registry</p>
      </div>
      <div class="chips">
        <span class="badge badge-accent">loaded: ${esc(data.loaded_model || "none")}</span>
        ${anyDownloading() ? `<span class="badge badge-info">polling downloads</span>` : ""}
      </div>
    </div>
    <div class="table-wrap">
      <table class="data">
        <thead><tr><th>Model</th><th>Lifecycle</th><th class="num">Size</th><th class="num">Context</th><th>Version &amp; licence</th><th>Actions</th></tr></thead>
        <tbody>${list.map(renderModelRow).join("")}</tbody>
      </table>
    </div>
  </div>`;
}

function renderDiscovery() {
  const d = state.discovery;
  if (!d) return "";
  const files = Array.isArray(d.files) ? d.files : [];
  const missing = Array.isArray(d.missing) ? d.missing : [];
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">POST /api/v1/models/discover</p><p class="panel-title">Folder scan result</p></div>
      <button class="btn btn-sm btn-quiet" type="button" data-action="dismiss-discovery">Dismiss</button>
    </div>
    <div class="grid-4">
      <div class="stat"><p class="stat-label">Found</p><p class="stat-value">${esc(String(d.found ?? 0))}</p></div>
      <div class="stat"><p class="stat-label">Tracked</p><p class="stat-value">${esc(String(d.tracked ?? 0))}</p></div>
      <div class="stat"><p class="stat-label">Untracked</p><p class="stat-value">${esc(String(d.untracked ?? 0))}</p></div>
      <div class="stat"><p class="stat-label">Missing</p><p class="stat-value">${esc(String(missing.length))}</p></div>
    </div>
    <p class="hint" style="margin-top:var(--s3)">Scanned <code>${esc(d.model_dir || "")}</code></p>
    ${files.length ? `<div class="table-wrap" style="margin-top:var(--s3)"><table class="data"><thead><tr><th>File</th><th class="num">Size</th><th>Status</th></tr></thead><tbody>${files.map((f) => `<tr><td class="mono">${esc(f.path)}</td><td class="num">${esc(formatBytes(f.size_bytes))}</td><td>${f.tracked ? pill("ok", f.model_id || "tracked") : `<span class="badge badge-warn">untracked</span>`}</td></tr>`).join("")}</tbody></table></div>` : ""}
    ${missing.length ? `<div class="callout warn" style="margin-top:var(--s3)">${icon("alert")}<div><strong>Tracked files missing on disk:</strong> ${esc(missing.map((x) => (typeof x === "string" ? x : x.model_id || JSON.stringify(x))).join(", "))}</div></div>` : ""}
  </div>`;
}

function render() {
  section.querySelector("#models-root").innerHTML = `
    ${state.error && state.models ? errorHTML(state.error, { retry: "models-load", compact: true }) : ""}
    ${renderStorage()}
    ${renderModels()}
    ${renderDiscovery()}
  `;
}

function schedulePoll() {
  clearTimeout(state.pollTimer);
  if (anyDownloading()) {
    state.pollTimer = setTimeout(async () => {
      if (section.hidden) return;
      await loadModelsOnly();
      if (anyDownloading()) schedulePoll();
    }, 1500);
  }
}

async function loadModelsOnly() {
  try {
    const data = await api("/api/v1/models");
    state.models = data;
    state.error = null;
  } catch (err) {
    state.error = err;
  }
  if (!section.hidden) render();
}

async function load() {
  if (!state.models) {
    state.loading = true;
    render();
  }
  const [modelsRes, storageRes] = await Promise.allSettled([api("/api/v1/models"), api("/api/v1/models/storage")]);
  if (modelsRes.status === "fulfilled") {
    state.models = modelsRes.value;
    state.error = null;
  } else {
    state.error = modelsRes.reason;
  }
  if (storageRes.status === "fulfilled") {
    state.storage = storageRes.value;
    state.storageError = null;
  } else {
    state.storageError = storageRes.reason;
  }
  state.loading = false;
  render();
  schedulePoll();
  ctxRef.refreshGlobal({ quiet: true });
}

async function modelAction(button, action) {
  const id = button.dataset.id;
  const enc = encodeURIComponent(id);
  if (action === "load" || action === "unload") {
    setBusy(button, true, action === "load" ? "Loading…" : "Unloading…");
    try {
      const result = await api(`/api/v1/models/${enc}/${action}`, { method: "POST", body: {} });
      toast(action === "load" ? "Model loaded" : "Model unloaded", { tone: "ok", sub: `${id} · ${result.state || result.loaded}` });
    } catch (err) {
      toast(`Could not ${action} ${id}`, { tone: "error", sub: err.message });
    }
    await load();
    return;
  }
  if (action === "verify") {
    setBusy(button, true, "Verifying…");
    try {
      const result = await api(`/api/v1/models/${enc}/verify`, { method: "POST", body: {} });
      const tone = result.matched === false ? "error" : result.matched === null ? "warn" : "ok";
      toast(result.matched === true ? "Checksum matched" : result.matched === false ? "Checksum mismatch" : "File hashed", {
        tone, sub: result.detail || `sha256 ${String(result.sha256 || "").slice(0, 16)}…`,
      });
    } catch (err) {
      toast("Verification failed", { tone: "error", sub: err.message });
    }
    await load();
    return;
  }
  if (action === "download") {
    setBusy(button, true, "Starting…");
    try {
      await api(`/api/v1/models/${enc}/download`, { method: "POST" });
      toast("Download started", { tone: "ok", sub: `${id} · progress is polled from the registry` });
    } catch (err) {
      toast("Download could not start", { tone: "error", sub: err.message });
    }
    await load();
    return;
  }
  if (action === "cancel-download") {
    setBusy(button, true, "Cancelling…");
    try {
      await api(`/api/v1/models/${enc}/download`, { method: "DELETE" });
      toast("Download cancelled", { tone: "ok", sub: id });
    } catch (err) {
      toast("Could not cancel download", { tone: "error", sub: err.message });
    }
    await load();
    return;
  }
  if (action === "delete") {
    const target = state.models?.models?.find((m) => m.model_id === id);
    const ok = await confirmAction({
      title: "Delete local weights?",
      message: `This removes ${target?.display_name || id} from the model folder and registry. You will need to download or copy the file again to use it.`,
      confirmLabel: "Delete model",
    });
    if (!ok) return;
    try {
      const result = await api(`/api/v1/models/${enc}`, { method: "DELETE" });
      toast("Model deleted", { tone: "ok", sub: `${formatBytes(result.removed_bytes)} removed · state ${result.state}` });
    } catch (err) {
      toast("Could not delete model", { tone: "error", sub: err.message });
    }
    await load();
  }
}

async function openConfig(id) {
  let config;
  try {
    config = await api(`/api/v1/models/${encodeURIComponent(id)}/config`);
  } catch (err) {
    toast("Could not read model configuration", { tone: "error", sub: err.message });
    return;
  }
  openModal({
    title: `Configure ${id}`,
    kicker: "GET / PUT /api/v1/models/{model_id}/config",
    submitLabel: "Save configuration",
    bodyHTML: `<div class="form-row">
        <div class="field"><label for="mc-ctx">Context length</label><input class="input" id="mc-ctx" name="context_length" type="number" min="128" step="128" value="${esc(config.context_length ?? 4096)}" /></div>
        <div class="field"><label for="mc-threads">Threads</label><input class="input" id="mc-threads" name="threads" type="number" min="1" max="256" step="1" value="${esc(config.threads ?? 4)}" /></div>
      </div>
      <div class="form-row">
        <div class="field"><label for="mc-gpu">GPU layers (-1 = all)</label><input class="input" id="mc-gpu" name="gpu_layers" type="number" min="-1" step="1" value="${esc(config.gpu_layers ?? -1)}" /></div>
        <div class="field"><label for="mc-device">Device</label><select class="select" id="mc-device" name="device">${["auto", "cpu", "cuda"].map((d) => `<option value="${d}" ${config.device === d ? "selected" : ""}>${d}</option>`).join("")}</select></div>
      </div>
      <div class="form-row">
        <div class="field"><label for="mc-temp">Default temperature</label><input class="input" id="mc-temp" name="temperature" type="number" min="0" max="2" step="0.05" value="${esc(config.temperature ?? 0.7)}" /></div>
        <div class="field"><label for="mc-topp">Default top-p</label><input class="input" id="mc-topp" name="top_p" type="number" min="0.01" max="1" step="0.01" value="${esc(config.top_p ?? 0.95)}" /></div>
      </div>
      <p class="field-hint">Saved on the server for this model. The new runtime values apply the next time the model is loaded.</p>`,
    async onSubmit(fd) {
      const payload = {
        context_length: Number(fd.get("context_length")),
        threads: Number(fd.get("threads")),
        gpu_layers: Number(fd.get("gpu_layers")),
        temperature: Number(fd.get("temperature")),
        top_p: Number(fd.get("top_p")),
        device: fd.get("device"),
      };
      if (!Number.isFinite(payload.context_length) || payload.context_length < 128) return "Context length must be at least 128 tokens.";
      if (!Number.isFinite(payload.threads) || payload.threads < 1) return "Threads must be at least 1.";
      if (!Number.isFinite(payload.gpu_layers) || payload.gpu_layers < -1) return "GPU layers must be -1 or a non-negative number.";
      await api(`/api/v1/models/${encodeURIComponent(id)}/config`, { method: "PUT", body: payload });
      toast("Model configuration saved", { tone: "ok", sub: id });
      return true;
    },
  });
}

async function discover() {
  const btn = section.querySelector('[data-action="discover"]');
  if (btn) setBusy(btn, true, "Scanning…");
  try {
    const result = await api("/api/v1/models/discover", { method: "POST" });
    state.discovery = result;
    toast("Folder scan finished", { tone: "ok", sub: `found ${result.found}, tracked ${result.tracked}, untracked ${result.untracked}` });
    await load();
  } catch (err) {
    toast("Discovery failed", { tone: "error", sub: err.message });
  } finally {
    if (btn) setBusy(btn, false);
  }
}

function bind() {
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || "models-load";
    if (action === "models-load") await load();
    else if (action === "discover") await discover();
    else if (action === "dismiss-discovery") {
      state.discovery = null;
      render();
    } else if (action === "config") await openConfig(btn.dataset.id);
    else if (["load", "unload", "verify", "download", "cancel-download", "delete"].includes(action)) await modelAction(btn, action);
  });
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  bind();
  window.addEventListener("mie:global", () => {
    if (!section || section.hidden || anyDownloading()) return;
    // Keep the header readout in sync without discarding local discovery results.
  });
  await load();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  await load();
}
