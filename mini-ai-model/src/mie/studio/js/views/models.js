import { api } from "../api.js";
import {
  esc, icon, pill, errorHTML, emptyHTML, skeletonPanel, skeletonCards, formatBytes, formatNumber,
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
  revision: 0,
  pending: false,
};

let section;
let ctxRef;

function anyDownloading() {
  return state.models?.models.some((m) => m.state === "downloading");
}

// Registry state describes the files. Only the runtime can confirm inference readiness.
export function runtimeSnapshot(g, registry = g.models) {
  const { runtime, inference } = g;
  const loaded = registry ? registry.loaded_model : (runtime ?? inference)?.loaded_model;
  const current = registry?.models.find((m) => m.model_id === loaded);
  const available = (runtime?.backend_available ?? inference?.backend_available) === true
    && inference?.backend_available !== false;
  const ready = Boolean(available && loaded && runtime?.inference_ready
    && runtime.loaded_model === loaded && (!inference || inference.loaded_model === loaded)
    && (!registry || current?.state === "ready"));
  const transition = registry?.models.find((m) => ["loading", "unloading"].includes(m.state));
  return { loaded, current, available, ready, transition };
}

export function loadControl(m, snapshot) {
  const { loaded, available, transition } = snapshot;
  if (["loading", "unloading"].includes(m.state)) return `<span role="status">${esc(titleCase(m.state))}…</span>`;
  const unload = m.state === "ready" && loaded === m.model_id;
  if (!unload && (!m.installed || !["installed", "error"].includes(m.state))) return "";
  const action = unload ? "unload" : "load";
  const label = unload ? "Unload" : m.state === "error" ? "Retry load" : "Load";
  const reason = transition ? "Wait for the current model operation to finish."
    : !unload && loaded ? "Unload the active model first."
    : !unload && !available ? "The inference backend is unavailable." : "";
  return `<button class="btn btn-sm ${unload ? "" : "btn-primary"}" type="button" data-action="${action}" data-id="${esc(m.model_id)}" aria-label="${label} ${esc(m.display_name || m.model_id)}" ${reason ? `disabled title="${reason}"` : ""}>${label}</button>`;
}

export async function changeLoadedModel(id, action, ctx) {
  try {
    const result = await api(`/api/v1/models/${encodeURIComponent(id)}/${action}`, { method: "POST" });
    await ctx.refreshGlobal({ quiet: true });
    const snapshot = runtimeSnapshot(ctx.global);
    if (action === "unload") {
      toast("Model unloaded", { tone: "ok", sub: id });
    } else if (snapshot.ready && snapshot.loaded === id) {
      toast("Model ready", { tone: "ok", sub: `${id} · ${result.loader}` });
    } else {
      toast("Inference readiness unconfirmed", { tone: "warn", sub: ctx.global.runtime?.runtime_error || "Refresh the runtime to check the model." });
    }
  } catch (err) {
    toast(`Could not ${action} ${id}`, { tone: "error", sub: err.message });
    await ctx.refreshGlobal({ quiet: true });
  }
}

function renderStorage() {
  if (state.storageError) {
    return errorHTML(state.storageError, { retry: "models-load", compact: true });
  }
  if (!state.storage) return skeletonCards(3);
  const s = state.storage;
  return `<div class="grid-4">
    <div class="stat">
      <p class="stat-label">Model directory</p>
      <p class="u-break-anywhere u-text-sm stat-value">${esc(s.model_dir || "—")}</p>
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
      <p class="stat-sub">${s.over_quota ? "Over quota" : s.quota_gb == null ? "Limited by available disk space" : "Within quota"}</p>
    </div>
  </div>`;
}

function renderModel(m, snapshot) {
  const id = esc(m.model_id);
  const downloading = m.state === "downloading";
  const busy = ["loading", "unloading"].includes(m.state);
  const active = snapshot.loaded === m.model_id;
  const usage = state.storage?.models.find((item) => item.model_id === m.model_id);
  const actions = [];
  if (downloading) {
    actions.push(`<button class="btn btn-sm btn-danger" type="button" data-action="cancel-download" data-id="${id}">Cancel download</button>`);
  } else {
    if (active && snapshot.ready) actions.push(`<a class="btn btn-sm btn-primary" href="#/playground">${icon("terminal", "icon-sm")} Open playground</a>`);
    actions.push(loadControl(m, snapshot));
    if (!busy && !active && m.state !== "ready" && m.download_available && (!m.installed || m.update_available || m.state === "error" || m.state === "not_installed")) {
      const label = usage?.partial_bytes ? "Resume download" : m.update_available ? "Download update" : m.installed ? "Reinstall" : "Download";
      actions.push(`<button class="btn btn-sm ${m.installed ? "" : "btn-primary"}" type="button" data-action="download" data-id="${id}">${icon("download", "icon-sm")} ${label}</button>`);
    }
    if (!busy && m.installed) {
      if (m.state !== "not_installed") actions.push(`<button class="btn btn-sm" type="button" data-action="verify" data-id="${id}">Verify</button>`);
      actions.push(`<button class="btn btn-sm" type="button" data-action="config" data-id="${id}">Configure</button>`);
      if (!active && m.state !== "ready") actions.push(`<button class="btn btn-sm btn-danger" type="button" data-action="delete" data-id="${id}">Delete</button>`);
    }
    if (!m.installed && !m.download_available) actions.push(`<span class="hint">No verified download source in the catalog.</span>`);
  }

  const percent = Math.min(100, Math.max(0, Number(m.percent) || 0));
  const progress = downloading
    ? `<div>
        <progress class="progress" max="100" value="${percent}" aria-label="Download ${id}"></progress>
        <div class="progress-label"><span>${formatBytes(m.bytes_downloaded)} / ${formatBytes(m.total_bytes || m.size_bytes)}</span><span>${formatNumber(percent, 1)}%</span></div>
      </div>`
    : "";
  const error = m.error_message || (m.state === "error" ? m.detail : "");
  const source = /^https?:\/\//i.test(m.source_url) ? `<a href="${esc(m.source_url)}" target="_blank" rel="noopener noreferrer">Source ↗</a>` : "";
  const terms = /^https:\/\//i.test(m.licence_url)
    ? `<a href="${esc(m.licence_url)}" target="_blank" rel="noopener noreferrer">${esc(m.licence_spdx)} licence ↗</a>`
    : esc(m.licence_spdx || "Licence unspecified");
  return `<article class="panel model-card">
    <div class="panel-head">
      <div>
        <h4 class="panel-title">${esc(m.display_name || m.model_id)}</h4>
        <p class="hint">${formatBytes(m.size_bytes)} · ${esc(m.quantization)} · ${formatNumber(m.context_length, 0)} tokens max</p>
        <p class="hint">${terms} ${source}</p>
      </div>
      ${m.state === "ready" && !(active && snapshot.ready) ? pill("pending", "Check runtime") : pill(m.state)}
    </div>
    <div class="stack-lg">
      ${progress}
      ${error ? `<p class="field-error">${esc(error)}</p>` : ""}
      ${m.update_available ? `<p class="hint">${active ? "Unload to update" : "Update available"} · ${esc(m.installed_version)} → ${esc(m.version)}</p>` : ""}
      <div class="chips model-actions">${actions.join("")}</div>
      <details data-model-details="${id}">
        <summary class="hint">Model details${m.recommended ? " · Recommended" : ""}</summary>
        <p class="hint">${id} · ${esc(m.installed_version || m.version)}</p>
        ${m.notes ? `<p class="hint">${esc(m.notes)}</p>` : ""}
        ${m.detail && !error ? `<p class="hint">${esc(m.detail)}</p>` : ""}
      </details>
    </div>
  </article>`;
}

function renderModels() {
  if (state.loading && !state.models) return skeletonPanel(6);
  if (state.error) return errorHTML(state.error, { retry: "models-load", retryLabel: "Reload models" });
  const list = state.models?.models || [];
  if (!list.length) {
    return emptyHTML("box", "No models in the catalog", "Scan the model folder to inspect which files are present.");
  }
  const snapshot = runtimeSnapshot(ctxRef.global, state.models);
  const { runtime, inference, errors } = ctxRef.global;
  const { current, loaded, ready, available } = snapshot;
  const installed = list.filter((m) => m.installed).length;
  const notice = !available ? runtime?.backend_reason || inference?.backend_reason || errors.runtime?.message || "The inference backend is unavailable."
    : loaded && !ready ? runtime?.runtime_error || errors.runtime?.message || "The model is loaded, but inference readiness is unconfirmed."
    : loaded && installed > 1 ? "Unload the active model before loading another."
    : "";
  return `<section aria-label="Model catalog">
    <div class="panel-head">
      <div>
        <h3>Model catalog</h3>
        <p class="hint">${installed} of ${list.length} installed${loaded ? ` · Active model · ${esc(current?.display_name || loaded)}` : ""}</p>
      </div>
      ${anyDownloading() ? pill("downloading", "Download in progress") : ""}
    </div>
    ${notice ? `<div class="u-mb-4 callout ${ready ? "" : "warn"}">${icon(ready ? "info" : "alert")}<div>${esc(notice)}</div></div>` : ""}
    <div class="grid-2 model-library">${list.map((m) => renderModel(m, snapshot)).join("")}</div>
  </section>`;
}

function renderDiscovery() {
  const d = state.discovery;
  if (!d) return "";
  const files = Array.isArray(d.files) ? d.files : [];
  const missing = Array.isArray(d.missing) ? d.missing : [];
  return `<div class="panel">
    <div class="panel-head">
      <h3 class="panel-title">Folder scan result</h3>
      <button class="btn btn-sm btn-quiet" type="button" data-action="dismiss-discovery">Dismiss</button>
    </div>
    <div class="grid-4">
      <div class="stat"><p class="stat-label">Found</p><p class="stat-value">${esc(String(d.found ?? 0))}</p></div>
      <div class="stat"><p class="stat-label">Tracked</p><p class="stat-value">${esc(String(d.tracked ?? 0))}</p></div>
      <div class="stat"><p class="stat-label">Untracked</p><p class="stat-value">${esc(String(d.untracked ?? 0))}</p></div>
      <div class="stat"><p class="stat-label">Missing</p><p class="stat-value">${esc(String(missing.length))}</p></div>
    </div>
    <p class="u-mt-3 hint">Scanned <code>${esc(d.model_dir || "")}</code></p>
    ${files.length ? `<div class="u-mt-3 table-wrap"><table class="data"><thead><tr><th>File</th><th class="num">Size</th><th>Status</th></tr></thead><tbody>${files.map((f) => `<tr><td class="mono">${esc(f.path)}</td><td class="num">${esc(formatBytes(f.size_bytes))}</td><td>${f.tracked ? pill("ok", f.model_id || "tracked") : `<span class="badge badge-warn">untracked</span>`}</td></tr>`).join("")}</tbody></table></div>` : ""}
    ${missing.length ? `<div class="u-mt-3 callout warn">${icon("alert")}<div><strong>Missing tracked files</strong> · ${esc(missing.join(", "))}</div></div>` : ""}
  </div>`;
}

function render() {
  const host = section.querySelector("#models-root");
  const expanded = new Set([...host.querySelectorAll("details[open]")].map((item) => item.dataset.modelDetails));
  const focused = host.contains(document.activeElement) ? document.activeElement : null;
  host.innerHTML = `${renderStorage()}${renderDiscovery()}${renderModels()}`;
  for (const item of host.querySelectorAll("details")) {
    item.open = expanded.has(item.dataset.modelDetails);
  }
  if (focused) {
    const target = [...host.querySelectorAll("button, summary, a")].find((item) =>
      item.tagName === focused.tagName && item.dataset.action === focused.dataset.action
      && item.dataset.id === focused.dataset.id && item.getAttribute("href") === focused.getAttribute("href")
      && item.closest("details")?.dataset.modelDetails === focused.closest("details")?.dataset.modelDetails);
    target?.focus({ preventScroll: true });
  }
}

function schedulePoll() {
  clearTimeout(state.pollTimer);
  if (section.hidden || state.pending || state.error || !state.models) return;
  const changing = state.models.models.some((m) => ["loading", "unloading"].includes(m.state));
  if (!changing && !anyDownloading()) return;
  state.pollTimer = setTimeout(() => {
    if (!section.hidden) load({ progressOnly: !changing });
  }, 1500);
}

async function load({ progressOnly = false } = {}) {
  const revision = ++state.revision;
  clearTimeout(state.pollTimer);
  if (!state.models) {
    state.loading = true;
    render();
  }
  try {
    if (progressOnly) {
      // Downloads can be long. Refresh only the registry until a transfer finishes.
      const data = await api("/api/v1/models");
      if (revision !== state.revision) return;
      const finished = state.models.models.some((old) => old.state === "downloading"
        && !data.models.some((m) => m.model_id === old.model_id && m.state === "downloading"));
      state.models = data;
      state.error = null;
      if (finished) await loadStorage(revision);
    } else {
      await Promise.all([ctxRef.refreshGlobal({ quiet: true }), loadStorage(revision)]);
      if (revision !== state.revision) return;
      state.models = ctxRef.global.models;
      state.error = ctxRef.global.errors.models;
    }
  } catch (err) {
    if (revision === state.revision) state.error = err;
  } finally {
    if (revision === state.revision) {
      state.loading = false;
      if (!section.hidden) render();
      schedulePoll();
    }
  }
}

async function loadStorage(revision) {
  try {
    const storage = await api("/api/v1/models/storage");
    if (revision !== state.revision) return;
    state.storage = storage;
    state.storageError = null;
  } catch (err) {
    if (revision !== state.revision) return;
    state.storage = null;
    state.storageError = err;
  }
}

async function modelAction(button, action) {
  const id = button.dataset.id;
  const enc = encodeURIComponent(id);
  if (action === "delete") {
    const target = state.models?.models.find((m) => m.model_id === id);
    const ok = await confirmAction({
      title: "Delete local model?",
      message: `This removes the local files and saved settings for ${target?.display_name || id}. You will need to install the model again to use it.`,
      confirmLabel: "Delete model",
    });
    if (!ok) return;
  }
  const labels = {
    load: "Loading…", unload: "Unloading…", verify: "Verifying…", download: "Starting…",
    "cancel-download": "Cancelling…", delete: "Deleting…",
  };
  setBusy(button, true, labels[action]);
  if (action === "load" || action === "unload") {
    await changeLoadedModel(id, action, ctxRef);
    state.models = ctxRef.global.models;
    state.error = ctxRef.global.errors.models;
    render();
    return;
  }
  try {
    if (action === "verify") {
      const result = await api(`/api/v1/models/${enc}/verify`, { method: "POST" });
      const tone = result.matched === false ? "error" : result.matched === null ? "warn" : "ok";
      toast(result.matched === true ? "Checksum matched" : result.matched === false ? "Verification failed" : "File hashed", {
        tone, sub: result.detail,
      });
    } else if (action === "delete") {
      const result = await api(`/api/v1/models/${enc}`, { method: "DELETE" });
      toast("Model deleted", { tone: "ok", sub: `${formatBytes(result.removed_bytes)} removed` });
    } else {
      const cancel = action === "cancel-download";
      const result = await api(`/api/v1/models/${enc}/download`, { method: cancel ? "DELETE" : "POST" });
      if (result.state === "error") toast("Download failed", { tone: "error", sub: result.error || id });
      else if (result.state === "installed") toast("Download complete", { tone: "ok", sub: id });
      else if (cancel && result.state === "downloading") toast("Cancellation requested", { sub: id });
      else toast(cancel ? "Download cancelled" : "Download started", { tone: "ok", sub: id });
    }
  } catch (err) {
    toast(`Could not ${action.replace("-", " ")} ${id}`, { tone: "error", sub: err.message });
  }
  await load();
}

async function openConfig(id) {
  const model = state.models.models.find((m) => m.model_id === id);
  const maxContext = Math.min(model.context_length, 1048576);
  let config;
  try {
    config = await api(`/api/v1/models/${encodeURIComponent(id)}/config`);
  } catch (err) {
    toast("Could not read model configuration", { tone: "error", sub: err.message });
    return;
  }
  if (section.hidden) return;
  openModal({
    title: model.display_name || id,
    kicker: "Model configuration",
    submitLabel: "Save configuration",
    bodyHTML: `<div class="form-row">
        <div class="field"><label for="mc-ctx">Context length</label><input class="input" id="mc-ctx" name="context_length" type="number" required min="128" max="${maxContext}" step="1" value="${esc(config.context_length)}" /><p class="field-hint">Up to ${formatNumber(maxContext, 0)} tokens</p></div>
        <div class="field"><label for="mc-threads">Threads</label><input class="input" id="mc-threads" name="threads" type="number" required min="1" max="256" step="1" value="${esc(config.threads)}" /></div>
      </div>
      <div class="form-row">
        <div class="field"><label for="mc-gpu">GPU layers (-1 = all)</label><input class="input" id="mc-gpu" name="gpu_layers" type="number" required min="-1" max="512" step="1" value="${esc(config.gpu_layers)}" /></div>
        <div class="field"><label for="mc-device">Device</label><select class="select" id="mc-device" name="device">${["auto", "cpu", "cuda"].map((d) => `<option value="${d}" ${config.device === d ? "selected" : ""}>${d}</option>`).join("")}</select></div>
      </div>
      <div class="form-row">
        <div class="field"><label for="mc-temp">Default temperature</label><input class="input" id="mc-temp" name="temperature" type="number" required min="0" max="2" step="any" value="${esc(config.temperature)}" /></div>
        <div class="field"><label for="mc-topp">Default top-p</label><input class="input" id="mc-topp" name="top_p" type="number" required min="0" max="1" step="any" value="${esc(config.top_p)}" /></div>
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
      if (!Number.isInteger(payload.context_length) || payload.context_length < 128 || payload.context_length > maxContext) return `Choose a context length between 128 and ${maxContext} tokens.`;
      if (!Number.isInteger(payload.threads) || payload.threads < 1 || payload.threads > 256) return "Choose between 1 and 256 threads.";
      if (!Number.isInteger(payload.gpu_layers) || payload.gpu_layers < -1 || payload.gpu_layers > 512) return "Choose between -1 and 512 GPU layers.";
      if (payload.top_p <= 0 || payload.top_p > 1) return "Top-p must be greater than 0 and at most 1.";
      await api(`/api/v1/models/${encodeURIComponent(id)}/config`, { method: "PUT", body: payload });
      toast("Model configuration saved", { tone: "ok", sub: id });
      return true;
    },
  });
}

async function discover(btn) {
  setBusy(btn, true, "Scanning…");
  try {
    state.discovery = await api("/api/v1/models/discover", { method: "POST" });
    const { found, tracked, untracked } = state.discovery;
    toast("Folder scan finished", { tone: "ok", sub: `${found} found · ${tracked} tracked · ${untracked} untracked` });
    await load();
  } catch (err) {
    toast("Folder scan failed", { tone: "error", sub: err.message });
  }
}

async function onClick(event) {
  const btn = event.target.closest("[data-action], [data-retry]");
  if (!btn || btn.disabled || state.pending) return;
  const action = btn.dataset.action || "refresh-models";
  if (action === "dismiss-discovery") {
    state.discovery = null;
    render();
    return;
  }
  state.pending = true;
  clearTimeout(state.pollTimer);
  ++state.revision;
  const controls = section.querySelectorAll("button:enabled");
  controls.forEach((control) => { control.disabled = true; });
  try {
    if (action === "refresh-models") {
      setBusy(btn, true, "Refreshing…");
      await load();
    } else if (action === "discover-models") await discover(btn);
    else if (action === "config") {
      setBusy(btn, true, "Opening…");
      await openConfig(btn.dataset.id);
    } else if (["load", "unload", "verify", "download", "cancel-download", "delete"].includes(action)) {
      await modelAction(btn, action);
    }
  } finally {
    state.pending = false;
    controls.forEach((control) => { control.disabled = false; });
    setBusy(btn, false);
    schedulePoll();
  }
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  section.addEventListener("click", onClick);
  state.models = state.storage = state.discovery = null;
  state.error = state.storageError = null;
  await load();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  if (!state.pending) await load();
}
