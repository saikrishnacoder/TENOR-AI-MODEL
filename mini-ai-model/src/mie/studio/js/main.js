/* Mini AI Studio — live data from the MIE FastAPI backend. */
"use strict";

const API_BASE = "/api/v1/system";
const MODELS_API = "/api/v1/models";
const refreshBtn = document.getElementById("refresh-btn");

/* The server injects a local bearer token when token auth is enabled. */
function apiUrl(path, base = API_BASE) {
  return `${base}${path}`;
}

function apiFetch(path, { base = API_BASE, method = "GET" } = {}) {
  const token = document.querySelector('meta[name="mie-token"]')?.content;
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  return fetch(apiUrl(path, base), { headers, method });
}

function setText(field, value) {
  document.querySelectorAll(`[data-field="${field}"]`).forEach((el) => {
    el.textContent = value;
  });
}

function formatBytes(bytes) {
  if (bytes === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function setMeter(id, percent) {
  const el = document.getElementById(id);
  if (el) el.style.width = `${Math.max(0, Math.min(100, percent))}%`;
}

function setApiStatus(state, text) {
  const dot = document.getElementById("api-dot");
  dot.classList.remove("ok", "down");
  if (state === "ok") dot.classList.add("ok");
  if (state === "down") dot.classList.add("down");
  document.getElementById("api-status-text").textContent = text;
}

function showError(id, message) {
  const el = document.getElementById(id);
  el.textContent = message;
  el.hidden = false;
}

function clearError(id) {
  const el = document.getElementById(id);
  el.hidden = true;
  el.textContent = "";
}

function formatUptime(seconds) {
  if (seconds < 90) return `${Math.round(seconds)}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
}

/* ---------- Health ---------- */
async function loadHealth() {
  try {
    const res = await apiFetch("/health");
    if (!res.ok) throw new Error(`health returned HTTP ${res.status}`);
    const data = await res.json();

    setText("overall", data.status.toUpperCase());
    setText("environment", data.environment);
    setText("version", data.version);
    setText("uptime", formatUptime(data.uptime_seconds));
    document.getElementById("app-sub").textContent = `${data.app_name} · ${data.environment}`;

    const list = document.getElementById("health-checks");
    list.innerHTML = "";
    for (const [name, check] of Object.entries(data.checks)) {
      const li = document.createElement("li");
      const tag = document.createElement("span");
      tag.className = `check-tag ${check.status}`;
      tag.textContent = check.status.toUpperCase();
      const text = document.createElement("span");
      text.textContent = `${name} — ${check.detail}`;
      li.append(tag, text);
      list.appendChild(li);
    }
    clearError("status-error");
    setApiStatus("ok", "API connected");
  } catch (err) {
    setApiStatus("down", "API offline");
    showError("status-error", `Could not reach the backend: ${err.message}`);
  }
}

/* ---------- Hardware ---------- */
function renderHardware(data) {
  setText("cpu", data.cpu.model ?? "Not reported");
  setText("cores", `${data.cpu.logical_cores}${data.cpu.physical_cores ? ` (${data.cpu.physical_cores} physical)` : ""}`);
  setText("ram", `${data.memory.total_gb} GB`);
  setText("ram-avail", `${data.memory.available_gb} GB`);
  setText("ram-used", `${data.memory.used_percent}%`);
  setMeter("ram-meter", data.memory.used_percent);

  setText("disk-path", data.disk.path);
  setText("disk-free", `${data.disk.free_gb} GB free of ${data.disk.total_gb} GB`);
  setMeter("disk-meter", data.disk.used_percent);

  setText("python", data.python.version);
  setText("git", data.git.available ? data.git.version.replace(/^git version /, "") : "not found");
  setText(
    "torch",
    data.torch.installed
      ? `${data.torch.version}${data.torch.cuda_available ? " · CUDA available" : " · CPU only"}`
      : "not installed (Phase 2)"
  );

  const gpu = data.gpu;
  document.getElementById("gpu-body").hidden = !gpu.available;
  document.getElementById("gpu-reason").hidden = gpu.available;
  if (gpu.available) {
    const device = gpu.devices[0];
    setText("gpu-name", device.name);
    setText("cuda", `CUDA ${gpu.cuda_driver_version ?? "unknown"}`);
    setText("vram-total", `${(device.vram_total_mb / 1024).toFixed(1)} GB`);
    setText(
      "vram-used",
      device.vram_used_mb === null
        ? "not reported"
        : `${(device.vram_used_mb / 1024).toFixed(2)} GB of ${(device.vram_total_mb / 1024).toFixed(1)} GB`
    );
    setText("driver", device.driver_version ?? "not reported");
    setText("temp", device.temperature_c === null ? "not reported" : `${device.temperature_c} °C`);
    setText("util", device.utilization_percent === null ? "not reported" : `${device.utilization_percent}%`);
    if (device.vram_used_mb !== null) {
      setMeter("vram-meter", (device.vram_used_mb / device.vram_total_mb) * 100);
    } else {
      setMeter("vram-meter", 0);
    }
  } else {
    setText("gpu-name", "Not available");
    document.getElementById("gpu-reason").textContent = gpu.reason ?? "No GPU detected";
    setMeter("vram-meter", 0);
  }
  clearError("hardware-error");
}

async function loadHardware() {
  try {
    const res = await apiFetch("/hardware");
    if (!res.ok) throw new Error(`hardware returned HTTP ${res.status}`);
    renderHardware(await res.json());
  } catch (err) {
    showError("hardware-error", `Could not load hardware data: ${err.message}`);
  }
}

/* ---------- Models ---------- */
const MODEL_STATE_LABELS = {
  not_installed: "Not installed",
  downloading: "Downloading",
  installed: "Installed",
  loading: "Loading",
  ready: "Ready",
  unloading: "Unloading",
  error: "Error",
};

let modelPollTimer = null;

function modelButton(label, action, modelId, options = {}) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `btn btn-sm${options.danger ? " btn-danger" : ""}`;
  button.textContent = label;
  button.dataset.action = action;
  button.dataset.modelId = modelId;
  button.disabled = Boolean(options.disabled);
  if (options.title) button.title = options.title;
  return button;
}

function modelCard(model) {
  const card = document.createElement("article");
  card.className = "model-card";
  card.dataset.modelId = model.model_id;

  const head = document.createElement("div");
  head.className = "model-head";
  const titleWrap = document.createElement("div");
  const title = document.createElement("p");
  title.className = "model-title";
  title.textContent = model.display_name;
  const meta = document.createElement("p");
  meta.className = "model-meta";
  meta.textContent = [
    `${model.params_b}B`,
    model.quantization,
    formatBytes(model.size_bytes),
    `v${model.version}`,
    model.licence_spdx,
  ].join(" · ");
  titleWrap.append(title, meta);

  const chips = document.createElement("div");
  chips.className = "model-chips";
  const stateChip = document.createElement("span");
  stateChip.className = `chip state-chip state-${model.state}`;
  stateChip.textContent = MODEL_STATE_LABELS[model.state] ?? model.state;
  chips.appendChild(stateChip);
  if (model.recommended) {
    const rec = document.createElement("span");
    rec.className = "chip";
    rec.textContent = "Recommended";
    chips.appendChild(rec);
  }
  if (model.update_available) {
    const update = document.createElement("span");
    update.className = "chip chip-update";
    update.textContent = `Update ${model.installed_version} → ${model.version}`;
    chips.appendChild(update);
  }
  head.append(titleWrap, chips);
  card.appendChild(head);

  if (model.notes) {
    const note = document.createElement("p");
    note.className = "model-note";
    note.textContent = model.notes;
    card.appendChild(note);
  }

  if (model.state === "downloading") {
    const progress = document.createElement("div");
    progress.className = "progress";
    progress.setAttribute("role", "progressbar");
    progress.setAttribute("aria-valuemin", "0");
    progress.setAttribute("aria-valuemax", "100");
    progress.setAttribute("aria-valuenow", String(model.percent));
    const fill = document.createElement("div");
    fill.className = "progress-fill";
    fill.style.width = `${model.percent}%`;
    progress.appendChild(fill);
    const text = document.createElement("p");
    text.className = "progress-text";
    text.textContent = `${model.percent}% · ${formatBytes(model.bytes_downloaded)} of ${formatBytes(model.total_bytes)}`;
    card.append(progress, text);
  } else if (model.state === "error") {
    const error = document.createElement("p");
    error.className = "error";
    error.textContent = model.error_message || model.detail || "The last operation failed.";
    card.appendChild(error);
  }

  const actions = document.createElement("div");
  actions.className = "model-actions";
  const unavailableReason = model.download_available
    ? ""
    : "No verified download source in the catalog. Add the file URL and checksum first.";
  const canDownload = model.download_available && !["downloading", "loading", "ready"].includes(model.state);

  actions.appendChild(
    modelButton(
      model.installed ? "Download again" : "Download",
      "download",
      model.model_id,
      { disabled: !canDownload, title: unavailableReason || "Download the verified model files" }
    )
  );
  if (model.state === "downloading") {
    actions.appendChild(modelButton("Cancel", "cancel", model.model_id, { danger: true }));
  }
  actions.appendChild(
    modelButton("Load", "load", model.model_id, {
      disabled: !model.installed || !["installed", "error"].includes(model.state),
      title: "Verify the files and mark the model ready",
    })
  );
  actions.appendChild(
    modelButton("Unload", "unload", model.model_id, {
      disabled: model.state !== "ready",
      title: "Release the model",
    })
  );
  actions.appendChild(
    modelButton("Verify", "verify", model.model_id, {
      disabled: !model.installed || ["downloading", "loading", "unloading"].includes(model.state),
      title: "Recompute the SHA-256 of the installed files",
    })
  );
  actions.appendChild(
    modelButton("Remove", "remove", model.model_id, {
      danger: true,
      disabled: !model.installed || ["ready", "downloading", "loading"].includes(model.state),
      title: "Delete the model files from disk",
    })
  );
  card.appendChild(actions);
  return card;
}

function renderModels(data, storage) {
  document.getElementById("models-dir").textContent = `Model directory: ${data.model_dir}`;
  setText("storage-used", formatBytes(storage.total_bytes));
  setText("storage-partial", formatBytes(storage.partial_bytes));
  setText(
    "storage-free",
    storage.free_gb === null ? "not reported" : `${storage.free_gb} GB free`
  );
  setText(
    "storage-untracked",
    storage.untracked_files
      ? `${formatBytes(storage.untracked_bytes)} · ${storage.untracked_files} file(s)`
      : "none"
  );

  const list = document.getElementById("model-list");
  list.innerHTML = "";
  const empty = document.getElementById("models-empty");
  empty.hidden = data.count > 0;
  if (data.count === 0) {
    empty.textContent = "The catalog is empty. Add model entries to catalog/models.json and restart.";
  }
  for (const model of data.models) {
    list.appendChild(modelCard(model));
  }

  clearTimeout(modelPollTimer);
  if (data.models.some((model) => ["downloading", "loading"].includes(model.state))) {
    modelPollTimer = setTimeout(loadModels, 1200);
  }
}

async function loadModels() {
  try {
    const [listRes, storageRes] = await Promise.all([
      apiFetch("", { base: MODELS_API }),
      apiFetch("/storage", { base: MODELS_API }),
    ]);
    if (!listRes.ok) throw new Error(`models returned HTTP ${listRes.status}`);
    if (!storageRes.ok) throw new Error(`storage returned HTTP ${storageRes.status}`);
    renderModels(await listRes.json(), await storageRes.json());
    clearError("models-error");
  } catch (err) {
    showError("models-error", `Could not load the model registry: ${err.message}`);
  }
}

const MODEL_ACTIONS = {
  download: (id) => ({ method: "POST", path: `/${id}/download` }),
  cancel: (id) => ({ method: "DELETE", path: `/${id}/download` }),
  load: (id) => ({ method: "POST", path: `/${id}/load` }),
  unload: (id) => ({ method: "POST", path: `/${id}/unload` }),
  verify: (id) => ({ method: "POST", path: `/${id}/verify` }),
  remove: (id) => ({ method: "DELETE", path: `/${id}` }),
};

async function runModelAction(button) {
  const { action, modelId } = button.dataset;
  const request = MODEL_ACTIONS[action]?.(modelId);
  if (!request) return;
  button.disabled = true;
  try {
    const res = await apiFetch(request.path, { base: MODELS_API, method: request.method });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error(body?.error?.message || `HTTP ${res.status}`);
    }
    clearError("models-error");
  } catch (err) {
    showError("models-error", `${action} failed: ${err.message}`);
  } finally {
    await loadModels();
  }
}

async function rescanModels() {
  const button = document.getElementById("models-refresh");
  button.disabled = true;
  try {
    const res = await apiFetch("/discover", { base: MODELS_API, method: "POST" });
    if (!res.ok) throw new Error(`scan returned HTTP ${res.status}`);
    const report = await res.json();
    const scan = document.getElementById("models-scan");
    scan.hidden = false;
    scan.textContent = `Scanned ${report.found} file(s): ${report.tracked} tracked, ${report.untracked} untracked${
      report.missing.length ? `, missing: ${report.missing.join(", ")}` : ""
    }.`;
    await loadModels();
  } catch (err) {
    showError("models-error", `Could not scan the model directory: ${err.message}`);
  } finally {
    button.disabled = false;
  }
}

document.getElementById("model-list").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-action]");
  if (button) runModelAction(button);
});
document.getElementById("models-refresh").addEventListener("click", rescanModels);


/* ---------- Orchestration ---------- */
function loadAll() {
  loadHealth();
  loadHardware();
  loadModels();
}

refreshBtn.addEventListener("click", loadAll);

/* Sidebar active-state follows clicks (single page anchors). */
document.querySelectorAll(".nav-link").forEach((link) => {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-link").forEach((l) => l.classList.remove("is-active"));
    link.classList.add("is-active");
  });
});

loadAll();
setInterval(loadHealth, 15000);
