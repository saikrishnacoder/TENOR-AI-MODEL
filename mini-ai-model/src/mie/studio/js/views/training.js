import { api } from "../api.js";
import { downloadExport } from "../download.js";
import {
  esc, icon, errorHTML, emptyHTML, pill, skeletonPanel, formatDate, formatBytes, formatNumber,
  formatMs, formatDuration, titleCase, toast, openModal, confirmAction, fieldError, setBusy,
  copyText, truncate,
} from "../ui.js";

const DEFAULT_CONFIG = {
  base_model_id: "mie-tiny-lm-v1",
  technique: "lora",
  lora_rank: 4,
  lora_alpha: 8.0,
  lora_dropout: 0.0,
  learning_rate: 0.5,
  epochs: 10,
  batch_size: 8,
  max_seq_length: 128,
  max_steps: 200,
  checkpoint_every: 50,
  weight_decay: 0.0,
  seed: 42,
  validation_fraction: 0.2,
};

const CONFIG_FIELDS = [
  ["lora_rank", "LoRA rank", "int", "Rank of the low-rank adapter (1–64)."],
  ["lora_alpha", "LoRA alpha", "float", "Scaling factor applied to the adapter."],
  ["lora_dropout", "LoRA dropout", "float", "Dropout applied inside adapter layers (0–0.5)."],
  ["learning_rate", "Learning rate", "float", "Optimiser step size."],
  ["epochs", "Epochs", "int", "Passes over the training split."],
  ["batch_size", "Batch size", "int", "Examples per optimisation step."],
  ["max_seq_length", "Max sequence length", "int", "Tokens per example after formatting."],
  ["max_steps", "Max steps", "int", "Hard cap on optimisation steps."],
  ["checkpoint_every", "Checkpoint every", "int", "Steps between saved checkpoints."],
  ["weight_decay", "Weight decay", "float", "L2 regularisation strength."],
  ["seed", "Seed", "int", "Sampling seed for split and training."],
  ["validation_fraction", "Validation fraction", "float", "Share of the dataset held out (0.05–0.5)."],
];

const state = {
  tab: "runs",
  loading: true,
  loadError: null,
  status: null,
  datasets: [],
  datasetsLoading: true,
  datasetsError: null,
  runs: [],
  runsLoading: true,
  runsError: null,
  selectedRunId: null,
  run: null,
  runLoading: false,
  runError: null,
  checkpoints: [],
  checkpointsError: null,
  logs: [],
  logsError: null,
  exportResult: null,
  exportError: null,
  compat: null,
  compatLoading: false,
  compatError: null,
  compatConfig: null,
  compareSelection: new Set(),
  compareResult: null,
  compareError: null,
  compareLoading: false,
  busyActions: new Set(),
  pollTimer: null,
};

let section;
let ctxRef;

/* ---------- helpers ---------- */
function owner() {
  return ctxRef.owner();
}

function baseModels() {
  return (state.status && state.status.base_models) || [];
}

function findRun(runId) {
  return state.runs.find((r) => r.run_id === runId) || null;
}

function activeStatus(run) {
  return Boolean(run && ["planned", "queued", "running"].includes(run.status));
}

function stopPolling() {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
}

function schedulePoll() {
  stopPolling();
  if (!section || section.hidden || !state.run || !["queued", "running"].includes(state.run.status)) return;
  state.pollTimer = setTimeout(async () => {
    state.pollTimer = null;
    if (!section || section.hidden || !state.run) return;
    await loadRunDetail(state.run.run_id, { quiet: true });
    schedulePoll();
  }, 1500);
}

/* ---------- data ---------- */
async function loadAll({ quiet = false } = {}) {
  if (!quiet) {
    state.loading = true;
    state.runsLoading = true;
    state.datasetsLoading = true;
    state.loadError = null;
    render();
  }
  const o = owner();
  try {
    const [status, datasets, runs] = await Promise.all([
      api("/api/v1/training/status"),
      api("/api/v1/training/datasets", { query: { owner_id: o } }),
      api("/api/v1/training/runs", { query: { owner_id: o } }),
    ]);
    state.status = status;
    state.datasets = datasets.items || [];
    state.runs = runs.items || [];
    state.datasetsError = null;
    state.runsError = null;
    state.loadError = null;
  } catch (err) {
    state.loadError = err;
  } finally {
    state.loading = false;
    state.datasetsLoading = false;
    state.runsLoading = false;
  }
  if (state.selectedRunId && !findRun(state.selectedRunId)) state.selectedRunId = null;
  render();
  if (state.selectedRunId) {
    await loadRunDetail(state.selectedRunId, { quiet: true });
    schedulePoll();
  }
}

async function loadRunsOnly() {
  try {
    const res = await api("/api/v1/training/runs", { query: { owner_id: owner() } });
    state.runs = res.items || [];
    state.runsError = null;
  } catch (err) {
    state.runsError = err;
  }
}

async function loadRunDetail(runId, { quiet = false } = {}) {
  if (!runId) return;
  if (!quiet) {
    state.runLoading = true;
    state.runError = null;
    state.exportResult = null;
    state.exportError = null;
    render();
  }
  const o = owner();
  try {
    const run = await api(`/api/v1/training/runs/${encodeURIComponent(runId)}`, { query: { owner_id: o } });
    if (state.selectedRunId !== runId) return;
    state.run = run;
    state.runError = null;
    const idx = state.runs.findIndex((r) => r.run_id === runId);
    if (idx >= 0) state.runs[idx] = run;
    const [cp, logs] = await Promise.allSettled([
      api(`/api/v1/training/runs/${encodeURIComponent(runId)}/checkpoints`, { query: { owner_id: o } }),
      api(`/api/v1/training/runs/${encodeURIComponent(runId)}/logs`, { query: { owner_id: o, limit: 300 } }),
    ]);
    if (state.selectedRunId !== runId) return;
    if (cp.status === "fulfilled") {
      state.checkpoints = cp.value.items || [];
      state.checkpointsError = null;
    } else {
      state.checkpointsError = cp.reason;
    }
    if (logs.status === "fulfilled" && logs.value) {
      state.logs = logs.value.items || [];
      state.logsError = null;
    } else if (logs.status === "rejected") {
      state.logsError = logs.reason;
    }
  } catch (err) {
    if (!quiet && state.selectedRunId === runId) state.runError = err;
  } finally {
    if (state.selectedRunId === runId) state.runLoading = false;
  }
  render();
}

async function selectRun(runId) {
  stopPolling();
  state.selectedRunId = runId;
  state.run = null;
  state.checkpoints = [];
  state.logs = [];
  state.exportResult = null;
  state.exportError = null;
  state.compat = null;
  state.compatError = null;
  state.compatConfig = null;
  await loadRunDetail(runId);
  schedulePoll();
}

/* ---------- modals ---------- */
function openRegisterDataset() {
  openModal({
    title: "Register a dataset",
    kicker: "MIE Studio",
    submitLabel: "Register dataset",
    bodyHTML: `<div class="form-grid">
      <div class="field">
        <label for="ds-name">Name</label>
        <input class="input" id="ds-name" name="name" type="text" maxlength="120" required placeholder="e.g. Support replies — 40 examples">
        <p class="field-error" data-error-for="name"></p>
      </div>
      <div class="form-grid cols-2">
        <div class="field">
          <label for="ds-licence">Licence (SPDX or name)</label>
          <input class="input" id="ds-licence" name="licence" type="text" maxlength="120" required placeholder="e.g. CC-BY-4.0">
          <p class="field-error" data-error-for="licence"></p>
        </div>
        <div class="field">
          <label for="ds-source">Source</label>
          <input class="input" id="ds-source" name="source" type="text" maxlength="200" required placeholder="URL or where you collected it">
          <p class="field-error" data-error-for="source"></p>
        </div>
      </div>
      <div class="field">
        <label for="ds-file">Dataset file (JSONL, JSON, CSV, TXT or Markdown)</label>
        <input class="input" id="ds-file" name="file" type="file" accept=".jsonl,.json,.csv,.txt,.md,.markdown" required>
        <p class="field-hint">Use data you have permission to train on. Keep a copy of the terms and any required credits. MIE stores the text locally and records the licence you enter.</p>
        <label><input type="checkbox" name="rights_confirmed"> I have permission to use this dataset for the intended training.</label>
        <p class="field-hint">You can register the file now and confirm permission later in Datasets.</p>
        <p class="field-error" data-error-for="file"></p>
      </div>
      <div class="field">
        <label for="ds-description">Description (optional)</label>
        <textarea class="textarea" id="ds-description" name="description" maxlength="500" placeholder="What the examples teach and where they came from."></textarea>
      </div>
    </div>`,
    onSubmit: async (_fd, form) => {
      const name = form.elements.name.value.trim();
      const licence = form.elements.licence.value.trim();
      const source = form.elements.source.value.trim();
      const file = form.elements.file.files[0];
      let bad = false;
      for (const [key, msg] of [
        ["name", !name ? "Name is required." : ""],
        ["licence", !licence ? "Licence is required." : ""],
        ["source", !source ? "Source is required." : ""],
        ["file", !file ? "Choose a dataset file." : ""],
      ]) {
        fieldError(form, key, msg);
        if (msg) bad = true;
      }
      if (bad) return false;
      const fd = new FormData();
      fd.append("owner_id", owner());
      fd.append("name", name);
      fd.append("licence", licence);
      fd.append("rights_confirmed", String(form.elements.rights_confirmed.checked));
      fd.append("source", source);
      if (form.elements.description.value.trim()) fd.append("description", form.elements.description.value.trim());
      fd.append("file", file);
      try {
        const rec = await api("/api/v1/training/datasets", { method: "POST", formData: fd });
        await loadAll({ quiet: true });
        state.tab = "datasets";
        render();
        toast("Dataset registered", { tone: rec.validation && rec.validation.valid ? "ok" : "warn", sub: `${rec.record_count} records · ${rec.validation && rec.validation.valid ? "valid" : "check validation warnings"}` });
        return true;
      } catch (err) {
        if (err.fieldErrors) {
          for (const [k, m] of Object.entries(err.fieldErrors)) fieldError(form, k, m);
        }
        return err.message || "Registration failed.";
      }
    },
  });
}

function openPreview(datasetId) {
  const ds = state.datasets.find((d) => d.dataset_id === datasetId);
  openModal({
    title: `Preview — ${ds ? ds.name : datasetId}`,
    kicker: "MIE Studio",
    submitLabel: "Close",
    cancelLabel: "Dismiss",
    size: "modal-lg",
    bodyHTML: `<div id="preview-body">${skeletonPanel(4)}</div>`,
    onSubmit: () => true,
    onOpen: async () => {
      const body = document.getElementById("preview-body");
      if (!body) return;
      try {
        const preview = await api(`/api/v1/training/datasets/${encodeURIComponent(datasetId)}/preview`, {
          query: { owner_id: owner(), limit: 5, style: "chat" },
        });
        const examples = preview.examples || [];
        body.innerHTML = `<p class="u-mb-3 field-hint">Showing ${examples.length} of ${preview.total_examples} examples, formatted as <code>${esc(preview.format_style || "chat")}</code>.</p>
          ${examples.length ? examples.map((ex, i) => `<div class="u-inset u-mb-3 panel">
            <p class="u-mb-2 kicker">Example ${i + 1}</p>
            <div class="u-m-0 code-block"><pre>${esc(typeof ex === "string" ? ex : JSON.stringify(ex, null, 2))}</pre></div>
          </div>`).join("") : `<p class="muted">No preview examples were returned for this dataset.</p>`}`;
      } catch (err) {
        body.innerHTML = errorHTML(err, { compact: true });
      }
    },
  });
}

function openCreateRun() {
  if (!state.datasets.length) {
    toast("Register a dataset first", { tone: "warn", sub: "A run needs a validated dataset." });
    state.tab = "datasets";
    render();
    return;
  }
  const models = baseModels();
  const cfg = { ...DEFAULT_CONFIG };
  if (models.length && !models.some((m) => m.model_id === cfg.base_model_id)) cfg.base_model_id = models[0].model_id;
  const modelOptions = models.map((m) => `<option value="${esc(m.model_id)}">${esc(m.display_name)} (${esc(m.licence_spdx || "licence unknown")})</option>`).join("");
  const datasetOptions = state.datasets.map((d) => `<option value="${esc(d.dataset_id)}">${esc(d.name)} — ${d.record_count} records${d.validation && d.validation.valid ? "" : " (invalid)"}</option>`).join("");
  const configInputs = CONFIG_FIELDS.map(([key, label, kind, hint]) => `<div class="field">
      <label for="run-${key}">${esc(label)}</label>
      <input class="input" id="run-${key}" name="${key}" type="number" step="${kind === "int" ? "1" : "any"}" value="${esc(String(cfg[key]))}" required>
      <p class="field-hint">${esc(hint)}</p>
    </div>`).join("");
  openModal({
    title: "Plan a training run",
    kicker: "MIE Studio",
    submitLabel: "Create planned run",
    size: "modal-lg",
    bodyHTML: `<div class="form-grid">
      <div class="field">
        <label for="run-name">Run name</label>
        <input class="input" id="run-name" name="name" type="text" maxlength="120" required placeholder="e.g. Support replies — LoRA rank 4">
        <p class="field-error" data-error-for="name"></p>
      </div>
      <div class="form-grid cols-2">
        <div class="field">
          <label for="run-dataset">Dataset</label>
          <select class="input" id="run-dataset" name="dataset_id" required>${datasetOptions}</select>
        </div>
        <div class="field">
          <label for="run-base">Base model</label>
          <select class="input" id="run-base" name="base_model_id" required>${modelOptions || `<option value="${esc(cfg.base_model_id)}">${esc(cfg.base_model_id)}</option>`}</select>
          <p class="field-hint" id="run-base-licence"></p>
        </div>
      </div>
      <div class="field">
        <label for="run-technique">Technique</label>
        <select class="input" id="run-technique" name="technique" required>
          <option value="lora">LoRA — low-rank adapter</option>
          <option value="qlora">QLoRA — 4-bit quantised base (needs CUDA GPU)</option>
        </select>
        <p class="field-hint">The base weights are never modified; only the adapter is trained.</p>
      </div>
      <div class="callout">${icon("info")}<div>Creating a run only plans it. Nothing trains until you press <strong>Start</strong> on the run.</div></div>
      <p class="u-mt-2 kicker">Training configuration</p>
      <div class="form-grid cols-2">${configInputs}</div>
      <p class="field-error" data-error-for="config"></p>
    </div>`,
    onOpen(form) {
      const select = form.elements.base_model_id;
      const hint = form.querySelector("#run-base-licence");
      const showTerms = () => {
        const model = models.find((m) => m.model_id === select.value);
        hint.innerHTML = /^https:\/\//i.test(model?.licence_url)
          ? `<a href="${esc(model.licence_url)}" target="_blank" rel="noopener noreferrer">Review base model licence ↗</a>`
          : "Check the model publisher’s terms before training.";
      };
      select.addEventListener("change", showTerms);
      showTerms();
    },
    onSubmit: async (fd, form) => {
      const name = form.elements.name.value.trim();
      fieldError(form, "name", name ? "" : "Run name is required.");
      if (!name) return false;
      const config = { ...cfg, base_model_id: form.elements.base_model_id.value, technique: form.elements.technique.value };
      const missing = [];
      for (const [key, , kind] of CONFIG_FIELDS) {
        const raw = form.elements[key].value.trim();
        const num = Number(raw);
        if (raw === "" || !Number.isFinite(num)) {
          missing.push(key);
        } else {
          config[key] = kind === "int" ? Math.trunc(num) : num;
        }
      }
      if (missing.length) {
        fieldError(form, "config", `Enter a number for: ${missing.join(", ")}.`);
        return false;
      }
      try {
        const run = await api("/api/v1/training/runs", {
          method: "POST",
          body: { owner_id: owner(), name, dataset_id: form.elements.dataset_id.value, config },
        });
        await loadRunsOnly();
        toast("Run planned", { tone: "ok", sub: "Review hardware compatibility, then start it explicitly." });
        state.tab = "runs";
        await selectRun(run.run_id);
        return true;
      } catch (err) {
        const slot = form.querySelector('[data-error-for="config"]');
        if (err.fieldErrors) {
          const cfgMsg = Object.entries(err.fieldErrors)
            .filter(([k]) => k.startsWith("config"))
            .map(([, m]) => m)
            .join(" · ");
          if (cfgMsg && slot) slot.textContent = cfgMsg;
          for (const [k, m] of Object.entries(err.fieldErrors)) {
            if (!k.startsWith("config")) fieldError(form, k, m);
          }
        }
        const suffix = err.details ? ` ${typeof err.details === "string" ? err.details : JSON.stringify(err.details)}` : "";
        return `${err.message || "Could not create the run."}${suffix}`;
      }
    },
  });
}

/* ---------- actions ---------- */
async function reviewDataset(datasetId) {
  const dataset = state.datasets.find((item) => item.dataset_id === datasetId);
  if (!dataset) return;
  const grant = !dataset.rights_confirmed_at;
  const ok = await confirmAction({
    title: grant ? "Confirm training permission?" : "Withdraw training permission?",
    message: grant
      ? `I have permission to train on “${dataset.name}” from ${dataset.source} under ${dataset.licence}.`
      : `Remove confirmation for “${dataset.name}”. This does not stop running jobs or recall earlier downloads.`,
    confirmLabel: grant ? "Confirm permission" : "Withdraw",
    danger: !grant,
  });
  if (!ok || dataset.owner_id !== owner()) return;
  try {
    await api(`/api/v1/training/datasets/${encodeURIComponent(datasetId)}/rights`, {
      method: "PUT",
      body: { owner_id: dataset.owner_id, content_sha256: dataset.content_sha256, rights_confirmed: grant },
    });
    await loadAll({ quiet: true });
    toast(grant ? "Permission confirmed" : "Permission withdrawn", { tone: "ok" });
  } catch (err) {
    toast("Could not update permission", { tone: "error", sub: err.message });
  }
}

async function validateDataset(datasetId) {
  try {
    const rec = await api(`/api/v1/training/datasets/${encodeURIComponent(datasetId)}/validate`, {
      method: "POST",
      query: { owner_id: owner() },
    });
    const idx = state.datasets.findIndex((d) => d.dataset_id === datasetId);
    if (idx >= 0) state.datasets[idx] = rec;
    render();
    toast("Dataset validated", { tone: rec.validation && rec.validation.valid ? "ok" : "warn", sub: rec.validation && rec.validation.valid ? `${rec.validation.record_count} valid records` : `${(rec.validation?.errors || []).length} validation errors` });
  } catch (err) {
    toast("Validation failed", { tone: "error", sub: err.message });
  }
}

async function checkCompatibility(configOverride) {
  const cfg = configOverride || (state.run ? state.run.config : null) || (state.compatConfig || { ...DEFAULT_CONFIG });
  state.compatLoading = true;
  state.compatError = null;
  state.compatConfig = cfg;
  render();
  try {
    state.compat = await api("/api/v1/training/compatibility", { method: "POST", body: cfg });
  } catch (err) {
    state.compatError = err;
    state.compat = null;
  } finally {
    state.compatLoading = false;
  }
  render();
}

async function startRun(run) {
  if (!run) return;
  const ok = await confirmAction({
    title: "Start this training run?",
    message: `Run "${run.name}" will begin on ${run.hardware && run.hardware.device ? run.hardware.device : "the detected device"} using ${run.technique.toUpperCase()} on ${run.base_model_name || run.base_model_id}. Base weights stay untouched and progress is checkpointed every ${run.config?.checkpoint_every ?? "N"} steps.`,
    confirmLabel: "Start training",
    danger: false,
  });
  if (!ok) return;
  state.busyActions.add("start");
  render();
  try {
    const started = await api(`/api/v1/training/runs/${encodeURIComponent(run.run_id)}/start`, {
      method: "POST",
      query: { owner_id: owner(), wait: "false" },
    });
    const idx = state.runs.findIndex((r) => r.run_id === run.run_id);
    if (idx >= 0) state.runs[idx] = started;
    toast("Run queued", { tone: "ok", sub: "Progress and logs refresh automatically." });
    await selectRun(started.run_id);
  } catch (err) {
    toast("Could not start run", { tone: "error", sub: err.message });
    if (state.selectedRunId === run.run_id) await loadRunDetail(run.run_id, { quiet: true });
  } finally {
    state.busyActions.delete("start");
    render();
  }
}

async function exportAdapter(run, step) {
  const key = `export-${step ?? ""}`;
  if (!run || run.status !== "completed" || state.busyActions.has(key)) return;
  state.busyActions.add(key);
  state.exportError = null;
  render();
  try {
    const body = { owner_id: owner() };
    if (step !== null && step !== undefined) body.checkpoint_step = step;
    const result = await api(`/api/v1/training/runs/${encodeURIComponent(run.run_id)}/export`, { method: "POST", body });
    if (state.selectedRunId === result.run_id) state.exportResult = result;
    toast("Adapter exported", { tone: "ok", sub: `${result.filename} · ${formatBytes(result.size_bytes)}` });
  } catch (err) {
    if (state.selectedRunId === run.run_id) state.exportError = err;
    toast("Export failed", { tone: "error", sub: err.message });
  } finally {
    state.busyActions.delete(key);
    render();
  }
}

async function runCompare() {
  const runIds = [...state.compareSelection];
  if (runIds.length < 2) {
    state.compareError = { message: "Select at least two completed runs to compare." };
    render();
    return;
  }
  state.compareLoading = true;
  state.compareError = null;
  state.compareResult = null;
  render();
  try {
    state.compareResult = await api("/api/v1/training/compare", {
      method: "POST",
      body: { owner_id: owner(), run_ids: runIds },
    });
  } catch (err) {
    state.compareError = err;
  } finally {
    state.compareLoading = false;
    render();
  }
}

/* ---------- render pieces ---------- */
function renderStatus() {
  if (state.loadError && !state.status) return errorHTML(state.loadError, { retry: "training-load" });
  if (state.loading && !state.status) return `<div class="grid-3">${skeletonPanel(3)}${skeletonPanel(3)}${skeletonPanel(3)}</div>`;
  const st = state.status;
  if (!st) return "";
  const hw = st.hardware_summary || {};
  const rt = st.optional_runtime || {};
  const runtimeChips = Object.entries(rt).map(([k, v]) => `<span class="chip" title="optional runtime package">${esc(k)}: ${v ? "installed" : "missing"}</span>`).join("");
  const warnings = st.warnings || [];
  const gpu = hw.gpu_available ? `GPU detected${hw.gpu_name ? ` — ${hw.gpu_name}` : ""}` : "No CUDA GPU detected";
  return `<div class="grid-3">
      <div class="stat ${hw.gpu_available ? "accent" : "warn"}">
        <p class="stat-label">Compute</p>
        <p class="u-text-lg stat-value">${esc(gpu)}</p>
        <p class="stat-sub">${hw.gpu_vram_total_mb ? `${formatNumber(hw.gpu_vram_total_mb, 0)} MB VRAM total` : "CPU-only training remains available through the tiny demonstrator"}</p>
      </div>
      <div class="stat">
        <p class="stat-label">Base models</p>
        <p class="stat-value">${esc(String(baseModels().length))}</p>
        <p class="stat-sub">${baseModels().filter((m) => m.builtin).length} built-in · ${baseModels().filter((m) => !m.builtin).length} optional Hugging Face</p>
      </div>
      <div class="stat">
        <p class="stat-label">Runs on record</p>
        <p class="stat-value">${state.runsLoading ? "…" : esc(String(state.runs.length))}</p>
        <p class="stat-sub">${state.datasetsLoading ? "…" : `${state.datasets.length} registered datasets`}</p>
      </div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <div><p class="panel-title">Runtime &amp; storage</p></div>
        <button class="btn btn-sm" type="button" data-action="copy-text" data-copy="${esc(st.training_directory)}">${icon("copy", "icon-sm")}<span>Copy path</span></button>
      </div>
      <div class="kv">
        <div><span class="kv-key">Training directory</span><span class="u-break-anywhere kv-val">${esc(st.training_directory || "—")}</span></div>
        <div><span class="kv-key">Optional runtime</span><span class="u-tight-actions kv-val">${runtimeChips || "—"}</span></div>
        ${hw.cpu_count ? `<div><span class="kv-key">CPU cores</span><span class="kv-val">${esc(String(hw.cpu_count))}</span></div>` : ""}
        ${hw.system_ram_gb ? `<div><span class="kv-key">System RAM</span><span class="kv-val">${esc(String(hw.system_ram_gb))} GB</span></div>` : ""}
      </div>
      ${warnings.length ? `<div class="u-mt-4 callout warn">${icon("alert")}<div><strong>Environment warnings.</strong><ul class="u-list-indent">${warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></div></div>` : ""}
    </div>`;
}

function renderDatasetsTab() {
  if (state.datasetsError) return errorHTML(state.datasetsError, { retry: "training-load" });
  const rows = state.datasets.map((d) => {
    const v = d.validation || {};
    return `<tr>
      <td><strong>${esc(d.name)}</strong><br><span class="field-hint">${esc(d.filename)} · ${esc(d.format)} · ${formatBytes(d.size_bytes)}</span></td>
      <td class="num">${esc(String(d.record_count ?? "—"))}</td>
      <td>${pill(d.status || (v.valid ? "valid" : "invalid"), d.status === "valid" || v.valid ? "Valid" : "Invalid")}</td>
      <td><span class="chip">${esc(d.licence)}</span><br><span class="field-hint">${esc(truncate(d.source || "—", 44))}</span><br>
        <span class="field-hint">${d.rights_confirmed_at ? `Confirmed ${esc(formatDate(d.rights_confirmed_at))}` : "Permission unconfirmed"}</span>
      </td>
      <td>${esc(formatDate(d.created_at))}</td>
      <td><div class="u-tight-actions">
        <button class="btn btn-sm" type="button" data-action="preview-dataset" data-id="${esc(d.dataset_id)}">${icon("file", "icon-sm")}<span>Preview</span></button>
        <button class="btn btn-sm" type="button" data-action="validate-dataset" data-id="${esc(d.dataset_id)}">${icon("check", "icon-sm")}<span>Validate</span></button>
        <button class="btn btn-sm" type="button" data-action="dataset-rights" data-id="${esc(d.dataset_id)}">${d.rights_confirmed_at ? "Withdraw permission" : "Confirm permission"}</button>
      </div></td>
    </tr>`;
  }).join("");
  const issues = state.datasets.filter((d) => d.validation && (!d.validation.valid || (d.validation.warnings || []).length));
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="panel-title">Registered datasets</p></div>
      <button class="btn btn-accent" type="button" data-action="register-dataset">${icon("plus", "icon-sm")}<span>Register dataset</span></button>
    </div>
    ${state.datasetsLoading ? skeletonPanel(4) : rows ? `<div class="table-wrap"><table class="data">
      <thead><tr><th>Dataset</th><th class="num">Records</th><th>Status</th><th>Licence &amp; source</th><th>Registered</th><th>Actions</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>` : emptyHTML("layers", "No datasets registered yet", "Upload a small JSONL, JSON, CSV, TXT or Markdown file with its licence and source so runs can track provenance.", `<button class="btn btn-accent" type="button" data-action="register-dataset">${icon("plus", "icon-sm")}<span>Register the first dataset</span></button>`)}
    ${issues.length && !state.datasetsLoading ? `<div class="u-mt-4 callout warn">${icon("alert")}<div><strong>Validation notes.</strong>${issues.map((d) => `<div class="u-mt-1"><strong>${esc(d.name)}</strong>: ${esc([...(d.validation.errors || []), ...(d.validation.warnings || [])].join(" · ") || "not valid")}</div>`).join("")}</div></div>` : ""}
  </div>`;
}

function renderRunDetail() {
  if (state.runError) return errorHTML(state.runError, { retry: "run-refresh" });
  if (state.runLoading || !state.run) {
    return `<div class="panel">${skeletonPanel(6)}</div>`;
  }
  const run = state.run;
  const p = run.progress || {};
  const hw = run.hardware || {};
  const cfg = run.config || {};
  const m = run.metrics || null;
  const active = ["queued", "running"].includes(run.status);
  const canStart = run.status === "planned";
  const canExport = run.status === "completed";
  const pct = Math.max(0, Math.min(100, Number(p.percent || 0)));
  const warnings = hw.warnings || [];
  const blocking = hw.blocking_reasons || [];
  const missing = hw.missing_packages || [];
  const compat = state.compat;
  return `<div class="panel">
    <div class="panel-head">
      <div>
        <p class="kicker">GET /api/v1/training/runs/{run_id}</p>
        <p class="panel-title">${esc(run.name)} ${pill(run.status)}</p>
      </div>
      <div class="u-inline-actions">
        <button class="btn btn-sm" type="button" data-action="run-refresh">${icon("refresh", "icon-sm")}<span>Reload run</span></button>
        ${canStart ? `<button class="btn btn-accent btn-sm" type="button" data-action="start-run" ${state.busyActions.has("start") ? "disabled" : ""}>${icon("play", "icon-sm")}<span>${state.busyActions.has("start") ? "Starting…" : "Start training"}</span></button>` : ""}
        ${canExport ? `<button class="btn btn-sm" type="button" data-action="export-adapter" data-step="" ${state.busyActions.has("export-") ? "disabled" : ""}>${icon("download", "icon-sm")}<span>Export best adapter</span></button>` : ""}
      </div>
    </div>
    ${run.error ? `<div class="u-mb-4 callout danger">${icon("alert")}<div><strong>Run failed.</strong> ${esc(run.error)}</div></div>` : ""}
    ${active ? `<div class="u-mb-4">
      <progress class="progress ${run.status === "queued" ? "warn" : ""}" max="100" value="${pct}" aria-label="Training progress"></progress>
      <div class="progress-label"><span>${esc(run.status === "queued" ? "Queued — waiting for a worker" : `Step ${p.current_step ?? 0} / ${p.total_steps ?? cfg.max_steps ?? "?"}`)}</span><span>${esc(formatNumber(pct, 1))}%</span></div>
    </div>` : ""}
    <div class="kv">
      <div><span class="kv-key">Run ID</span><span class="u-inline-pair kv-val"><code>${esc(run.run_id)}</code><button class="icon-btn icon-btn-sm" type="button" data-action="copy-text" data-copy="${esc(run.run_id)}" aria-label="Copy run ID">${icon("copy", "icon-sm")}</button></span></div>
      <div><span class="kv-key">Base model</span><span class="kv-val">${esc(run.base_model_name || run.base_model_id)} · ${esc((run.technique || "").toUpperCase())} rank ${esc(String(cfg.lora_rank ?? "—"))}</span></div>
      <div><span class="kv-key">Licences</span><span class="kv-val"><span class="chip">base: ${esc(run.base_model_licence || "unknown")}</span> <span class="chip">dataset: ${esc(run.dataset_licence || "unknown")}</span></span></div>
      <div><span class="kv-key">Dataset</span><span class="kv-val">${esc(run.dataset_name || run.dataset_id)} · <code title="${esc(run.dataset_sha256 || "")}">${esc((run.dataset_sha256 || "").slice(0, 12) || "—")}</code></span></div>
      <div><span class="kv-key">Device</span><span class="kv-val">${esc(hw.device || "—")}${hw.gpu_name ? ` · ${esc(hw.gpu_name)}` : ""}${hw.required_vram_mb ? ` · needs ~${formatNumber(hw.required_vram_mb, 0)} MB VRAM` : ""}</span></div>
      <div><span class="kv-key">Created</span><span class="kv-val">${esc(formatDate(run.created_at))}${run.started_at ? ` · started ${esc(formatDate(run.started_at))}` : ""}${run.finished_at ? ` · finished ${esc(formatDate(run.finished_at))}` : ""}</span></div>
      ${run.adapter_path ? `<div><span class="kv-key">Adapter path</span><span class="u-break-anywhere kv-val">${esc(run.adapter_path)}</span></div>` : ""}
    </div>
    ${blocking.length || warnings.length || missing.length ? `<div class="u-mt-4 callout warn">${icon("alert")}<div>
      <strong>Hardware assessment.</strong>
      ${blocking.length ? `<div class="u-mt-1"><strong>Blocking:</strong> ${esc(blocking.join(" · "))}</div>` : ""}
      ${missing.length ? `<div class="u-mt-1"><strong>Missing packages:</strong> ${esc(missing.join(", "))}</div>` : ""}
      ${warnings.length ? `<div class="u-mt-1">${esc(warnings.join(" · "))}</div>` : ""}
      ${hw.safe_alternative ? `<div class="u-mt-1"><strong>Safe alternative:</strong> ${esc(hw.safe_alternative)}</div>` : ""}
    </div></div>` : hw.safe_alternative && !hw.compatible ? `<div class="u-mt-4 callout warn">${icon("alert")}<div><strong>Not compatible as configured.</strong> ${esc(hw.safe_alternative)}</div></div>` : ""}
    <div class="u-inline-actions u-mt-4">
      <button class="btn btn-sm" type="button" data-action="run-compat" ${state.compatLoading ? "disabled" : ""}>${icon("cpu", "icon-sm")}<span>${state.compatLoading ? "Checking…" : "Re-check hardware for this config"}</span></button>
    </div>
    ${state.compatError ? `<div class="u-mt-3">${errorHTML(state.compatError, { compact: true })}</div>` : ""}
    ${compat ? renderCompatibility(compat) : ""}
    ${m ? `<div class="u-mt-5">
      <p class="u-mb-2 kicker">Final metrics (measured on this run)</p>
      <div class="grid-3">
        <div class="stat"><p class="stat-label">Validation loss</p><p class="stat-value">${m.val_loss == null ? "—" : esc(formatNumber(m.val_loss, 4))}</p><p class="stat-sub">base ${m.base_val_loss == null ? "—" : esc(formatNumber(m.base_val_loss, 4))}</p></div>
        <div class="stat"><p class="stat-label">Validation perplexity</p><p class="stat-value">${m.val_perplexity == null ? "—" : esc(formatNumber(m.val_perplexity, 2))}</p><p class="stat-sub">base ${m.base_val_perplexity == null ? "—" : esc(formatNumber(m.base_val_perplexity, 2))}</p></div>
        <div class="stat ${Number(m.improvement_vs_base) > 0 ? "accent" : ""}"><p class="stat-label">Improvement vs base</p><p class="stat-value">${m.improvement_vs_base == null ? "—" : esc(formatNumber(m.improvement_vs_base * 100, 1)) + "%"}</p><p class="stat-sub">${esc(String(m.steps_completed ?? 0))} steps · ${esc(formatDuration(m.train_seconds || 0))} train · ${esc(formatDuration(m.eval_seconds || 0))} eval</p></div>
      </div>
      <div class="u-mt-3 kv">
        <div><span class="kv-key">Trainable parameters</span><span class="kv-val">${esc(Number(m.trainable_parameters || 0).toLocaleString())}</span></div>
        <div><span class="kv-key">Train / validation examples</span><span class="kv-val">${esc(String(m.train_examples ?? "—"))} / ${esc(String(m.validation_examples ?? "—"))}</span></div>
        <div><span class="kv-key">Tokens seen</span><span class="kv-val">${esc(Number(m.tokens_seen || 0).toLocaleString())}</span></div>
        <div><span class="kv-key">Validation accuracy</span><span class="kv-val">${m.val_accuracy == null ? "—" : esc(formatNumber(m.val_accuracy, 4))} ${m.base_val_accuracy == null ? "" : `(base ${esc(formatNumber(m.base_val_accuracy, 4))})`}</span></div>
      </div>
    </div>` : ""}
    <div class="u-mt-5">
      <div class="u-mb-2 panel-head">
        <div><p class="panel-title">Checkpoints</p></div>
      </div>
      ${state.checkpointsError ? errorHTML(state.checkpointsError, { compact: true }) : state.checkpoints.length ? `<div class="table-wrap"><table class="data">
        <thead><tr><th class="num">Step</th><th class="num">Epoch</th><th>File</th><th class="num">Train loss</th><th class="num">Val loss</th><th class="num">Val acc</th><th>Size</th><th></th></tr></thead>
        <tbody>${state.checkpoints.map((c) => `<tr>
          <td class="num">${esc(String(c.step))} ${c.is_best ? `<span class="badge badge-accent">best</span>` : ""}</td>
          <td class="num">${esc(String(c.epoch))}</td>
          <td><code>${esc(c.filename)}</code></td>
          <td class="num">${esc(formatNumber(c.train_loss, 4))}</td>
          <td class="num">${esc(formatNumber(c.val_loss, 4))}</td>
          <td class="num">${esc(formatNumber(c.val_accuracy, 4))}</td>
          <td class="num">${esc(formatBytes(c.size_bytes))}</td>
          <td><button class="btn btn-sm" type="button" data-action="export-adapter" data-step="${esc(String(c.step))}" ${!canExport || state.busyActions.has(`export-${c.step}`) ? "disabled" : ""}>${icon("download", "icon-sm")}<span>${state.busyActions.has(`export-${c.step}`) ? "Exporting…" : "Export"}</span></button></td>
        </tr>`).join("")}</tbody>
      </table></div>` : emptyHTML("box", "No checkpoints yet", "Checkpoints appear during training. You can export an adapter once the run completes.")}
      ${state.exportError ? `<div class="u-mt-3">${errorHTML(state.exportError, { compact: true })}</div>` : ""}
      ${state.exportResult ? `<div class="u-mt-3 callout ok">${icon("check")}<div>
        <strong>Adapter exported:</strong> <code>${esc(state.exportResult.filename)}</code> · ${esc(formatBytes(state.exportResult.size_bytes))} · SHA-256 <code title="${esc(state.exportResult.sha256)}">${esc(state.exportResult.sha256.slice(0, 16))}…</code>
        <div class="u-mt-1">Base licence ${esc(state.exportResult.base_model_licence || "unknown")} · dataset licence ${esc(state.exportResult.dataset_licence || "unknown")}</div>
        <p class="field-hint">Before sharing this adapter, check both licences and include any required attribution.</p>
        <div class="u-mt-2"><button class="btn btn-sm" type="button" data-action="download-adapter" data-id="${esc(run.run_id)}" data-filename="${esc(state.exportResult.filename)}">${icon("download", "icon-sm")}<span>Download zip</span></button></div>
      </div></div>` : ""}
    </div>
    <div class="u-mt-5">
      <div class="u-mb-2 panel-head">
        <div><p class="panel-title">Training log</p></div>
        <span class="badge">${state.logs.length} lines</span>
      </div>
      ${state.logsError ? errorHTML(state.logsError, { compact: true }) : state.logs.length ? `<div class="log-list">${state.logs.map((l) => `<div class="log-row" data-level="${esc(l.level)}"><span class="log-time">${esc(formatDate(l.created_at).split(", ").pop() || formatDate(l.created_at))}</span><span class="log-step">${esc(String(l.step ?? ""))}</span><span class="log-msg">${esc(l.message)}</span></div>`).join("")}</div>` : emptyHTML("terminal", "No log lines yet", "The worker writes optimisation and evaluation entries here once the run is queued.")}
    </div>
  </div>`;
}

function renderCompatibility(c) {
  return `<div class="u-mt-3 callout ${c.compatible ? "ok" : "warn"}">${icon(c.compatible ? "check" : "alert")}<div>
    <strong>${c.compatible ? "Compatible" : "Not compatible"}</strong> — ${esc((c.technique || "").toUpperCase())} on ${esc(c.base_model_id)} via ${esc(c.backend)} on ${esc(c.device)}.
    ${c.required_vram_mb ? ` Estimated VRAM requirement ~${esc(formatNumber(c.required_vram_mb, 0))} MB${c.gpu_vram_free_mb ? ` (free ${esc(formatNumber(c.gpu_vram_free_mb, 0))} MB)` : ""}.` : ""}
    ${(c.blocking_reasons || []).length ? `<div class="u-mt-1"><strong>Blocking:</strong> ${esc(c.blocking_reasons.join(" · "))}</div>` : ""}
    ${(c.missing_packages || []).length ? `<div class="u-mt-1"><strong>Missing packages:</strong> ${esc(c.missing_packages.join(", "))}</div>` : ""}
    ${(c.warnings || []).length ? `<div class="u-mt-1">${esc(c.warnings.join(" · "))}</div>` : ""}
    ${c.safe_alternative && !c.compatible ? `<div class="u-mt-1"><strong>Safe alternative:</strong> ${esc(c.safe_alternative)}</div>` : ""}
  </div></div>`;
}

function renderRunsTab() {
  if (state.runsError) return errorHTML(state.runsError, { retry: "training-load" });
  const rows = state.runs.map((r) => `<tr${r.run_id === state.selectedRunId ? ' class="u-inset"' : ""}>
      <td><button class="btn btn-sm" type="button" data-action="select-run" data-id="${esc(r.run_id)}" aria-pressed="${r.run_id === state.selectedRunId}"><strong>${esc(r.name)}</strong></button><br><span class="field-hint"><code>${esc(r.run_id)}</code></span></td>
      <td>${esc(r.base_model_name || r.base_model_id)}<br><span class="field-hint">${esc((r.technique || "").toUpperCase())} · r=${esc(String(r.config?.lora_rank ?? "—"))}</span></td>
      <td>${pill(r.status)}</td>
      <td>${esc(formatDate(r.created_at))}${r.finished_at ? `<br><span class="field-hint">finished ${esc(formatDate(r.finished_at))}</span>` : ""}</td>
      <td><div class="u-tight-actions">
        <button class="btn btn-sm" type="button" data-action="select-run" data-id="${esc(r.run_id)}">${icon("file", "icon-sm")}<span>Inspect</span></button>
        ${r.status === "planned" ? `<button class="btn btn-accent btn-sm" type="button" data-action="start-run-row" data-id="${esc(r.run_id)}">${icon("play", "icon-sm")}<span>Start</span></button>` : ""}
      </div></td>
    </tr>`).join("");
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="panel-title">Training runs</p></div>
      <button class="btn btn-accent" type="button" data-action="create-run">${icon("plus", "icon-sm")}<span>Plan a run</span></button>
    </div>
    ${state.runsLoading ? skeletonPanel(4) : rows ? `<div class="table-wrap"><table class="data">
      <thead><tr><th>Run</th><th>Base model</th><th>Status</th><th>Created</th><th>Actions</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>` : emptyHTML("flask", "No training runs yet", state.datasets.length ? "Plan a run against a registered dataset. It stays planned until you explicitly start it." : "Register a small dataset first, then plan a LoRA run against the built-in tiny demonstrator.", `<button class="btn btn-accent" type="button" data-action="${state.datasets.length ? "create-run" : "register-dataset"}">${icon("plus", "icon-sm")}<span>${state.datasets.length ? "Plan the first run" : "Register a dataset"}</span></button>`)}
  </div>
  ${state.selectedRunId || state.runLoading || state.runError ? renderRunDetail() : ""}`;
}

function renderCompareTab() {
  const candidates = state.runs.filter((r) => r.status === "completed");
  const list = candidates.length
    ? `<div class="table-wrap"><table class="data">
        <thead><tr><th>Compare</th><th>Run</th><th>Base model</th><th class="num">Val loss</th><th class="num">Val accuracy</th><th>Dataset</th></tr></thead>
        <tbody>${candidates.map((r) => `<tr>
          <td><input type="checkbox" data-action="compare-toggle" data-id="${esc(r.run_id)}" aria-label="Select ${esc(r.name)} for comparison" ${state.compareSelection.has(r.run_id) ? "checked" : ""} class="u-checkbox-lg"></td>
          <td><strong>${esc(r.name)}</strong><br><span class="field-hint"><code>${esc(r.run_id)}</code></span></td>
          <td>${esc(r.base_model_name || r.base_model_id)} · ${esc((r.technique || "").toUpperCase())}</td>
          <td class="num">${r.metrics && r.metrics.val_loss != null ? esc(formatNumber(r.metrics.val_loss, 4)) : "—"}</td>
          <td class="num">${r.metrics && r.metrics.val_accuracy != null ? esc(formatNumber(r.metrics.val_accuracy, 4)) : "—"}</td>
          <td><code>${esc((r.dataset_sha256 || "").slice(0, 12) || "—")}</code></td>
        </tr>`).join("")}</tbody>
      </table></div>`
    : emptyHTML("gauge", "No completed runs to compare", "Finish at least two runs on the same dataset to compare their validation metrics side by side.");
  const res = state.compareResult;
  let resultHTML = "";
  if (state.compareError) {
    resultHTML = `<div class="u-mt-4">${state.compareError.status ? errorHTML(state.compareError) : `<div class="callout danger">${icon("alert")}<div>${esc(state.compareError.message || "Comparison failed.")}</div></div>`}</div>`;
  } else if (state.compareLoading) {
    resultHTML = `<div class="u-mt-4">${skeletonPanel(4)}</div>`;
  } else if (res) {
    resultHTML = `<div class="u-mt-5">
      <div class="callout ${res.comparable ? "ok" : "warn"}">${icon(res.comparable ? "check" : "alert")}<div>
        <strong>${res.comparable ? "Runs are comparable" : "Runs are not directly comparable"}</strong> — ${esc(res.reason || "Same dataset checksum and evaluation protocol.")}
        <div class="u-mt-1">Dataset <code>${esc(res.dataset_id || "—")}</code> · sha256 <code>${esc((res.dataset_sha256 || "").slice(0, 16) || "—")}</code> · ${esc(res.evaluation || "")}${res.best_run_id ? ` · best: <code>${esc(res.best_run_id)}</code>` : ""}</div>
      </div></div>
      ${res.rows && res.rows.length ? `<div class="u-mt-3 table-wrap"><table class="data">
        <thead><tr><th>Run</th><th>Base model</th><th>Technique</th><th>Status</th><th class="num">Base val loss</th><th class="num">Val loss</th><th class="num">Perplexity</th><th class="num">Val acc</th><th class="num">Improvement</th><th class="num">Trainable params</th><th class="num">Train time</th></tr></thead>
        <tbody>${res.rows.map((r) => `<tr>
          <td><strong>${esc(r.name)}</strong>${r.run_id === res.best_run_id ? ` <span class="badge badge-accent">best</span>` : ""}<br><span class="field-hint"><code>${esc(r.run_id)}</code></span></td>
          <td>${esc(r.base_model_name || r.base_model_id)}</td>
          <td>${esc((r.technique || "").toUpperCase())} · rank ${esc(String(r.lora_rank))}</td>
          <td>${pill(r.status)}</td>
          <td class="num">${r.base_val_loss == null ? "—" : esc(formatNumber(r.base_val_loss, 4))}</td>
          <td class="num">${r.val_loss == null ? "—" : esc(formatNumber(r.val_loss, 4))}</td>
          <td class="num">${r.val_perplexity == null ? "—" : esc(formatNumber(r.val_perplexity, 2))}</td>
          <td class="num">${r.val_accuracy == null ? "—" : esc(formatNumber(r.val_accuracy, 4))}</td>
          <td class="num">${r.improvement_vs_base == null ? "—" : esc(formatNumber(r.improvement_vs_base * 100, 1)) + "%"}</td>
          <td class="num">${esc(Number(r.trainable_parameters || 0).toLocaleString())}</td>
          <td class="num">${esc(formatDuration(r.train_seconds || 0))}</td>
        </tr>`).join("")}</tbody>
      </table></div>` : ""}
    </div>`;
  }
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="panel-title">Compare completed runs</p></div>
      <button class="btn btn-accent" type="button" data-action="run-compare" ${state.compareLoading ? "disabled" : ""}>${icon("gauge", "icon-sm")}<span>${state.compareLoading ? "Comparing…" : `Compare selected (${state.compareSelection.size})`}</span></button>
    </div>
    ${list}
    <p class="u-mt-3 field-hint">Comparison requires runs trained on the same dataset checksum. Rows are ordered as returned by the engine.</p>
    ${resultHTML}
  </div>`;
}

function render() {
  if (!section) return;
  const root = section.querySelector("#training-root");
  if (!root) return;
  const tabs = [["runs", "Runs"], ["datasets", "Datasets"], ["compare", "Compare"]];
  let body = "";
  if (state.tab === "datasets") body = renderDatasetsTab();
  else if (state.tab === "compare") body = renderCompareTab();
  else body = renderRunsTab();
  root.innerHTML = `
    ${renderStatus()}
    <div class="u-compact-panel panel">
      <div class="u-mb-0 u-align-center panel-head">
        <div><p class="u-m-0 kicker">Training laboratory</p></div>
        <div class="segmented" role="group" aria-label="Training sections">
          ${tabs.map(([key, label]) => `<button type="button" data-action="set-tab" data-tab="${key}" aria-pressed="${state.tab === key}">${esc(label)}</button>`).join("")}
        </div>
      </div>
    </div>
    ${body}`;
  const baseSelect = root.querySelector("#run-base");
  const techSelect = root.querySelector("#run-technique");
  if (baseSelect || techSelect) {
    // no-op: run form lives in a modal
  }
}

/* ---------- events ---------- */
function bind() {
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "training-load" || action === "refresh-training") await loadAll();
    else if (action === "set-tab") {
      state.tab = btn.dataset.tab;
      render();
    } else if (action === "register-dataset") openRegisterDataset();
    else if (action === "preview-dataset") openPreview(btn.dataset.id);
    else if (action === "validate-dataset") await validateDataset(btn.dataset.id);
    else if (action === "dataset-rights") await reviewDataset(btn.dataset.id);
    else if (action === "create-run") openCreateRun();
    else if (action === "select-run") await selectRun(btn.dataset.id);
    else if (action === "run-refresh") await loadRunDetail(state.selectedRunId);
    else if (action === "run-compat") await checkCompatibility();
    else if (action === "start-run") await startRun(state.run);
    else if (action === "start-run-row") await startRun(findRun(btn.dataset.id));
    else if (action === "export-adapter") {
      const raw = btn.dataset.step;
      await exportAdapter(state.run, raw === "" ? null : Number(raw));
    } else if (action === "download-adapter") {
      const { id, filename } = btn.dataset;
      await downloadExport(btn, `/api/v1/training/runs/${encodeURIComponent(id)}/export/${encodeURIComponent(filename)}`,
        { owner_id: owner() }, filename);
    } else if (action === "run-compare") await runCompare();
    else if (action === "copy-text") {
      await copyText(btn.dataset.copy || "");
    }
  });
  section.addEventListener("change", (event) => {
    const box = event.target.closest('[data-action="compare-toggle"]');
    if (!box) return;
    if (box.checked) state.compareSelection.add(box.dataset.id);
    else state.compareSelection.delete(box.dataset.id);
    render();
  });
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  bind();
  await loadAll();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  await loadAll();
}
