import { changeLoadedModel, loadControl, runtimeSnapshot } from "./models.js";
import {
  esc, icon, pill, errorHTML, skeletonPanel, skeletonCards, emptyHTML,
  formatNumber, formatDuration, formatDate, formatBytes, formatMs, titleCase, setBusy,
} from "../ui.js";

let section;
let ctxRef;
let pending = false;

function meter(percent, label, warnAt = 85) {
  if (percent == null || !Number.isFinite(Number(percent))) return "";
  const value = Math.max(0, Math.min(100, Number(percent)));
  const tone = value >= warnAt ? "warn" : "";
  return `<div>
    <progress class="progress ${tone}" max="100" value="${value}" aria-label="${esc(label)}"></progress>
    <div class="progress-label"><span>${esc(label)}</span><span>${formatNumber(value, 1)}%</span></div>
  </div>`;
}

function renderStatus(snapshot) {
  const host = section.querySelector("#dash-status");
  const { health, runtime, inference, errors, models, loadedAt } = ctxRef.global;
  if (!health && !runtime && !inference && !models) {
    host.innerHTML = errors.health ? errorHTML(errors.health, { retry: "dashboard" }) : skeletonPanel(5);
    return;
  }
  const { loaded, current, available, ready, transition } = snapshot;
  const stats = inference?.last_generation;
  const device = loaded ? inference?.device || runtime?.device : null;
  const installed = models?.models.filter((m) => m.installed).length;
  const backend = inference?.backend || runtime?.backend;
  const issue = !runtime ? errors.runtime?.message || "Cannot confirm the runtime status."
    : !available ? runtime.backend_reason || inference?.backend_reason || "The inference backend is unavailable."
    : runtime.runtime_error;
  const status = issue ? pill("error", "Check runtime")
    : transition ? pill(transition.state)
    : ready ? pill("ready", "Ready for chat")
    : loaded ? pill("pending", "Inference pending")
    : pill("neutral", "Idle");
  const title = current?.display_name || loaded || transition?.display_name || (runtime ? "No model loaded" : "Runtime unavailable");
  const detail = issue || (transition ? "Wait for the model operation to finish, then refresh."
    : ready ? [backend, device?.toUpperCase(), current?.quantization].filter(Boolean).join(" · ")
    : loaded ? "The model is loaded. Refresh the runtime to confirm it can generate."
    : installed ? "Load an installed model to start a conversation." : "Open the model catalog to choose a download.");
  const checks = Object.entries(health?.checks || {}).map(([name, check]) => {
    const label = titleCase(name);
    if (check.status === "ok") return `<span title="${esc(check.detail)}">${icon("check", "icon-sm")} ${esc(label)}</span>`;
    return `<span class="badge ${check.status === "degraded" ? "badge-warn" : "badge-danger"}" title="${esc(check.detail)}">${esc(label)} · ${esc(check.status)}</span>`;
  }).join("");

  host.innerHTML = `
    <section class="panel panel-raised runtime-overview">
      <div class="panel-head">
        <div>
          ${status}
          <h3 class="runtime-title">${esc(title)}</h3>
          <p class="hint">${esc(detail)}</p>
        </div>
        <div class="chips runtime-actions">
          ${ready ? `<a class="btn btn-primary" href="#/playground">${icon("terminal")} Open playground</a>` : ""}
          <a class="btn ${ready || issue ? "" : "btn-primary"}" href="#/models">${icon("box")} Manage models</a>
          ${issue ? `<a class="btn" href="#/settings">${icon("settings")} Check settings</a>` : ""}
        </div>
      </div>
      <div class="grid-4">
        <div class="stat">
          <p class="stat-label">Installed models</p>
          <p class="stat-value">${formatNumber(installed, 0)}</p>
          <p class="stat-sub">${models ? `${formatNumber(models.count, 0)} in the catalog` : "Catalog unavailable"}</p>
        </div>
        <div class="stat">
          <p class="stat-label">Last response</p>
          <p class="stat-value">${formatMs(stats?.duration_ms)}</p>
          <p class="stat-sub">${stats?.completion_tokens != null ? `${formatNumber(stats.completion_tokens, 0)} output tokens` : !inference ? "Metrics unavailable" : !stats ? "No generations yet" : "Token count unavailable"}</p>
        </div>
        <div class="stat">
          <p class="stat-label">Generation speed</p>
          <p class="stat-value">${formatNumber(stats?.tokens_per_second, 1)}</p>
          <p class="stat-sub">Tokens per second · last response</p>
        </div>
        <div class="stat">
          <p class="stat-label">Server uptime</p>
          <p class="stat-value">${formatDuration(health?.uptime_seconds)}</p>
          <p class="stat-sub">${health ? `${esc(health.app_name)} v${esc(health.version)} · ${health.status === "ok" ? "Online" : esc(titleCase(health.status))}` : "Health unavailable"}</p>
        </div>
      </div>
      <div class="tape-meta">${checks}<span>Updated ${esc(formatDate(loadedAt))}</span></div>
    </section>
    ${errors.health ? errorHTML(errors.health, { retry: "dashboard", compact: true }) : ""}`;
}

function renderHardware() {
  const host = section.querySelector("#dash-hardware");
  const { hardware, errors, runtime } = ctxRef.global;
  if (!hardware) {
    host.innerHTML = errors.hardware ? errorHTML(errors.hardware, { retry: "dashboard" }) : skeletonCards(3);
    return;
  }
  const { cpu, memory, disk, gpu } = hardware;
  const devices = gpu.devices || [];
  const gpuHtml = gpu.available && devices.length ? devices.map((dev) => {
    const usage = dev.vram_used_mb == null ? null : 100 * dev.vram_used_mb / dev.vram_total_mb;
    const details = [
      `${formatBytes(dev.vram_total_mb * 1024 ** 2)} VRAM`,
      dev.temperature_c == null ? "" : `${dev.temperature_c} °C`,
      dev.utilization_percent == null ? "" : `${dev.utilization_percent}% utilization`,
    ];
    return `<div class="stat">
      <p class="stat-label">GPU${devices.length > 1 ? ` ${esc(dev.index)}` : ""}</p>
      <p class="u-text-md stat-value">${esc(dev.name)}</p>
      <p class="stat-sub">${esc(details.filter(Boolean).join(" · "))}</p>
      ${usage == null ? "" : `<div class="u-mt-3">${meter(usage, "VRAM in use", 90)}</div>`}
    </div>`;
  }).join("") : `<div class="stat">
    <p class="stat-label">GPU</p>
    <p class="u-text-md stat-value">No GPU reported</p>
    <p class="stat-sub">${esc(gpu.reason || "GPU measurements are unavailable.")}</p>
  </div>`;
  host.innerHTML = `
    <div class="grid-4">
      <div class="stat">
        <p class="stat-label">CPU</p>
        <p class="u-break-anywhere u-text-md stat-value">${esc(cpu.model || "Unknown processor")}</p>
        <p class="stat-sub">${formatNumber(cpu.logical_cores, 0)} logical cores${cpu.physical_cores ? ` · ${formatNumber(cpu.physical_cores, 0)} physical` : ""}</p>
      </div>
      ${gpuHtml}
      <div class="stat ${memory.used_percent >= 85 ? "warn" : ""}">
        <p class="stat-label">Available RAM</p>
        <p class="stat-value">${formatNumber(memory.available_gb, 1)} GB</p>
        <p class="stat-sub">${formatNumber(memory.total_gb, 1)} GB total</p>
        <div class="u-mt-3">${meter(memory.used_percent, "RAM in use")}</div>
      </div>
      <div class="stat ${disk.used_percent >= 90 ? "warn" : ""}">
        <p class="stat-label">Free disk space</p>
        <p class="stat-value">${formatNumber(disk.free_gb, 1)} GB</p>
        <p class="stat-sub">${formatNumber(disk.total_gb, 1)} GB total</p>
        <div class="u-mt-3">${meter(disk.used_percent, "Disk in use", 90)}</div>
      </div>
    </div>
    <div class="tape-meta">
      <span>${esc(hardware.os.system)} ${esc(hardware.os.release)}</span>
      <span>Python ${esc(hardware.python.version)}</span>
      <span>PyTorch ${hardware.torch.installed ? esc(hardware.torch.version) : "not installed"}</span>
      ${runtime && gpu.available ? `<span>GPU offload ${runtime.gpu_offload ? "active" : runtime.supports_gpu_offload ? "inactive" : "unsupported by this backend"}</span>` : ""}
      <span>Captured ${esc(formatDate(hardware.captured_at))}</span>
    </div>`;
}

function renderModels(snapshot) {
  const host = section.querySelector("#dash-models");
  const { models, errors } = ctxRef.global;
  if (!models) {
    host.innerHTML = errors.models ? errorHTML(errors.models, { retry: "dashboard" }) : skeletonPanel(4);
    return;
  }
  const list = models.models.filter((m) => m.installed || m.state !== "not_installed");
  if (!list.length) {
    host.innerHTML = emptyHTML("box", "No models installed", "Choose a model from the catalog and download its files before loading it.", `<a class="btn btn-sm" href="#/models">Browse models</a>`);
    return;
  }
  const rows = list.map((m) => {
    const label = m.state === "downloading" ? "View progress" : "Manage";
    const action = loadControl(m, snapshot) || `<a class="btn btn-sm" href="#/models">${label}</a>`;
    const status = m.state === "ready" && !(snapshot.ready && m.model_id === snapshot.loaded)
      ? pill("pending", "Check runtime") : pill(m.state);
    const error = m.error_message || (m.state === "error" && m.detail);
    return `<tr>
      <td><strong>${esc(m.display_name || m.model_id)}</strong><div class="hint">${esc(m.quantization)} · ${esc(m.licence_spdx)}</div></td>
      <td>${status}${error ? `<div class="field-error">${esc(error)}</div>` : ""}</td>
      <td class="num">${formatBytes(m.size_bytes)}</td>
      <td class="num">${action}</td>
    </tr>`;
  });
  host.innerHTML = `<div class="table-wrap">
    <table class="data">
      <thead><tr><th>Model</th><th>State</th><th class="num">Size</th><th class="num">Action</th></tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table>
  </div>`;
}

function renderQuick() {
  const links = [
    ["memory", "memory", "Conversation memory", "Find past messages and review saved context."],
    ["knowledge", "book", "Knowledge base", "Add documents and test retrieval."],
    ["evaluation", "flask", "Evaluation lab", "Compare model runs and review quality scores."],
  ];
  section.querySelector("#dash-availability").innerHTML = `<nav class="grid-3" aria-label="Studio shortcuts">
    ${links.map(([route, glyph, title, description]) => `<a class="tool-card" href="#/${route}">
      <h4>${icon(glyph)} ${title} ${icon("chevron", "icon-sm")}</h4>
      <p>${description}</p>
    </a>`).join("")}
  </nav>`;
}

function renderAll() {
  if (section.hidden) return;
  const snapshot = runtimeSnapshot(ctxRef.global);
  renderStatus(snapshot);
  renderHardware();
  renderModels(snapshot);
}

async function onClick(event) {
  const button = event.target.closest("[data-action], [data-retry]");
  if (!button || button.disabled || pending) return;
  const action = button.dataset.action;
  pending = true;
  const controls = section.querySelectorAll("button:enabled");
  controls.forEach((control) => { control.disabled = true; });
  try {
    if (action === "load" || action === "unload") {
      setBusy(button, true, action === "load" ? "Loading…" : "Unloading…");
      await changeLoadedModel(button.dataset.id, action, ctxRef);
    } else {
      setBusy(button, true, "Refreshing…");
      await ctxRef.refreshGlobal({ quiet: true });
    }
  } finally {
    pending = false;
    controls.forEach((control) => { control.disabled = false; });
    setBusy(button, false);
  }
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  section.querySelector("#dash-status").innerHTML = skeletonPanel(5);
  section.querySelector("#dash-hardware").innerHTML = skeletonCards(3);
  section.querySelector("#dash-models").innerHTML = skeletonPanel(4);
  renderQuick();
  section.addEventListener("click", onClick);
  window.addEventListener("mie:global", renderAll);
  await ctx.refreshGlobal({ quiet: true });
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  await ctx.refreshGlobal({ quiet: true });
}
