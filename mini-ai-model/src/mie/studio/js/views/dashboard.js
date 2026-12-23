import { api } from "../api.js";
import {
  esc, icon, pill, errorHTML, skeletonPanel, skeletonCards, emptyHTML,
  formatNumber, formatDuration, formatDate, formatBytes, titleCase, statusClass, setBusy, toast,
} from "../ui.js";

let section;
let ctxRef;

function pct(value) {
  const n = Number(value);
  return Number.isFinite(n) ? Math.max(0, Math.min(100, n)) : 0;
}

function meter(percent, label, warnAt = 85) {
  const value = pct(percent);
  const tone = value >= warnAt ? "warn" : "";
  return `<div>
    <div class="progress ${tone}" role="img" aria-label="${esc(label)}: ${formatNumber(value, 1)} percent used">
      <div class="progress-bar" style="width:${value}%"></div>
    </div>
    <div class="progress-label"><span>${esc(label)}</span><span>${formatNumber(value, 1)}%</span></div>
  </div>`;
}

function renderStatus() {
  const host = section.querySelector("#dash-status");
  const g = ctxRef.global;
  if (!g.health && !g.runtime && g.errors.health) {
    host.innerHTML = errorHTML(g.errors.health, { retry: "dashboard" });
    return;
  }
  if (!g.health) {
    host.innerHTML = `<div class="grid-2">${skeletonPanel(5)}${skeletonPanel(5)}</div>`;
    return;
  }
  const health = g.health;
  const runtime = g.runtime;
  const inference = g.inference;
  const models = g.models;
  const checks = health.checks || {};
  const loaded = (models && models.loaded_model) || (inference && inference.loaded_model) || (runtime && runtime.loaded_model) || null;
  const backendAvailable = inference ? inference.backend_available : null;

  const checkHtml = Object.entries(checks)
    .map(([name, check]) => `<span class="badge ${check.status === "ok" ? "badge-ok" : "badge-danger"}" title="${esc(check.detail || "")}">${icon(check.status === "ok" ? "check" : "alert", "icon-sm")}${esc(titleCase(name))}</span>`)
    .join("");

  host.innerHTML = `
    <div class="panel panel-raised">
      <div class="panel-head">
        <div>
          <p class="kicker">GET /health · ${esc(health.environment || "local")}</p>
          <p class="panel-title">${esc(health.app_name || "MIE API")} <span class="badge badge-accent">v${esc(health.version || "?")}</span></p>
        </div>
        <div class="chips">${checkHtml || pill(health.status, health.status)}</div>
      </div>
      <div class="grid-4">
        <div class="stat accent">
          <p class="stat-label">API status</p>
          <p class="stat-value">${esc(titleCase(health.status))}</p>
          <p class="stat-sub">checked ${esc(formatDate(health.checked_at))}</p>
        </div>
        <div class="stat">
          <p class="stat-label">Uptime</p>
          <p class="stat-value">${esc(formatDuration(health.uptime_seconds))}</p>
          <p class="stat-sub">since ${esc(formatDate(health.started_at))}</p>
        </div>
        <div class="stat ${loaded ? "accent" : "warn"}">
          <p class="stat-label">Loaded model</p>
          <p class="stat-value" style="font-size:var(--fs-md);overflow-wrap:anywhere">${esc(loaded || "None loaded")}</p>
          <p class="stat-sub">${models ? `${models.count} model${models.count === 1 ? "" : "s"} registered` : "registry unavailable"}</p>
        </div>
        <div class="stat ${backendAvailable === false ? "danger" : backendAvailable ? "accent" : ""}">
          <p class="stat-label">Inference backend</p>
          <p class="stat-value" style="font-size:var(--fs-md)">${inference ? esc(backendAvailable ? inference.backend : "Unavailable") : "—"}</p>
          <p class="stat-sub">${esc(inference ? inference.backend_reason || "reported ready" : "status not loaded")}</p>
        </div>
      </div>
      <div class="callout ${g.errors.runtime ? "danger" : "accent"}" style="margin-top:var(--s4)">
        ${icon(g.errors.runtime ? "alert" : "info")}
        <div>
          ${g.errors.runtime
            ? `<strong>Runtime status unavailable.</strong> ${esc(g.errors.runtime.message)}`
            : loaded
              ? `<strong>Engine ready.</strong> ${esc(loaded)} is loaded${runtime ? ` on ${esc(runtime.device || "auto device")} with ${esc(String(runtime.threads ?? "—"))} threads` : ""}. <a href="#/playground">Stream a prompt →</a>`
              : `<strong>No model is loaded.</strong> Generation and planning will return a clear error until one is loaded. <a href="#/models">Open Model Manager →</a>`}
        </div>
      </div>
    </div>`;
}

function renderHardware() {
  const host = section.querySelector("#dash-hardware");
  const g = ctxRef.global;
  if (g.errors.hardware) {
    host.innerHTML = errorHTML(g.errors.hardware, { retry: "dashboard" });
    return;
  }
  if (!g.hardware) {
    host.innerHTML = skeletonCards(3);
    return;
  }
  const hw = g.hardware;
  const cpu = hw.cpu || {};
  const mem = hw.memory || {};
  const disk = hw.disk || {};
  const gpu = hw.gpu || {};
  const devices = Array.isArray(gpu.devices) ? gpu.devices : [];
  const gpuHtml = gpu.available && devices.length
    ? `<div class="grid-2">${devices
        .map((dev) => {
          const used = Number(dev.vram_used_mb) || 0;
          const total = Number(dev.vram_total_mb) || 0;
          const ratio = total ? (used / total) * 100 : 0;
          return `<div class="stat">
            <p class="stat-label">GPU ${esc(String(dev.index ?? 0))}</p>
            <p class="stat-value" style="font-size:var(--fs-md)">${esc(dev.name || "GPU")}</p>
            <p class="stat-sub">${formatBytes(used * 1024 * 1024)} used of ${formatBytes(total * 1024 * 1024)} · driver ${esc(dev.driver_version || "—")}${dev.temperature_c !== null && dev.temperature_c !== undefined ? ` · ${esc(String(dev.temperature_c))} °C` : ""}${dev.utilization_percent !== null && dev.utilization_percent !== undefined ? ` · ${esc(String(dev.utilization_percent))}% util` : ""}</p>
            <div style="margin-top:var(--s3)">${meter(ratio, "VRAM", 90)}</div>
          </div>`;
        })
        .join("")}</div>`
    : `<div class="callout warn">${icon("alert")}<div><strong>No usable GPU reported.</strong> ${esc(gpu.reason || "The hardware probe did not return a GPU device. CPU inference may still work.")}</div></div>`;

  host.innerHTML = `
    <div class="grid-3">
      <div class="stat">
        <p class="stat-label">CPU</p>
        <p class="stat-value" style="font-size:var(--fs-md);overflow-wrap:anywhere">${esc(cpu.model || "Unknown processor")}</p>
        <p class="stat-sub">${esc(String(cpu.logical_cores ?? "—"))} logical cores${cpu.physical_cores ? ` · ${esc(String(cpu.physical_cores))} physical` : ""}</p>
        <div class="tape-meta"><span>OS <strong>${esc(`${hw.os?.system || ""} ${hw.os?.release || ""}`.trim() || "—")}</strong></span><span>Python <strong>${esc(hw.python?.version || "—")}</strong></span></div>
      </div>
      <div class="stat ${Number(mem.used_percent) >= 85 ? "warn" : ""}">
        <p class="stat-label">System memory</p>
        <p class="stat-value">${esc(formatNumber(mem.available_gb, 2))} <span style="font-size:var(--fs-sm);color:var(--muted)">GB free</span></p>
        <p class="stat-sub">${esc(formatNumber(mem.total_gb, 2))} GB total</p>
        <div style="margin-top:var(--s3)">${meter(mem.used_percent, "RAM in use", 85)}</div>
      </div>
      <div class="stat ${Number(disk.used_percent) >= 90 ? "warn" : ""}">
        <p class="stat-label">Model storage disk</p>
        <p class="stat-value">${esc(formatNumber(disk.free_gb, 1))} <span style="font-size:var(--fs-sm);color:var(--muted)">GB free</span></p>
        <p class="stat-sub">${esc(formatNumber(disk.total_gb, 1))} GB total</p>
        <div style="margin-top:var(--s3)">${meter(disk.used_percent, "Disk in use", 90)}</div>
      </div>
    </div>
    <div style="margin-top:var(--s4)">${gpuHtml}</div>
    <p class="hint" style="margin-top:var(--s3)">Captured ${esc(formatDate(hw.captured_at))} · PyTorch ${hw.torch?.installed ? `installed ${esc(hw.torch.version || "")}` : "not installed"}${hw.torch?.cuda_available !== null && hw.torch?.cuda_available !== undefined ? ` · CUDA ${hw.torch.cuda_available ? "available" : "unavailable"}` : ""}</p>`;
}

function renderModels() {
  const host = section.querySelector("#dash-models");
  const g = ctxRef.global;
  if (g.errors.models) {
    host.innerHTML = errorHTML(g.errors.models, { retry: "dashboard" });
    return;
  }
  if (!g.models) {
    host.innerHTML = skeletonPanel(4);
    return;
  }
  const list = Array.isArray(g.models.models) ? g.models.models : [];
  if (!list.length) {
    host.innerHTML = emptyHTML("box", "No models registered", "The registry returned zero models. Add a GGUF file to the model folder, then run discovery in Model Manager.", `<a class="btn btn-sm" href="#/models">Open Model Manager</a>`);
    return;
  }
  host.innerHTML = `
    <div class="table-wrap">
      <table class="data">
        <thead><tr><th>Model</th><th>State</th><th>Size</th><th>Licence</th><th class="num">Action</th></tr></thead>
        <tbody>
          ${list
            .map((m) => `<tr>
              <td><div class="mono" style="color:var(--heading)">${esc(m.display_name || m.model_id)}</div><div class="chip" style="margin-top:4px">${esc(m.model_id)}</div></td>
              <td>${pill(m.state)}${m.error_message ? `<div class="field-error">${esc(m.error_message)}</div>` : ""}</td>
              <td class="num">${esc(formatBytes(m.size_bytes))}</td>
              <td>${esc(m.licence_spdx || "unspecified")}</td>
              <td class="num"><button class="btn btn-sm ${m.state === "ready" ? "" : "btn-primary"}" type="button" data-action="${m.state === "ready" ? "unload" : "load"}" data-model="${esc(m.model_id)}" ${["loading", "unloading", "downloading"].includes(m.state) ? "disabled" : ""}>${m.state === "ready" ? "Unload" : m.installed ? "Load" : "Not installed"}</button></td>
            </tr>`)
            .join("")}
        </tbody>
      </table>
    </div>`;
}

function renderQuick() {
  const host = section.querySelector("#dash-availability");
  const g = ctxRef.global;
  const loaded = (g.models && g.models.loaded_model) || (g.inference && g.inference.loaded_model) || null;
  const backendOk = g.inference && g.inference.backend_available;
  host.innerHTML = `
    <div class="panel" style="margin-top:var(--s5)">
      <div class="panel-head">
        <div><p class="kicker">Next step</p><p class="panel-title">Work from the live runtime</p></div>
        <span class="hint">${g.loadedAt ? `Refreshed ${esc(formatDate(g.loadedAt))}` : ""}</span>
      </div>
      <div class="grid-3">
        <a class="tool-card" href="#/playground" style="text-decoration:none">
          <h4>${icon("terminal", "icon-sm")} AI Playground</h4>
          <p>${loaded ? `Stream from ${esc(loaded)} with live token and latency readouts.` : backendOk ? "Backend is ready. Load a model, then stream a prompt." : "Inference backend is unavailable. Open to see the reported reason."}</p>
          <span class="badge ${loaded ? "badge-accent" : backendOk ? "badge-info" : "badge-warn"}">${loaded ? "ready to stream" : backendOk ? "model needed" : "backend unavailable"}</span>
        </a>
        <a class="tool-card" href="#/knowledge" style="text-decoration:none">
          <h4>${icon("book", "icon-sm")} Knowledge Base</h4>
          <p>Upload a PDF, Markdown, TXT, DOCX or CSV file, then test retrieval and inspect source passages.</p>
          <span class="badge badge-info">grounded answers</span>
        </a>
        <a class="tool-card" href="#/tasks" style="text-decoration:none">
          <h4>${icon("list", "icon-sm")} Task Planner</h4>
          <p>Ask the loaded model for a validated, step-by-step plan and follow the queue status.</p>
          <span class="badge ${loaded ? "badge-accent" : "badge-warn"}">${loaded ? "planner ready" : "needs loaded model"}</span>
        </a>
      </div>
    </div>`;
}

function renderAll() {
  renderStatus();
  renderHardware();
  renderModels();
  renderQuick();
}

async function actOnModel(button, action) {
  const modelId = button.dataset.model;
  const label = action === "load" ? "Loading model…" : "Unloading…";
  setBusy(button, true, label);
  try {
    const result = await api(`/api/v1/models/${encodeURIComponent(modelId)}/${action}`, { method: "POST", body: {} });
    toast(action === "load" ? "Model loaded" : "Model unloaded", {
      tone: "ok",
      sub: action === "load" ? `${result.loaded ? "Ready" : result.state} · ${result.loader || "local loader"}` : `${modelId} · ${result.state}`,
    });
    await ctxRef.refreshGlobal({ quiet: true });
  } catch (err) {
    toast(`Could not ${action} ${modelId}`, { tone: "error", sub: err.message });
    setBusy(button, false);
  }
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  section.querySelector("#dash-status").innerHTML = `<div class="grid-2">${skeletonPanel(5)}${skeletonPanel(5)}</div>`;
  section.querySelector("#dash-hardware").innerHTML = skeletonCards(3);
  section.querySelector("#dash-models").innerHTML = skeletonPanel(4);
  section.querySelector("#dash-availability").innerHTML = "";
  if (!section.dataset.bound) {
    section.dataset.bound = "1";
    section.addEventListener("click", async (event) => {
      const refresh = event.target.closest('[data-action="refresh-dashboard"]');
      if (refresh) {
        setBusy(refresh, true, "Refreshing…");
        await ctxRef.refreshGlobal({ quiet: true });
        setBusy(refresh, false);
        return;
      }
      const retry = event.target.closest("[data-retry]");
      if (retry) {
        await ctxRef.refreshGlobal({ quiet: true });
        return;
      }
      const modelBtn = event.target.closest("[data-action='load'], [data-action='unload']");
      if (modelBtn) await actOnModel(modelBtn, modelBtn.dataset.action);
    });
    window.addEventListener("mie:global", () => {
      if (!section || section.hidden) return;
      renderAll();
    });
  }
  await ctx.refreshGlobal({ quiet: true });
  renderAll();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  await ctx.refreshGlobal({ quiet: true });
  renderAll();
}
