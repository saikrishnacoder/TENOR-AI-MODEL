import { api, getLastRequestId } from "./api.js";
import { getConfig, getOwner, apiBaseLabel, getApiBase } from "./store.js";
import { esc, formatNumber, toast } from "./ui.js";

import * as dashboard from "./views/dashboard.js";
import * as playground from "./views/playground.js";
import * as models from "./views/models.js";
import * as memory from "./views/memory.js";
import * as knowledge from "./views/knowledge.js";
import * as agents from "./views/agents.js";
import * as tasks from "./views/tasks.js";
import * as evaluation from "./views/evaluation.js";
import * as training from "./views/training.js";
import * as settings from "./views/settings.js";

const ROUTES = {
  dashboard: { index: "01", title: "Dashboard", module: dashboard },
  playground: { index: "02", title: "AI Playground", module: playground },
  models: { index: "03", title: "Model Manager", module: models },
  memory: { index: "04", title: "Conversation Memory", module: memory },
  knowledge: { index: "05", title: "Knowledge Base", module: knowledge },
  agents: { index: "06", title: "Agent Laboratory", module: agents },
  tasks: { index: "07", title: "Task Planner", module: tasks },
  evaluation: { index: "08", title: "Evaluation Lab", module: evaluation },
  training: { index: "09", title: "Training Lab", module: training },
  settings: { index: "10", title: "System Settings", module: settings },
};
const DEFAULT_ROUTE = "dashboard";

const globalState = {
  health: null,
  runtime: null,
  models: null,
  inference: null,
  hardware: null,
  errors: {},
  loadedAt: null,
  loading: false,
};

const initialized = new Set();
let currentRoute = "";
let loadingGlobal = null;
let currentRefresh = async () => {};

const ctx = {
  global: globalState,
  owner: () => getOwner(),
  config: () => getConfig(),
  refreshGlobal: (...args) => refreshGlobal(...args),
  navigate: (hash) => {
    window.location.hash = hash.startsWith("#") ? hash : `#/${hash}`;
  },
  toast,
};

function setReadout(name, { value, sub, state = "", pulse = false }) {
  const root = document.querySelector(`[data-strip="${name}"]`);
  if (!root) return;
  const valueEl = root.querySelector(`[data-strip-value="${name}"]`);
  const subEl = root.querySelector(`[data-strip-sub="${name}"]`);
  root.classList.remove("is-ok", "is-warn", "is-error");
  if (state) root.classList.add(`is-${state}`);
  const led = valueEl.querySelector(".led");
  if (led) led.className = `led ${state ? `is-${state}` : ""} ${pulse ? "is-pulse" : ""}`.trim();
  const textNode = valueEl.querySelector("[data-text]");
  if (textNode) textNode.textContent = value;
  else valueEl.textContent = value;
  if (subEl) subEl.textContent = sub;
}

function updateStrip() {
  const { health, runtime, models: modelsData, inference, errors } = globalState;
  if (health) {
    setReadout("api", {
      value: health.status === "ok" ? `Online · v${health.version}` : health.status,
      sub: health.app_name || "MIE API",
      state: health.status === "ok" ? "ok" : "warn",
    });
  } else {
    setReadout("api", {
      value: errors.health ? "Unreachable" : "Checking…",
      sub: errors.health ? errors.health.message : "GET /health",
      state: errors.health ? "error" : "",
    });
  }

  const loaded = (modelsData && modelsData.loaded_model) || (inference && inference.loaded_model) || (runtime && runtime.loaded_model);
  if (modelsData || inference || runtime) {
    setReadout("model", {
      value: loaded || "None loaded",
      sub: loaded ? "GET /api/v1/models" : `${modelsData ? modelsData.count : 0} registered in the local registry`,
      state: loaded ? "ok" : "",
    });
  } else if (errors.models) {
    setReadout("model", { value: "Unavailable", sub: errors.models.message, state: "error" });
  }

  if (inference) {
    const available = inference.backend_available;
    setReadout("backend", {
      value: available ? inference.backend || "available" : "Unavailable",
      sub: inference.backend_reason || (available ? "GET /api/v1/inference/status" : "Backend not ready"),
      state: available ? "ok" : "warn",
    });
  } else if (errors.inference) {
    setReadout("backend", { value: "Unavailable", sub: errors.inference.message, state: "error" });
  }

  if (runtime) {
    const vram = runtime.vram_total_mb ? `${formatNumber(runtime.vram_total_mb, 0)} MB VRAM` : "no VRAM reported";
    setReadout("device", {
      value: runtime.device || "not selected",
      sub: runtime.gpu_available ? `GPU detected · ${vram}` : vram,
      state: runtime.device ? "ok" : "",
    });
  } else if (errors.runtime) {
    setReadout("device", { value: "Unavailable", sub: errors.runtime.message, state: "error" });
  }
}

function updateNavFlags() {
  const playback = document.querySelector('[data-nav-flag="playground"]');
  const modelsFlag = document.querySelector('[data-nav-flag="models"]');
  const backendDown = Boolean(globalState.errors.inference) || (globalState.inference && globalState.inference.backend_available === false);
  if (playback) {
    playback.hidden = !backendDown;
    playback.textContent = globalState.errors.inference ? "offline" : "backend";
    playback.title = globalState.errors.inference ? "Inference endpoint unreachable" : globalState.inference.backend_reason || "Inference backend unavailable";
  }
  const registryDown = Boolean(globalState.errors.models);
  if (modelsFlag) {
    modelsFlag.hidden = !registryDown;
    modelsFlag.textContent = "offline";
    modelsFlag.title = registryDown ? globalState.errors.models.message : "";
  }
  const led = document.getElementById("rail-led");
  if (led) {
    const state = globalState.errors.health ? "is-error" : globalState.health ? "is-ok" : "is-warn";
    led.className = `led ${state}`;
  }
}

function updateIdentity() {
  const config = getConfig();
  document.getElementById("rail-owner").textContent = config.ownerId;
  document.getElementById("owner-chip").textContent = `owner: ${config.ownerId}`;
  document.getElementById("rail-endpoint").textContent = apiBaseLabel();
  const docs = document.getElementById("docs-link");
  const base = getApiBase();
  docs.href = `${base}/docs`;
  document.title = "Mini AI Studio — MIE Studio";
}

export function refreshGlobal({ quiet = false } = {}) {
  if (loadingGlobal) return loadingGlobal;
  const owner = getOwner();
  const btn = document.getElementById("global-refresh");
  if (btn) btn.disabled = true;
  loadingGlobal = (async () => {
    const jobs = {
      health: api("/health"),
      runtime: api("/api/v1/runtime/status", { query: { owner_id: owner } }),
      models: api("/api/v1/models"),
      inference: api("/api/v1/inference/status", { query: { owner_id: owner } }),
      hardware: api("/api/v1/system/hardware"),
    };
    const keys = Object.keys(jobs);
    const results = await Promise.allSettled(keys.map((key) => jobs[key]));
    results.forEach((result, i) => {
      const key = keys[i];
      if (result.status === "fulfilled") {
        globalState[key] = result.value;
        delete globalState.errors[key];
      } else {
        delete globalState[key];
        globalState.errors[key] = result.reason;
      }
    });
    globalState.loadedAt = new Date().toISOString();
    updateStrip();
    updateNavFlags();
    window.dispatchEvent(new CustomEvent("mie:global", { detail: globalState }));
    if (!quiet && globalState.errors.health) {
      toast("MIE API is unreachable", { tone: "error", sub: globalState.errors.health.message });
    }
    return globalState;
  })();
  loadingGlobal.finally(() => {
    loadingGlobal = null;
    if (btn) btn.disabled = false;
  });
  return loadingGlobal;
}

/* ---------- rail ---------- */
const rail = document.getElementById("rail");
const scrim = document.getElementById("rail-scrim");
const menuToggle = document.getElementById("menu-toggle");
let lastRailFocus = null;

function isMobile() {
  return window.matchMedia("(max-width: 900px)").matches;
}

function syncRailInert() {
  if (isMobile() && !rail.classList.contains("open")) rail.setAttribute("inert", "");
  else rail.removeAttribute("inert");
}

function openRail() {
  lastRailFocus = document.activeElement;
  rail.classList.add("open");
  scrim.hidden = false;
  menuToggle.setAttribute("aria-expanded", "true");
  syncRailInert();
  const first = rail.querySelector(".nav-link");
  if (first) first.focus();
}

function closeRail({ restoreFocus = true } = {}) {
  if (!rail.classList.contains("open")) return;
  rail.classList.remove("open");
  scrim.hidden = true;
  menuToggle.setAttribute("aria-expanded", "false");
  syncRailInert();
  if (restoreFocus && lastRailFocus && typeof lastRailFocus.focus === "function") lastRailFocus.focus();
}

menuToggle.addEventListener("click", () => {
  if (rail.classList.contains("open")) closeRail();
  else openRail();
});
document.getElementById("rail-close").addEventListener("click", () => closeRail());
scrim.addEventListener("click", () => closeRail());
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && rail.classList.contains("open")) closeRail();
});
window.addEventListener("resize", () => {
  if (!isMobile()) closeRail({ restoreFocus: false });
  syncRailInert();
});
rail.querySelectorAll(".nav-link").forEach((link) => link.addEventListener("click", () => closeRail({ restoreFocus: false })));

/* ---------- routing ---------- */
function parseRoute() {
  const raw = (window.location.hash || "").replace(/^#\/?/, "").split("?")[0].trim();
  return ROUTES[raw] ? raw : DEFAULT_ROUTE;
}

async function showRoute(name, { focus = true } = {}) {
  const route = ROUTES[name] || ROUTES[DEFAULT_ROUTE];
  const routeName = ROUTES[name] ? name : DEFAULT_ROUTE;
  const changed = routeName !== currentRoute;
  currentRoute = routeName;
  document.querySelectorAll(".view").forEach((section) => {
    section.hidden = section.dataset.view !== routeName;
  });
  document.querySelectorAll(".nav-link").forEach((link) => {
    const active = link.dataset.route === routeName;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.getElementById("crumb-index").textContent = route.index;
  document.getElementById("crumb-title").textContent = route.title;
  document.title = `${route.title} — MIE Studio`;

  const section = document.querySelector(`.view[data-view="${routeName}"]`);
  if (!section) return;
  try {
    if (!initialized.has(routeName)) {
      initialized.add(routeName);
      await route.module.init(section, ctx);
    } else {
      await route.module.refresh(section, ctx);
    }
  } catch (err) {
    console.error(`Failed to initialise view ${routeName}`, err);
    toast(`Could not open ${route.title}`, { tone: "error", sub: err && err.message ? err.message : "" });
  }
  currentRefresh = async () => {
    const mod = ROUTES[routeName].module;
    if (initialized.has(routeName) && mod.refresh) await mod.refresh(section, ctx);
  };
  if (focus && changed) {
    closeRail({ restoreFocus: false });
    const heading = section.querySelector("h2");
    if (heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: true });
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  }
}

window.addEventListener("hashchange", () => showRoute(parseRoute()));

/* ---------- global events ---------- */
window.addEventListener("mie:request-id", (event) => {
  const cell = document.querySelector('[data-strip="request"] [data-strip-value="request"]');
  if (cell) cell.textContent = event.detail || "—";
});

window.addEventListener("mie:config", async () => {
  updateIdentity();
  initialized.clear();
  await refreshGlobal({ quiet: true });
  await showRoute(currentRoute || parseRoute(), { focus: false });
});

document.getElementById("global-refresh").addEventListener("click", async (event) => {
  const btn = event.currentTarget;
  btn.disabled = true;
  await refreshGlobal();
  btn.disabled = false;
  if (currentRoute) currentRefresh();
});

/* ---------- boot ---------- */
async function boot() {
  updateIdentity();
  syncRailInert();
  if (!window.location.hash) {
    history.replaceState(null, "", `#/${DEFAULT_ROUTE}`);
  }
  const routeName = parseRoute();
  await showRoute(routeName, { focus: false });
  refreshGlobal({ quiet: true });
  document.querySelector('[data-strip-value="request"]').textContent = getLastRequestId() || "—";
}

boot().catch((err) => {
  console.error("MIE Studio failed to boot", err);
  toast("MIE Studio failed to start", { tone: "error", sub: err && err.message ? err.message : "" });
});
