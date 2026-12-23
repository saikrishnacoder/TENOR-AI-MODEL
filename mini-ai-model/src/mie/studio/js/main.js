import { api, getLastRequestId } from "./api.js";
import { getConfig, getOwner, apiBaseLabel, getApiBase } from "./store.js";
import { toast } from "./ui.js";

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
  dashboard: { title: "Dashboard", module: dashboard },
  playground: { title: "AI Playground", module: playground },
  models: { title: "Model Manager", module: models },
  memory: { title: "Conversation Memory", module: memory },
  knowledge: { title: "Knowledge Base", module: knowledge },
  agents: { title: "Agent Laboratory", module: agents },
  tasks: { title: "Task Planner", module: tasks },
  evaluation: { title: "Evaluation Lab", module: evaluation },
  training: { title: "Training Lab", module: training },
  settings: { title: "System Settings", module: settings },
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

function setReadout(name, value, state = "", detail = "") {
  const root = document.querySelector(`[data-strip="${name}"]`);
  const field = root.querySelector(`[data-strip-value="${name}"]`);
  field.textContent = value;
  root.title = detail || value;
  root.classList.remove("is-ok", "is-warn", "is-error");
  if (state) root.classList.add(`is-${state}`);
  const led = root.querySelector(".led");
  if (led) led.className = state ? `led is-${state}` : "led";
}

function updateStrip() {
  const { health, runtime, models, inference, errors } = globalState;
  const loaded = runtime ? runtime.loaded_model : inference?.loaded_model || models?.loaded_model;
  const current = models?.models?.find((model) => model.model_id === loaded);
  setReadout("api", health?.status === "ok" ? "Online" : health?.status || "Offline",
    health?.status === "ok" ? "ok" : health ? "warn" : "error", errors.health?.message || health?.app_name);
  setReadout("model", current?.display_name || loaded || (runtime ? "None loaded" : "Unavailable"),
    loaded && !runtime?.inference_ready ? "warn" : "", loaded || errors.runtime?.message);
  setReadout("backend", inference?.backend_available ? inference.backend : "Unavailable",
    inference?.backend_available ? "" : "warn", inference?.backend_reason || errors.inference?.message);
  setReadout("device", runtime?.device?.toUpperCase() || "—", "", errors.runtime?.message);
}

function updateNavFlags() {
  const playback = document.querySelector('[data-nav-flag="playground"]');
  const modelsFlag = document.querySelector('[data-nav-flag="models"]');
  const backendDown = Boolean(globalState.errors.inference) || (globalState.inference && globalState.inference.backend_available === false);
  if (playback) {
    playback.hidden = !backendDown;
    playback.textContent = globalState.errors.inference ? "offline" : "backend";
    playback.title = globalState.errors.inference ? "Inference endpoint unreachable" : globalState.inference?.backend_reason || "Inference backend unavailable";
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
  globalState.loading = true;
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
    globalState.loading = false;
    updateStrip();
    updateNavFlags();
    window.dispatchEvent(new CustomEvent("mie:global", { detail: globalState }));
    if (!quiet && globalState.errors.health) {
      toast("MIE API is unreachable", { tone: "error", sub: globalState.errors.health.message });
    }
    return globalState;
  })().finally(() => {
    globalState.loading = false;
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
  const open = rail.classList.contains("open");
  rail.inert = isMobile() && !open;
  document.querySelector(".workspace").inert = open;
  document.body.classList.toggle("nav-open", open);
}

function openRail() {
  lastRailFocus = document.activeElement;
  rail.classList.add("open");
  scrim.hidden = false;
  menuToggle.setAttribute("aria-expanded", "true");
  syncRailInert();
  const first = rail.querySelector(".nav-link.active") || rail.querySelector(".nav-link");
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
rail.querySelectorAll(".nav-link").forEach((link) => link.addEventListener("click", () => closeRail({ restoreFocus: link.dataset.route === currentRoute })));

/* ---------- routing ---------- */
function parseRoute() {
  const raw = (window.location.hash || "").replace(/^#\/?/, "").split("?")[0].trim();
  return Object.hasOwn(ROUTES, raw) ? raw : DEFAULT_ROUTE;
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
  document.title = `${route.title} — MIE Studio`;

  const section = document.querySelector(`.view[data-view="${routeName}"]`);
  if (!section) return;
  if (focus && changed) {
    closeRail({ restoreFocus: false });
    const heading = section.querySelector("h2");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: "auto" });
  }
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
}

document.querySelector(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  document.getElementById("main").focus();
});

window.addEventListener("hashchange", () => showRoute(parseRoute()));

/* ---------- global events ---------- */
window.addEventListener("mie:request-id", (event) => {
  const cell = document.querySelector('[data-strip="request"] [data-strip-value="request"]');
  if (cell) cell.textContent = event.detail || "—";
});

// Discard owner-scoped view state, pending requests and listeners together.
window.addEventListener("mie:config", () => window.location.reload());
document.getElementById("global-refresh").addEventListener("click", () => refreshGlobal());

/* ---------- boot ---------- */
async function boot() {
  updateIdentity();
  syncRailInert();
  if (!window.location.hash) {
    history.replaceState(null, "", `#/${DEFAULT_ROUTE}`);
  }
  const routeName = parseRoute();
  await Promise.all([refreshGlobal({ quiet: true }), showRoute(routeName, { focus: false })]);
  document.querySelector('[data-strip-value="request"]').textContent = getLastRequestId() || "—";
}

boot().catch((err) => {
  console.error("MIE Studio failed to boot", err);
  toast("MIE Studio failed to start", { tone: "error", sub: err && err.message ? err.message : "" });
});
