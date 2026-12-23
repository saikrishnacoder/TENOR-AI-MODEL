const SETTINGS_KEY = "mie.studio.settings.v1";
const TOKEN_KEY = "mie.studio.token";
const OWNER_KEY = "mie.studio.owner";

function readJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

const defaults = {
  apiBase: window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "",
  ownerId: "studio",
};

let config = { ...defaults, ...readJson(SETTINGS_KEY, {}) };
if (!config.ownerId) config.ownerId = defaults.ownerId;

function emitConfig() {
  window.dispatchEvent(new CustomEvent("mie:config", { detail: { ...config } }));
}

export function getConfig() {
  return { ...config, apiBase: normalizeBase(config.apiBase) };
}

export function normalizeBase(value) {
  return String(value || "").trim().replace(/\/+$/, "");
}

export function saveConfig(patch) {
  config = { ...config, ...patch };
  if (!config.ownerId) config.ownerId = defaults.ownerId;
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify({ apiBase: normalizeBase(config.apiBase), ownerId: config.ownerId }));
    localStorage.setItem(OWNER_KEY, config.ownerId);
  } catch {
    /* Storage may be unavailable in private windows; the session still works. */
  }
  emitConfig();
  return getConfig();
}

export function getOwner() {
  return config.ownerId;
}

export function getApiBase() {
  return normalizeBase(config.apiBase);
}

export function apiBaseLabel() {
  return getApiBase() || window.location.origin;
}

export function getToken() {
  const meta = document.querySelector('meta[name="mie-token"]');
  const metaToken = meta && meta.content ? meta.content.trim() : "";
  try {
    return sessionStorage.getItem(TOKEN_KEY) || metaToken || "";
  } catch {
    return metaToken || "";
  }
}

export function setToken(value) {
  const token = String(value || "").trim();
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    /* ignore */
  }
  return token;
}

export function hasToken() {
  return Boolean(getToken());
}
