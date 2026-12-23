const SETTINGS_KEY = "mie.studio.settings.v1";
const TOKEN_KEY = "mie.studio.token";

function readJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

export function normalizeBase(value) {
  const raw = String(value || "").trim();
  if (!raw) return "";
  let url;
  try {
    url = new URL(raw);
  } catch {
    throw new Error("Enter a complete URL or leave the API base blank.");
  }
  if (!["http:", "https:"].includes(url.protocol) || url.origin !== window.location.origin ||
      url.username || url.password || url.search || url.hash) {
    throw new Error("Use the Studio origin without credentials, a query or a fragment. For another server, open Studio on that server.");
  }
  return url.href.replace(/\/+$/, "");
}

export function normalizeOwner(value) {
  const id = String(value ?? "").trim();
  if (!id || id.length > 128 || /[\x00-\x1f]/.test(id)) {
    throw new Error("Provide an owner ID of 1 to 128 printable characters.");
  }
  return id;
}

const saved = readJson(SETTINGS_KEY, {}) || {};
let config = { apiBase: "", ownerId: "studio" };
try { config.ownerId = normalizeOwner(saved.ownerId); } catch { /* Keep the default. */ }
try { config.apiBase = normalizeBase(saved.apiBase); } catch { /* Ignore obsolete external origins. */ }

export function getConfig() {
  return { ...config };
}

export function saveConfig({ apiBase, ownerId, token }) {
  const next = { apiBase: normalizeBase(apiBase), ownerId: normalizeOwner(ownerId) };
  const changed = next.apiBase !== config.apiBase || next.ownerId !== config.ownerId;
  const previous = getTokenOverride();
  const replaceToken = token !== undefined && token !== previous;
  if (!changed && !replaceToken) return;
  try {
    if (replaceToken) setToken(token);
    if (changed) localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
  } catch {
    if (replaceToken) {
      try { setToken(previous); } catch { /* Storage is disabled. */ }
    }
    throw new Error("Browser storage is unavailable. Allow site storage and try again.");
  }
  config = next;
  window.dispatchEvent(new CustomEvent("mie:config", { detail: getConfig() }));
}

export function getOwner() {
  return config.ownerId;
}

export function getApiBase() {
  return config.apiBase;
}

export function apiBaseLabel() {
  return getApiBase() || window.location.origin;
}

export function getTokenOverride() {
  try {
    return sessionStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function getToken(override = getTokenOverride()) {
  return override || document.querySelector('meta[name="mie-token"]')?.content.trim() || "";
}

function setToken(token) {
  if (token) sessionStorage.setItem(TOKEN_KEY, token);
  else sessionStorage.removeItem(TOKEN_KEY);
}
