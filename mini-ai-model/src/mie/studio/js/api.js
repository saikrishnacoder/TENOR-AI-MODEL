import { getApiBase, getToken } from "./store.js";

export class ApiError extends Error {
  constructor(message, { status = 0, code = "error", details = {}, requestId = "" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }
}

let lastRequestId = "";

export function getLastRequestId() {
  return lastRequestId;
}

function recordRequestId(value) {
  if (!value) return;
  lastRequestId = value;
  window.dispatchEvent(new CustomEvent("mie:request-id", { detail: value }));
}

export function apiUrl(path, query) {
  if (!/^\/(?!\/)/.test(path) || /[\\\x00-\x1f]/.test(path)) {
    throw new ApiError("Invalid API path.", { code: "invalid_path" });
  }
  const joined = getApiBase() + path;
  if (!query) return joined;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === "") continue;
    params.set(key, String(value));
  }
  const text = params.toString();
  return text ? `${joined}${joined.includes("?") ? "&" : "?"}${text}` : joined;
}

function authHeaders(extra = {}) {
  const headers = { Accept: "application/json", ...extra };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  return headers;
}

async function toApiError(response, fallback = "Request failed") {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    /* non-JSON error body */
  }
  const err = payload && payload.error ? payload.error : null;
  const detail = !err && payload && typeof payload.detail === "string" ? payload.detail : "";
  const requestId = (err && err.request_id) || response.headers.get("X-Request-ID") || "";
  const message = (err && err.message) || detail || `${fallback} (HTTP ${response.status})`;
  return new ApiError(message, {
    status: response.status,
    code: (err && err.code) || `http_${response.status}`,
    details: (err && err.details) || {},
    requestId,
  });
}

export async function api(path, options = {}) {
  const { method = "GET", body, formData, query, signal, timeout = 120000, headers: extraHeaders = {} } = options;
  const controller = new AbortController();
  let timedOut = false;
  const timer = timeout
    ? setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, timeout)
    : null;
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  const headers = authHeaders(options.responseType === "blob" ? { Accept: "*/*", ...extraHeaders } : extraHeaders);
  let payload;
  if (formData) {
    payload = formData;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  try {
    const response = await fetch(apiUrl(path, query), { method, headers, body: payload, signal: controller.signal, redirect: "error" });
    recordRequestId(response.headers.get("X-Request-ID"));
    if (!response.ok) throw await toApiError(response);
    if (response.status === 204) return null;
    if (options.responseType === "blob") return await response.blob();
    const text = await response.text();
    if (!text) return null;
    const type = response.headers.get("content-type") || "";
    if (type.includes("application/json")) return JSON.parse(text);
    try {
      return JSON.parse(text);
    } catch {
      return text;
    }
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err && err.name === "AbortError") {
      if (timedOut) throw new ApiError("The request timed out before the engine answered.", { code: "client_timeout" });
      throw err;
    }
    throw new ApiError(
      `Cannot reach the MIE API at ${apiUrl("/health")}. Check that the server is running and the API base in System Settings is correct.`,
      { code: "network_error" },
    );
  } finally {
    if (timer) clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

/**
 * POSTs to a Server-Sent Events endpoint and invokes onEvent(eventName, data)
 * for every decoded message. Supports named `error` events and `[DONE]`.
 */
export async function streamSSE(path, { body, signal, onEvent, onGenerationId }) {
  const headers = authHeaders({ "Content-Type": "application/json", Accept: "text/event-stream" });
  let response;
  try {
    response = await fetch(apiUrl(path), { method: "POST", headers, body: JSON.stringify(body), signal, redirect: "error" });
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err && err.name === "AbortError") throw err;
    throw new ApiError(`Cannot reach the MIE API at ${apiUrl("/health")}. Check the connection in System Settings.`, { code: "network_error" });
  }
  recordRequestId(response.headers.get("X-Request-ID"));
  if (!response.ok) throw await toApiError(response, "Stream failed");
  if (!response.body) throw new ApiError("This browser did not expose a readable stream.", { code: "no_stream" });
  onGenerationId?.(response.headers.get("X-Generation-ID"));

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let sawDone = false;

  const dispatch = async (block) => {
    let eventName = "message";
    const dataLines = [];
    for (const rawLine of block.split(/\r?\n/)) {
      if (!rawLine || rawLine.startsWith(":")) continue;
      if (rawLine.startsWith("event:")) eventName = rawLine.slice(6).trim();
      else if (rawLine.startsWith("data:")) dataLines.push(rawLine.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    const dataText = dataLines.join("\n");
    if (dataText === "[DONE]") {
      sawDone = true;
      return;
    }
    let data = dataText;
    try {
      data = JSON.parse(dataText);
    } catch {
      /* keep text */
    }
    if (eventName === "error" || data?.error) {
      const error = data?.error || data;
      throw new ApiError(error?.message || (typeof error === "string" && error) || "Generation failed.", {
        code: error?.code || "stream_error",
        details: error?.details,
        requestId: error?.request_id || response.headers.get("X-Request-ID") || "",
      });
    }
    if (eventName === "done" || data?.done === true) sawDone = true;
    await onEvent(eventName, data);
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.search(/\r?\n\r?\n/);
      while (boundary !== -1) {
        const block = buffer.slice(0, boundary);
        const sep = buffer.slice(boundary).match(/^\r?\n\r?\n/)[0];
        buffer = buffer.slice(boundary + sep.length);
        await dispatch(block);
        boundary = buffer.search(/\r?\n\r?\n/);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) await dispatch(buffer.trim());
    if (!sawDone) {
      throw new ApiError("The stream ended early. The reply may be incomplete.", { code: "stream_interrupted" });
    }
  } catch (err) {
    await reader.cancel().catch(() => {});
    throw err;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      /* ignore */
    }
  }
  return { done: sawDone };
}

export function isAbort(err) {
  return Boolean(err && err.name === "AbortError");
}
