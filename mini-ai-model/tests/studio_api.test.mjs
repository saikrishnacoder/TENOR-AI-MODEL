// Run with Node 22.7+ using node --test tests/studio_api.test.mjs.
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

const origin = "http://127.0.0.1:8000";
class Storage extends Map {
  getItem(key) { return this.get(key) ?? null; }
  setItem(key, value) { this.set(key, String(value)); }
  removeItem(key) { this.delete(key); }
}

// Import the actual Studio modules after installing isolated browser storage.
Object.defineProperties(globalThis, {
  localStorage: { value: new Storage(), configurable: true },
  sessionStorage: { value: new Storage(), configurable: true },
});
globalThis.document = { querySelector: () => ({ content: "local-token" }) };
const store = await import("../src/mie/studio/js/store.js");
const { api, apiUrl, streamSSE } = await import("../src/mie/studio/js/api.js");

beforeEach(() => {
  globalThis.window = Object.assign(new EventTarget(), { location: { origin } });
  store.saveConfig({ apiBase: "", ownerId: "studio", token: "" });
});

function mockStream(t, text) {
  // Split multibyte characters and CRLF event boundaries across reads.
  const body = new ReadableStream({
    start(controller) {
      for (const byte of new TextEncoder().encode(text)) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  });
  t.mock.method(globalThis, "fetch", async () => new Response(body, {
    headers: { "X-Generation-ID": "gen-1", "X-Request-ID": "req-1" },
  }));
}

test("direct inference exposes the generation ID before tokens and recognizes [DONE]", async (t) => {
  mockStream(t, ': keepalive\r\n\r\ndata: {"delta":"café"}\r\n\r\ndata: [DONE]\r\n\r\n');
  const events = [];
  const result = await streamSSE("/api/v1/inference/stream", {
    onGenerationId: (id) => events.push(id),
    onEvent: (_, data) => events.push(data.delta),
  });
  assert.deepEqual(events, ["gen-1", "café"]);
  assert.equal(result.done, true);
});

test("session streams deliver the saved reply in their terminal JSON event", async (t) => {
  mockStream(t, 'data: {"done":true,"reply":{"content":"Blue Heron"}}\n\n');
  const events = [];
  const result = await streamSSE("/chat", { onEvent: (_, data) => events.push(data) });
  assert.equal(result.done, true);
  assert.deepEqual(events, [{ done: true, reply: { content: "Blue Heron" } }]);
});

test("named SSE errors preserve the API code, message and request ID", async (t) => {
  mockStream(t, 'event: error\ndata: {"error":{"code":"model_busy","message":"Try later"}}\n\n');
  await assert.rejects(streamSSE("/chat", { onEvent: assert.fail }), {
    name: "ApiError", code: "model_busy", message: "Try later", requestId: "req-1",
  });
});

test("EOF after a partial reply does not signal completion", async (t) => {
  mockStream(t, 'data: {"delta":"partial"}\n\n');
  await assert.rejects(streamSSE("/chat", { onEvent() {} }), { code: "stream_interrupted" });
});

test("authenticated exports preserve binary bytes and keep the token out of the URL", async (t) => {
  const bytes = Uint8Array.of(0, 255, 128, 42);
  store.saveConfig({ apiBase: origin + "/engine/", ownerId: "owner A", token: "manual-token" });
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response(bytes));
  const blob = await api("/export", { query: { owner_id: store.getOwner() }, responseType: "blob" });
  const [url, options] = fetch.mock.calls[0].arguments;
  assert.equal(url, origin + "/engine/export?owner_id=owner+A");
  assert.equal(options.headers.Authorization, "Bearer manual-token");
  assert.equal(options.redirect, "error");
  assert.deepEqual(new Uint8Array(await blob.arrayBuffer()), bytes);
});

test("one settings change publishes the new owner and token together", () => {
  const updates = [];
  window.addEventListener("mie:config", (event) => updates.push([event.detail, store.getToken()]));
  const settings = { apiBase: "", ownerId: " demo ", token: "override" };
  store.saveConfig(settings);
  store.saveConfig(settings);
  assert.deepEqual(updates, [[{ apiBase: "", ownerId: "demo" }, "override"]]);
  assert.ok(!JSON.stringify([...localStorage]).includes("override"));
  store.saveConfig({ ...settings, token: "" });
  assert.equal(store.getToken(), "local-token");
});

test("failed settings persistence restores the previous credentials", (t) => {
  t.mock.method(localStorage, "setItem", () => { throw new Error("Storage full"); });
  assert.throws(() => store.saveConfig({ apiBase: "", ownerId: "other", token: "new-token" }));
  assert.equal(store.getOwner(), "studio");
  assert.equal(store.getToken(), "local-token");
});

test("cross-origin bases and unsafe API paths are rejected before fetch", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", assert.fail);
  for (const base of ["https://example.com", origin + "?query", origin + "#fragment", "http://user@127.0.0.1:8000"]) {
    assert.throws(() => store.normalizeBase(base));
  }
  for (const path of ["https://example.com", "//example.com", "/\\example.com", "/\texample.com"]) {
    assert.throws(() => apiUrl(path), { code: "invalid_path" });
    await assert.rejects(api(path), { code: "invalid_path" });
    await assert.rejects(streamSSE(path, {}), { code: "invalid_path" });
  }
  assert.equal(fetch.mock.callCount(), 0);
});
