// Integration test of the packaged Studio modules in an in-memory DOM.
// Requires a running loopback MIE server with an inference-ready model.
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import test from "node:test";
import { setTimeout as delay } from "node:timers/promises";

const enabled = process.env.MIE_RUN_INTEGRATION === "1";
const port = Number(process.env.MIE_STUDIO_TEST_PORT ?? 8000);
assert.ok(Number.isInteger(port) && port >= 1 && port <= 65535);
const origin = `http://127.0.0.1:${port}`;
const owner = `studio-check-${randomUUID()}`;

async function until(check, label, timeout = 15000) {
  const end = Date.now() + timeout;
  while (!check()) {
    if (Date.now() > end) throw new Error(`Timed out waiting for ${label}`);
    await delay(30);
  }
}

test("Studio renders ten views and recalls a saved chat through live inference", {
  skip: !enabled, timeout: 180000,
}, async (t) => {
  const { JSDOM } = createRequire(import.meta.url)("jsdom");
  const network = globalThis.fetch;
  const page = await network(origin, { redirect: "error" });
  assert.equal(page.status, 200);
  const { window } = new JSDOM(await page.text(), { url: origin });
  // JSDOM supplies DOM events and form controls, but no screen or layout engine.
  let narrow = false;
  window.matchMedia = () => ({ matches: narrow });
  window.scrollTo = () => {};
  window.HTMLElement.prototype.scrollIntoView = () => {};
  for (const key of ["window", "document", "history", "localStorage", "sessionStorage", "CustomEvent", "FormData"]) {
    Object.defineProperty(globalThis, key, { value: window[key], configurable: true });
  }
  localStorage.setItem("mie.studio.settings.v1", JSON.stringify({ ownerId: owner }));
  const pending = new Set();
  let requests = 0;
  const errors = [];
  window.addEventListener("error", (event) => errors.push(event.message));
  t.mock.method(globalThis, "fetch", async (path, options) => {
    const url = new URL(path, origin);
    assert.equal(url.origin, origin);
    ++requests;
    const call = network(url, options);
    pending.add(call);
    try {
      const response = await call;
      if (!response.ok) errors.push(`${url.pathname} returned ${response.status}`);
      return response;
    } finally {
      pending.delete(call);
    }
  });
  const { api } = await import("../src/mie/studio/js/api.js");
  const sessions = "/api/v1/conversations/sessions";
  const query = { owner_id: owner };
  const list = async () => (await api(sessions, { query })).sessions;
  assert.equal((await list()).length, 0);
  t.after(async () => {
    try {
      for (const row of await list()) {
        assert.equal(row.owner_id, owner);
        await api(`${sessions}/${encodeURIComponent(row.session_id)}`, { method: "DELETE", query });
      }
      assert.equal((await list()).length, 0);
    } finally {
      window.close();
    }
  });

  const { refreshGlobal } = await import("../src/mie/studio/js/main.js");
  const { runtime } = await refreshGlobal();
  assert.ok(runtime?.inference_ready, "Load a model in Studio first");
  t.diagnostic(`Live model ${runtime.loaded_model} on ${runtime.device}`);
  const view = (name) => document.querySelector(`[data-view="${name}"]`);
  async function open(name) {
    window.location.hash = `#/${name}`;
    await until(() => !view(name).hidden && !pending.size, name);
    await until(() => view(name).querySelector(".panel, .tool-card, .stat") && !pending.size, name);
    assert.equal(document.querySelectorAll("main > .view:not([hidden])").length, 1);
    assert.equal(document.querySelector('[aria-current="page"]').dataset.route, name);
    assert.deepEqual(errors, []);
  }
  const routes = [...document.querySelectorAll("nav [data-route]")].map((el) => el.dataset.route);
  assert.equal(new Set(routes).size, 10);
  for (const name of routes) {
    await open(name);
    if (name === "models") {
      const cards = view(name).querySelectorAll(".model-card");
      assert.ok(cards.length > 0);
      for (const card of cards) {
        const terms = card.querySelector('a[href^="https://"][href*="/LICENSE"]');
        assert.ok(terms && terms.textContent.includes("licence"), "model card links publisher terms");
        assert.ok(terms.relList.contains("noreferrer"));
      }
    }
    const before = requests;
    view(name).querySelector(".view-actions [data-action]:last-child").click();
    await until(() => requests > before && !pending.size, `${name} refresh`);
    assert.deepEqual(errors, []);
  }

  narrow = true;
  window.dispatchEvent(new window.Event("resize"));
  const menu = document.querySelector("#menu-toggle");
  const rail = document.querySelector("#rail");
  assert.equal(rail.inert, true);
  menu.focus();
  menu.click();
  assert.equal(menu.getAttribute("aria-expanded"), "true");
  assert.equal(document.querySelector(".workspace").inert, true);
  document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape" }));
  assert.equal(document.activeElement, menu);
  assert.equal(rail.inert, true);
  narrow = false;
  window.dispatchEvent(new window.Event("resize"));
  assert.equal(rail.inert, false);

  const settings = view("settings");
  const ownerInput = settings.querySelector("#set-owner");
  assert.equal(ownerInput.value, owner);
  ownerInput.value = "unsaved-owner";
  settings.querySelector('[data-action="test-connection"]').click();
  await until(() => settings.querySelector("#connection-result").textContent.includes("Settings unchanged"), "connection check");
  assert.equal(ownerInput.value, "unsaved-owner");

  await open("playground");
  const playground = view("playground");
  const replies = () => [...playground.querySelectorAll(".chat-msg.assistant .chat-body")];
  async function send(content, turns) {
    const input = playground.querySelector("#pg-chat-input");
    assert.ok(!input.disabled);
    input.value = content;
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    const form = playground.querySelector("#chat-form");
    assert.ok(!form.querySelector('button[type="submit"]').disabled);
    form.requestSubmit();
    await until(() => {
      assert.deepEqual(errors, []);
      const error = playground.querySelector(".error-state, .callout.danger");
      assert.ok(!error, error?.textContent);
      return replies().length === turns && !playground.querySelector("#chat-live-body");
    }, "persisted assistant response", 60000);
    return replies().at(-1).textContent.trim();
  }
  const first = await send("Remember the project name Blue Heron. Reply only with OK.", 1);
  assert.ok(first);
  const rows = await list();
  assert.equal(rows.length, 1);
  const id = encodeURIComponent(rows[0].session_id);
  await open("memory");
  await open("playground");
  await until(() => replies().length === 1, "saved history");
  assert.equal(replies()[0].textContent.trim(), first);
  const answer = await send("What is the project name I told you? Reply with only the name.", 2);
  t.diagnostic(`Follow-up response: ${answer}`);
  assert.match(answer, /blue heron/i);
  const { messages } = await api(`${sessions}/${id}/messages`, { query });
  assert.deepEqual(messages.map((m) => m.role), ["user", "assistant", "user", "assistant"]);
  assert.equal(messages.at(-1).content.trim(), answer);
  playground.querySelector('[data-mode="direct"]').click();
  const prompt = playground.querySelector("#pg-prompt");
  prompt.value = "What is two plus two? Answer with the number only.";
  prompt.dispatchEvent(new window.Event("input", { bubbles: true }));
  playground.querySelector("#direct-form").requestSubmit();
  await until(() => {
    assert.deepEqual(errors, []);
    const error = playground.querySelector("#pg-output .error-state");
    assert.ok(!error, error?.textContent);
    return playground.querySelector("#pg-tape .tok")?.textContent.trim() &&
      !playground.querySelector("#pg-tape-text");
  }, "direct stream", 60000);
  assert.equal((await api(`${sessions}/${id}/messages`, { query })).count, 4);
  assert.deepEqual(errors, []);
});
