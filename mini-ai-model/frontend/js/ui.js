export function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function icon(name, cls = "") {
  return `<svg class="icon ${cls}" aria-hidden="true"><use href="#i-${esc(name)}"/></svg>`;
}

export function titleCase(value) {
  return String(value ?? "")
    .replaceAll("_", " ")
    .replaceAll("-", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) return "—";
  const n = Number(bytes);
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = n / 1024;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i += 1;
  }
  return `${value.toFixed(value >= 100 ? 0 : value >= 10 ? 1 : 2)} ${units[i]}`;
}

export function formatNumber(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
}

export function formatMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
  const n = Number(ms);
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(n < 10000 ? 2 : 1)} s`;
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return "—";
  const s = Math.max(0, Math.round(Number(seconds)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h) return `${h}h ${m}m`;
  if (m) return `${m}m ${sec}s`;
  return `${sec}s`;
}

export function formatDate(value) {
  if (!value) return "—";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function shortId(value, length = 10) {
  const text = String(value ?? "");
  return text.length > length ? `${text.slice(0, length)}…` : text;
}

export function truncate(text, max = 80) {
  const value = String(text ?? "");
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

export function statusClass(state) {
  const allowed = new Set([
    "ok", "ready", "installed", "loading", "unloading", "downloading", "not_installed", "error",
    "queued", "running", "succeeded", "failed", "planned", "completed", "valid", "invalid",
    "pending", "approved", "denied", "consumed", "expired", "pass", "regression", "no_baseline",
  ]);
  return allowed.has(String(state)) ? String(state) : "neutral";
}

export function pill(state, label) {
  return `<span class="state-pill ${statusClass(state)}">${esc(label ?? titleCase(state))}</span>`;
}

export function errorHTML(err, { retry = "", retryLabel = "Retry", compact = false } = {}) {
  const code = err && err.code ? err.code : "error";
  const status = err && err.status ? `HTTP ${err.status}` : "client";
  const requestId = err && err.requestId ? ` · request ${err.requestId}` : "";
  const message = err && err.message ? err.message : "Something went wrong.";
  return `<div class="error-state" role="alert">
    <div class="error-state-title">${icon("alert")}<span>Request failed — ${esc(titleCase(code))}</span></div>
    <p>${esc(message)}</p>
    ${compact ? "" : `<p class="error-meta">${esc(status)}${esc(requestId)}</p>`}
    ${retry ? `<div class="error-state-actions"><button class="btn btn-sm" type="button" data-retry="${esc(retry)}">${icon("refresh", "icon-sm")}<span>${esc(retryLabel)}</span></button></div>` : ""}
  </div>`;
}

export function emptyHTML(iconName, title, text, action = "") {
  return `<div class="empty">
    ${icon(iconName)}
    <p class="empty-title">${esc(title)}</p>
    <p>${esc(text)}</p>
    ${action}
  </div>`;
}

export function skeletonBlock(height = 120) {
  return `<div class="skeleton-block" style="height:${Number(height)}px"></div>`;
}

export function skeletonPanel(lines = 4) {
  const widths = [92, 74, 84, 58, 66, 48, 80];
  return `<div class="panel" aria-hidden="true">
    <div class="skeleton-grid">
      ${Array.from({ length: lines }, (_, i) => `<div class="skeleton-line" style="width:${widths[i % widths.length]}%"></div>`).join("")}
    </div>
  </div>`;
}

export function skeletonCards(count = 3) {
  return `<div class="grid-3" aria-hidden="true">${Array.from({ length: count }, () => `<div class="panel"><div class="skeleton-grid"><div class="skeleton-line" style="width:42%"></div><div class="skeleton-line" style="width:88%"></div><div class="skeleton-line" style="width:64%"></div><div class="skeleton-line" style="width:34%"></div></div></div>`).join("")}</div>`;
}

export function loadingLabel(text = "Loading from the local API…") {
  return `<p class="kicker" role="status">${icon("activity", "icon-sm")} ${esc(text)}</p>`;
}

export function toast(title, { tone = "info", sub = "", duration } = {}) {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const node = document.createElement("div");
  node.className = `toast ${tone}`;
  node.setAttribute("role", tone === "error" ? "alert" : "status");
  node.innerHTML = `<span>${esc(title)}</span>${sub ? `<span class="toast-sub">${esc(sub)}</span>` : ""}`;
  region.appendChild(node);
  const ms = duration ?? (tone === "error" ? 9000 : 5000);
  setTimeout(() => {
    node.classList.add("leaving");
    setTimeout(() => node.remove(), 260);
  }, ms);
}

export function setBusy(button, busy, label = "Working…") {
  if (!button) return;
  if (busy) {
    if (!button.dataset.idleHtml) button.dataset.idleHtml = button.innerHTML;
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    button.innerHTML = `${icon("refresh", "icon-sm")}<span>${esc(label)}</span>`;
  } else {
    button.disabled = false;
    button.removeAttribute("aria-busy");
    if (button.dataset.idleHtml) {
      button.innerHTML = button.dataset.idleHtml;
      delete button.dataset.idleHtml;
    }
  }
}

export async function copyText(text, label = "Copied to clipboard") {
  try {
    await navigator.clipboard.writeText(String(text ?? ""));
    toast(label, { tone: "ok" });
  } catch {
    const area = document.createElement("textarea");
    area.value = String(text ?? "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
      toast(label, { tone: "ok" });
    } catch {
      toast("Could not copy automatically", { tone: "warn", sub: "Select the text and copy it manually." });
    }
    area.remove();
  }
}

/* ---------- modal ---------- */
const modal = () => document.getElementById("modal");

export function openModal({ title, kicker = "MIE Studio", bodyHTML, submitLabel = "Save", cancelLabel = "Cancel", danger = false, size = "", onSubmit, onOpen }) {
  const dialog = modal();
  const form = document.getElementById("modal-form");
  const errorBox = document.getElementById("modal-error-box");
  if (errorBox) errorBox.remove();
  document.getElementById("modal-title").textContent = title;
  document.getElementById("modal-kicker").textContent = kicker;
  document.getElementById("modal-body").innerHTML = bodyHTML;
  dialog.classList.toggle("modal-sm", size === "sm");
  document.getElementById("modal-foot").innerHTML = `
    <button class="btn" type="button" data-modal-close>${esc(cancelLabel)}</button>
    <button class="btn ${danger ? "btn-danger" : "btn-primary"}" type="submit" id="modal-submit">${esc(submitLabel)}</button>`;
  form.querySelectorAll("[data-modal-close]").forEach((btn) => {
    btn.onclick = () => dialog.close("cancel");
  });
  form.onsubmit = async (event) => {
    event.preventDefault();
    const submit = document.getElementById("modal-submit");
    if (submit.disabled) return;
    const oldError = document.getElementById("modal-error-box");
    if (oldError) oldError.remove();
    let result;
    try {
      if (submit.dataset.idleHtml) return;
      submit.dataset.idleHtml = submit.innerHTML;
      submit.disabled = true;
      submit.innerHTML = `${icon("refresh", "icon-sm")}<span>${esc(submitLabel)}…</span>`;
      result = onSubmit ? await onSubmit(new FormData(form), form) : true;
    } catch (err) {
      result = err && err.message ? err.message : "The action failed.";
    }
    submit.disabled = false;
    submit.innerHTML = submit.dataset.idleHtml;
    delete submit.dataset.idleHtml;
    if (typeof result === "string" && result) {
      const box = document.createElement("div");
      box.id = "modal-error-box";
      box.className = "error-state";
      box.setAttribute("role", "alert");
      box.innerHTML = `<p>${esc(result)}</p>`;
      document.getElementById("modal-body").appendChild(box);
      return;
    }
    if (result === false) return;
    dialog.close("submitted");
  };
  dialog.onclick = (event) => {
    if (event.target === dialog) dialog.close("cancel");
  };
  dialog.showModal();
  if (onOpen) onOpen(form);
  const first = form.querySelector("input:not([type=hidden]), select, textarea");
  if (first) first.focus();
}

export function closeModal() {
  const dialog = modal();
  if (dialog && dialog.open) dialog.close("cancel");
}

/* ---------- confirm ---------- */
export function confirmAction({ title = "Are you sure?", message, confirmLabel = "Confirm", cancelLabel = "Cancel", danger = true }) {
  return new Promise((resolve) => {
    const dialog = document.getElementById("confirm-dialog");
    const ok = document.getElementById("confirm-ok");
    const cancel = document.getElementById("confirm-cancel");
    document.getElementById("confirm-title").textContent = title;
    document.getElementById("confirm-message").textContent = message;
    ok.textContent = confirmLabel;
    cancel.textContent = cancelLabel;
    ok.className = `btn ${danger ? "btn-danger" : "btn-primary"}`;
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      ok.onclick = null;
      cancel.onclick = null;
      dialog.onclick = null;
      dialog.oncancel = null;
      if (dialog.open) dialog.close();
      resolve(value);
    };
    ok.onclick = () => finish(true);
    cancel.onclick = () => finish(false);
    dialog.oncancel = (event) => {
      event.preventDefault();
      finish(false);
    };
    dialog.onclick = (event) => {
      if (event.target === dialog) finish(false);
    };
    dialog.showModal();
    cancel.focus();
  });
}

/* ---------- form helpers ---------- */
export function formValues(form) {
  return Object.fromEntries(new FormData(form).entries());
}

export function fieldError(form, name, message = "") {
  const input = form.elements[name];
  if (!input || !input.setAttribute) return;
  const field = input.closest(".field");
  if (!field) return;
  let slot = field.querySelector(".field-error");
  if (!slot) {
    slot = document.createElement("p");
    slot.className = "field-error";
    field.appendChild(slot);
  }
  slot.textContent = message;
  if (message) input.setAttribute("aria-invalid", "true");
  else input.removeAttribute("aria-invalid");
}

export function optionalNumber(value) {
  if (value === "" || value === null || value === undefined) return undefined;
  const n = Number(value);
  return Number.isFinite(n) ? n : undefined;
}

export function listFromLines(value) {
  return String(value || "")
    .split(/\r?\n|,/)
    .map((item) => item.trim())
    .filter(Boolean);
}
