import { api } from "../api.js";
import {
  esc, icon, errorHTML, emptyHTML, skeletonCards, skeletonPanel, formatNumber, formatDate, formatBytes, formatMs,
  titleCase, toast, confirmAction, openModal, fieldError, setBusy,
} from "../ui.js";

const ACCEPT = ".pdf,.txt,.md,.markdown,.docx,.csv";

const state = {
  tab: "documents",
  status: null,
  statusError: null,
  documents: [],
  documentsError: null,
  loading: true,
  uploading: false,
  uploadError: null,
  retrieve: { query: "", limit: 5, min_score: "", document_id: "", loading: false, result: null, error: null },
  ask: { query: "", limit: 5, generate: true, max_tokens: 256, temperature: 0.2, loading: false, result: null, error: null },
};

let section;
let ctxRef;

function docOptions(selected = "") {
  return `<option value="">All documents</option>${state.documents.map((d) => `<option value="${esc(d.document_id)}" ${selected === d.document_id ? "selected" : ""}>${esc(d.title || d.filename)}</option>`).join("")}`;
}

function renderStatusCards() {
  if (state.statusError) return errorHTML(state.statusError, { retry: "load-knowledge", compact: true });
  if (!state.status) return skeletonCards(4);
  const s = state.status;
  return `<div class="grid-4">
    <div class="stat accent"><p class="stat-label">Documents</p><p class="stat-value">${esc(String(s.document_count ?? state.documents.length))}</p><p class="stat-sub">owner ${esc(s.owner_id || ctxRef.owner())}</p></div>
    <div class="stat"><p class="stat-label">Indexed chunks</p><p class="stat-value">${esc(String(s.chunk_count ?? "—"))}</p><p class="stat-sub">vector + lexical index</p></div>
    <div class="stat"><p class="stat-label">Embedding model</p><p class="stat-value" style="font-size:var(--fs-sm);overflow-wrap:anywhere">${esc(s.embedding_model || "—")}</p><p class="stat-sub">${esc(s.embedding_backend || "—")} · ${esc(String(s.embedding_dimension ?? "—"))} dims</p></div>
    <div class="stat"><p class="stat-label">Storage</p><p class="stat-value" style="font-size:var(--fs-sm);overflow-wrap:anywhere">${esc(s.storage_path || "—")}</p><p class="stat-sub">original files: ${esc(s.files_path || "—")}</p></div>
  </div>`;
}

function renderUploadAndDocs() {
  const uploadError = state.uploadError ? errorHTML(state.uploadError, { compact: true }) : "";
  const list = state.documentsError
    ? errorHTML(state.documentsError, { retry: "load-knowledge" })
    : state.loading && !state.documents.length
      ? skeletonPanel(4)
      : !state.documents.length
        ? emptyHTML("book", "No documents for this owner", "Upload a PDF, TXT, Markdown, DOCX or CSV file. Unsupported or corrupted files are rejected by the server without crashing the index.")
        : `<div class="doc-list">${state.documents
            .map((d) => `<div class="doc-row">
              <span class="doc-icon">${icon("file")}</span>
              <div class="doc-main">
                <span class="doc-name">${esc(d.title || d.filename)}</span>
                <span class="doc-meta">
                  <span>${esc((d.format || "").toUpperCase())}</span>
                  <span>${esc(formatBytes(d.size_bytes))}</span>
                  <span>${esc(String(d.chunk_count ?? "—"))} chunks</span>
                  <span>${esc(formatDate(d.created_at))}</span>
                </span>
                <span class="doc-meta"><span>${esc(d.embedding_model || "")}</span><span>id ${esc(d.document_id)}</span></span>
              </div>
              <div class="row-actions" style="flex-wrap:wrap">
                <button class="btn btn-sm" type="button" data-action="doc-detail" data-id="${esc(d.document_id)}">Inspect</button>
                <button class="btn btn-sm" type="button" data-action="reindex-doc" data-id="${esc(d.document_id)}">Reindex</button>
                <button class="btn btn-sm btn-danger" type="button" data-action="delete-doc" data-id="${esc(d.document_id)}" aria-label="Delete ${esc(d.filename)}">${icon("trash", "icon-sm")}</button>
              </div>
            </div>`)
            .join("")}</div>`;
  return `<div class="grid-side">
    <div class="panel stack-lg">
      <div class="panel-head" style="margin-bottom:0"><div><p class="kicker">GET /api/v1/knowledge/documents</p><p class="panel-title">Documents</p></div><span class="badge">${esc(String(state.documents.length))} stored</span></div>
      ${list}
    </div>
    <div class="panel">
      <div class="panel-head"><div><p class="kicker">POST /api/v1/knowledge/documents</p><p class="panel-title">Upload document</p></div></div>
      <form id="upload-form" class="form-grid" novalidate>
        <div class="field">
          <label for="kb-file">File (PDF, TXT, Markdown, DOCX, CSV)</label>
          <input class="input" id="kb-file" name="file" type="file" accept="${ACCEPT}" required />
          <p class="field-hint">The file is uploaded to the local MIE server, extracted, cleaned, chunked and embedded for owner <code>${esc(ctxRef.owner())}</code>. Size and format limits are enforced server-side.</p>
          <p class="field-error" data-error-for="file"></p>
        </div>
        <div class="composer-actions">
          <button class="btn btn-primary btn-block" type="submit" ${state.uploading ? "disabled" : ""}>${icon(state.uploading ? "activity" : "upload")}<span>${state.uploading ? "Extracting & embedding…" : "Upload and index"}</span></button>
        </div>
      </form>
      ${uploadError}
      <div class="callout" style="margin-top:var(--s4)">${icon("shield")}<div><strong>Owner isolation.</strong> Only documents uploaded under <code>${esc(ctxRef.owner())}</code> are listed or retrieved. Unsupported and corrupted files return a named error.</div></div>
    </div>
  </div>`;
}

function renderHit(h, index) {
  return `<article class="citation">
    <div class="citation-head">
      <span>${esc(formatNumber(h.score, 3))}</span>
      <span class="chip">${esc(h.source_id || h.chunk_id)}</span>
      <span>${esc(h.title || h.filename)}</span>
      ${h.locator ? `<span>· ${esc(h.locator)}</span>` : ""}
    </div>
    <div class="citation-body">${esc(h.text)}</div>
    <div class="citation-foot">
      <span>vector ${esc(formatNumber(h.vector_score, 3))}</span>
      <span>lexical ${esc(formatNumber(h.lexical_score, 3))}</span>
      <span>chunk #${esc(String(h.chunk_index ?? index))}</span>
      ${h.heading ? `<span>heading: ${esc(h.heading)}</span>` : ""}
      ${h.matched_terms && h.matched_terms.length ? `<span>terms: ${esc(h.matched_terms.join(", "))}</span>` : ""}
    </div>
    ${h.explanation ? `<p class="hint">${esc(h.explanation)}</p>` : ""}
  </article>`;
}

function renderRetrieveResult() {
  const r = state.retrieve;
  if (r.loading) return skeletonPanel(5);
  if (r.error) return errorHTML(r.error, { retry: "run-retrieve", retryLabel: "Retry retrieval" });
  if (!r.result) return emptyHTML("search", "Test semantic retrieval", "Ask a question or type keywords. Retrieved passages show their score, locator and the document they came from.");
  const res = r.result;
  const hits = Array.isArray(res.hits) ? res.hits : [];
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">${esc(String(res.candidate_count ?? hits.length))} candidate(s) · ${esc(formatMs(res.elapsed_ms))} · ${esc(res.embedding_model || "embedding model not reported")}</p><p class="panel-title">${res.found ? `${hits.length} passage(s) retrieved` : "No passage matched"}</p></div>
      <span class="badge ${res.found ? "badge-accent" : "badge-warn"}">${res.found ? "found" : "found: false"}</span>
    </div>
    ${res.note ? `<div class="callout" style="margin-bottom:var(--s3)">${icon("info")}<div>${esc(res.note)}</div></div>` : ""}
    ${hits.length ? `<div class="stack-lg">${hits.map(renderHit).join("")}</div>` : emptyHTML("search", "Nothing retrieved", "No stored chunk for this owner passed the score threshold. Try a broader query or upload a relevant document.")}
  </div>`;
}

function renderRetrieveTab() {
  const r = state.retrieve;
  return `<div class="grid-side">
    <div class="panel">
      <div class="panel-head"><div><p class="kicker">POST /api/v1/knowledge/retrieve</p><p class="panel-title">Retrieval test</p></div></div>
      <form id="retrieve-form" class="form-grid" novalidate>
        <div class="field">
          <label for="ret-query">Query</label>
          <textarea class="textarea" id="ret-query" name="query" placeholder="e.g. What is the incident escalation window?" required>${esc(r.query)}</textarea>
          <p class="field-error" data-error-for="query"></p>
        </div>
        <div class="form-row">
          <div class="field"><label for="ret-doc">Restrict to document</label><select class="select" id="ret-doc" name="document_id">${docOptions(r.document_id)}</select></div>
          <div class="field"><label for="ret-limit">Top-k limit</label><input class="input" id="ret-limit" name="limit" type="number" min="1" max="20" value="${esc(String(r.limit))}" /></div>
          <div class="field"><label for="ret-score">Min score (optional)</label><input class="input" id="ret-score" name="min_score" type="number" min="0" max="1" step="0.01" placeholder="server default" value="${esc(r.min_score)}" /></div>
        </div>
        <div class="composer-actions">
          <button class="btn btn-primary" type="submit" ${r.loading ? "disabled" : ""}>${icon("search")}<span>${r.loading ? "Retrieving…" : "Retrieve passages"}</span></button>
          <span class="hint">Returns indexed passages only. No model is called for retrieval.</span>
        </div>
      </form>
    </div>
    <div>${renderRetrieveResult()}</div>
  </div>`;
}

function renderAskResult() {
  const a = state.ask;
  if (a.loading) return skeletonPanel(6);
  if (a.error) return errorHTML(a.error, { retry: "run-ask", retryLabel: "Retry grounded answer" });
  if (!a.result) return "";
  const res = a.result;
  const facts = Array.isArray(res.retrieved_facts) ? res.retrieved_facts : [];
  const warnings = Array.isArray(res.citation_warnings) ? res.citation_warnings : [];
  const invalid = Array.isArray(res.invalid_citations) ? res.invalid_citations : [];
  const factsHtml = facts.length
    ? `<div class="citation-body" style="display:grid;gap:var(--s2)">${facts
        .map((f, i) => `<div><span class="chip chip-accent">${esc(f.source_id || `S${i + 1}`)}</span> <strong>${esc(f.filename || f.document_id || "document")}</strong>${f.locator ? ` · ${esc(f.locator)}` : ""} <span class="hint">score ${esc(formatNumber(f.score, 3))}</span><p style="margin-top:4px">${esc(f.passage)}</p></div>`)
        .join("")}</div>`
    : `<p class="hint">No passages were retrieved for this query, so there are no source facts to show.</p>`;
  let conclusion = "";
  if (res.model_generated && res.model_answer) {
    conclusion = `<div class="answer-model">
      <div class="answer-heading">${icon("terminal", "icon-sm")} Model-generated conclusion — grounded in the passages above</div>
      <p style="white-space:pre-wrap;overflow-wrap:anywhere">${esc(res.model_answer)}</p>
      <div class="citation-foot">
        <span>model ${esc(res.generation_model_id || "—")}</span>
        ${res.cited_source_ids && res.cited_source_ids.length ? `<span>cited ${esc(res.cited_source_ids.join(", "))}</span>` : `<span>no source IDs cited</span>`}
        ${res.generation_elapsed_ms !== null && res.generation_elapsed_ms !== undefined ? `<span>generation ${esc(formatMs(res.generation_elapsed_ms))}</span>` : ""}
      </div>
      ${res.note ? `<p class="hint">${esc(res.note)}</p>` : ""}
    </div>`;
  } else {
    conclusion = `<div class="callout warn">${icon("info")}<div><strong>No model-generated conclusion.</strong> ${esc(res.generation_error || res.note || `Status: ${res.conclusion_status || "retrieval only"}. Passages above are retrieved facts, not a generated answer.`)}</div></div>`;
  }
  const cites = Array.isArray(res.citations) ? res.citations : [];
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="kicker">${esc(res.answer_kind || "rag_answer")} · trace ${esc(res.trace_id || "—")}</p><p class="panel-title">Grounded answer</p></div>
      <div class="chips"><span class="badge ${res.found ? "badge-accent" : "badge-warn"}">${res.found ? "sources found" : "no sources found"}</span><span class="badge">${esc(res.conclusion_status || "")}</span></div>
    </div>
    <div class="answer-blocks">
      <div class="answer-facts">
        <div class="answer-heading">${icon("book", "icon-sm")} Retrieved facts — verbatim from your documents</div>
        ${factsHtml}
      </div>
      ${conclusion}
      ${cites.length ? `<details><summary class="field-label" style="cursor:pointer;min-height:32px;display:flex;align-items:center">Citations returned by the API (${cites.length})</summary><pre class="code-block" style="margin-top:var(--s2)">${esc(JSON.stringify(cites, null, 2))}</pre></details>` : ""}
      ${warnings.length || invalid.length ? `<div class="callout warn">${icon("alert")}<div>${warnings.map((w) => `<div>${esc(typeof w === "string" ? w : JSON.stringify(w))}</div>`).join("")}${invalid.length ? `<div>Invalid citation IDs: ${esc(invalid.join(", "))}</div>` : ""}</div></div>` : ""}
      <div class="tape-meta"><span>total <strong>${esc(formatMs(res.elapsed_ms))}</strong></span><span>retrieval <strong>${esc(formatMs(res.retrieval_elapsed_ms))}</strong></span><span>generation <strong>${res.generation_elapsed_ms === null || res.generation_elapsed_ms === undefined ? "not run" : esc(formatMs(res.generation_elapsed_ms))}</strong></span><span>prompt <strong>${esc(res.prompt_version || "—")}</strong></span></div>
    </div>
  </div>`;
}

function renderAskTab() {
  const a = state.ask;
  return `<div class="panel">
    <div class="panel-head"><div><p class="kicker">POST /api/v1/knowledge/ask</p><p class="panel-title">Ask a grounded question</p></div></div>
    <form id="ask-form" class="form-grid" novalidate>
      <div class="field">
        <label for="ask-query">Question</label>
        <textarea class="textarea" id="ask-query" name="query" placeholder="e.g. Summarise the escalation policy and name its owner." required>${esc(a.query)}</textarea>
        <p class="field-error" data-error-for="query"></p>
      </div>
      <div class="form-row">
        <div class="field"><label for="ask-limit">Top-k passages</label><input class="input" id="ask-limit" name="limit" type="number" min="1" max="20" value="${esc(String(a.limit))}" /></div>
        <div class="field"><label for="ask-max">Max answer tokens</label><input class="input" id="ask-max" name="max_tokens" type="number" min="16" max="2048" value="${esc(String(a.max_tokens))}" /></div>
        <div class="field"><label for="ask-temp">Temperature</label><input class="input" id="ask-temp" name="temperature" type="number" min="0" max="2" step="0.05" value="${esc(String(a.temperature))}" /></div>
        <div class="field"><label for="ask-doc">Restrict to document</label><select class="select" id="ask-doc" name="document_id">${docOptions(a.document_id || "")}</select></div>
      </div>
      <div class="composer-actions">
        <label class="checkbox-row"><input type="checkbox" id="ask-generate" name="generate" ${a.generate ? "checked" : ""} /> Generate a model conclusion (requires a loaded model)</label>
        <span class="spacer"></span>
        <button class="btn btn-primary" type="submit" ${a.loading ? "disabled" : ""}>${icon("zap")}<span>${a.loading ? "Retrieving & generating…" : "Ask with sources"}</span></button>
      </div>
      <p class="field-hint">Retrieved passages are always shown verbatim. The model's conclusion is labelled separately, and only citations returned by the server are displayed.</p>
    </form>
  </div>
  <div id="ask-result">${renderAskResult()}</div>`;
}

function render() {
  const root = section.querySelector("#knowledge-root");
  const tabs = [["documents", "Documents"], ["retrieve", "Retrieval test"], ["ask", "Grounded answer"]];
  let body = "";
  if (state.tab === "documents") body = renderUploadAndDocs();
  else if (state.tab === "retrieve") body = renderRetrieveTab();
  else body = renderAskTab();
  root.innerHTML = `
    ${renderStatusCards()}
    <div class="panel" style="padding:var(--s3) var(--s4)">
      <div class="panel-head" style="margin-bottom:0;align-items:center">
        <div><p class="kicker" style="margin:0">Knowledge workspace</p></div>
        <div class="segmented" role="group" aria-label="Knowledge sections">${tabs.map(([k, l]) => `<button type="button" data-action="set-tab" data-tab="${k}" aria-pressed="${state.tab === k}">${esc(l)}</button>`).join("")}</div>
      </div>
    </div>
    ${body}`;
}

/* ---------- data ---------- */
async function load() {
  if (state.loading) render();
  const [statusRes, docsRes] = await Promise.allSettled([
    api("/api/v1/knowledge/status", { query: { owner_id: ctxRef.owner() } }),
    api("/api/v1/knowledge/documents", { query: { owner_id: ctxRef.owner() } }),
  ]);
  if (statusRes.status === "fulfilled") {
    state.status = statusRes.value;
    state.statusError = null;
  } else state.statusError = statusRes.reason;
  if (docsRes.status === "fulfilled") {
    state.documents = docsRes.value.documents || [];
    state.documentsError = null;
  } else state.documentsError = docsRes.reason;
  state.loading = false;
  render();
}

/* ---------- actions ---------- */
async function upload(event) {
  const form = event.target;
  const input = form.elements.file;
  const file = input.files && input.files[0];
  fieldError(form, "file", "");
  if (!file) {
    fieldError(form, "file", "Choose a document to upload.");
    input.focus();
    return;
  }
  const fd = new FormData();
  fd.append("owner_id", ctxRef.owner());
  fd.append("file", file);
  state.uploading = true;
  state.uploadError = null;
  render();
  try {
    const result = await api("/api/v1/knowledge/documents", { method: "POST", formData: fd, timeout: 300000 });
    const doc = result.document || {};
    toast("Document indexed", { tone: "ok", sub: `${doc.filename || file.name} · ${result.chunks_created} chunks · ${formatNumber(result.tokens, 0)} tokens · ${formatMs(result.duration_ms)}` });
    if (result.warnings && result.warnings.length) toast("Indexing warnings", { tone: "warn", sub: result.warnings.join(" · ") });
    await load();
  } catch (err) {
    state.uploadError = err;
    toast("Upload failed", { tone: "error", sub: err.message });
    render();
    const fresh = section.querySelector("#upload-form");
    if (fresh) fieldError(fresh, "file", "The server rejected this file. Read the error below and adjust it.");
  } finally {
    state.uploading = false;
  }
}

async function reindex(btn, id) {
  setBusy(btn, true, "Reindexing…");
  try {
    const result = await api(`/api/v1/knowledge/documents/${encodeURIComponent(id)}/reindex`, { method: "POST", query: { owner_id: ctxRef.owner() }, timeout: 300000 });
    toast("Document reindexed", { tone: "ok", sub: `${result.chunks_created ?? result.chunk_count ?? "?"} chunks` });
    await load();
  } catch (err) {
    toast("Reindex failed", { tone: "error", sub: err.message });
    setBusy(btn, false);
  }
}

async function removeDoc(id) {
  const doc = state.documents.find((d) => d.document_id === id);
  const ok = await confirmAction({
    title: "Delete this document?",
    message: `“${doc?.title || doc?.filename || id}” and all of its indexed chunks will be removed. This cannot be undone.`,
    confirmLabel: "Delete document",
  });
  if (!ok) return;
  try {
    const result = await api(`/api/v1/knowledge/documents/${encodeURIComponent(id)}`, { method: "DELETE", query: { owner_id: ctxRef.owner() } });
    toast("Document deleted", { tone: "ok", sub: `${result.chunks_deleted} chunks removed` });
    await load();
  } catch (err) {
    toast("Delete failed", { tone: "error", sub: err.message });
  }
}

async function showDocDetail(id) {
  try {
    const doc = await api(`/api/v1/knowledge/documents/${encodeURIComponent(id)}`, { query: { owner_id: ctxRef.owner() } });
    openModal({
      title: doc.title || doc.filename || "Document",
      kicker: "GET /api/v1/knowledge/documents/{document_id}",
      bodyHTML: `<dl class="kv">
          <dt>Document ID</dt><dd class="mono">${esc(doc.document_id)}</dd>
          <dt>Owner</dt><dd class="mono">${esc(doc.owner_id)}</dd>
          <dt>Filename</dt><dd>${esc(doc.filename)}</dd>
          <dt>Format</dt><dd>${esc((doc.format || "").toUpperCase())}</dd>
          <dt>Size</dt><dd>${esc(formatBytes(doc.size_bytes))}</dd>
          <dt>Chunks</dt><dd>${esc(String(doc.chunk_count))}</dd>
          <dt>Embedding</dt><dd>${esc(doc.embedding_model || "—")}</dd>
          <dt>SHA-256</dt><dd class="mono" style="font-size:var(--fs-xs)">${esc(doc.sha256 || "—")}</dd>
          <dt>Created</dt><dd>${esc(formatDate(doc.created_at))}</dd>
          <dt>Updated</dt><dd>${esc(formatDate(doc.updated_at))}</dd>
        </dl>
        ${doc.metadata && Object.keys(doc.metadata).length ? `<pre class="code-block" tabindex="0">${esc(JSON.stringify(doc.metadata, null, 2))}</pre>` : ""}`,
      submitLabel: "Close",
      cancelLabel: "Dismiss",
      async onSubmit() { return true; },
      onOpen() { const foot = document.getElementById("modal-foot"); if (foot) foot.querySelector('[data-modal-close]')?.remove(); },
    });
  } catch (err) {
    toast("Could not load document detail", { tone: "error", sub: err.message });
  }
}

async function runRetrieve() {
  const form = section.querySelector("#retrieve-form");
  if (!form) return;
  const query = state.retrieve.query.trim();
  fieldError(form, "query", query ? "" : "Enter a query to retrieve passages.");
  if (!query) {
    form.elements.query.focus();
    return;
  }
  const body = { owner_id: ctxRef.owner(), query, limit: Math.max(1, Math.min(20, Math.round(Number(state.retrieve.limit) || 5))) };
  const minScore = state.retrieve.min_score === "" ? undefined : Number(state.retrieve.min_score);
  if (minScore !== undefined && Number.isFinite(minScore)) body.min_score = Math.max(0, Math.min(1, minScore));
  if (state.retrieve.document_id) body.document_ids = [state.retrieve.document_id];
  state.retrieve.loading = true;
  state.retrieve.error = null;
  render();
  try {
    state.retrieve.result = await api("/api/v1/knowledge/retrieve", { method: "POST", body });
  } catch (err) {
    state.retrieve.error = err;
    state.retrieve.result = null;
  } finally {
    state.retrieve.loading = false;
    render();
  }
}

async function runAsk() {
  const form = section.querySelector("#ask-form");
  if (!form) return;
  const query = state.ask.query.trim();
  fieldError(form, "query", query ? "" : "Enter a question to ask.");
  if (!query) {
    form.elements.query.focus();
    return;
  }
  const body = {
    owner_id: ctxRef.owner(),
    query,
    limit: Math.max(1, Math.min(20, Math.round(Number(state.ask.limit) || 5))),
    generate: state.ask.generate,
    max_tokens: Math.max(16, Math.min(2048, Math.round(Number(state.ask.max_tokens) || 256))),
    temperature: Math.max(0, Math.min(2, Number(state.ask.temperature))),
  };
  if (state.ask.document_id) body.document_ids = [state.ask.document_id];
  state.ask.loading = true;
  state.ask.error = null;
  render();
  try {
    state.ask.result = await api("/api/v1/knowledge/ask", { method: "POST", body, timeout: 300000 });
  } catch (err) {
    state.ask.error = err;
    state.ask.result = null;
  } finally {
    state.ask.loading = false;
    render();
  }
}

/* ---------- events ---------- */
function bind() {
  section.addEventListener("input", (event) => {
    const el = event.target;
    if (el.id === "ret-query") state.retrieve.query = el.value;
    else if (el.id === "ret-limit") state.retrieve.limit = Number(el.value);
    else if (el.id === "ret-score") state.retrieve.min_score = el.value;
    else if (el.id === "ask-query") state.ask.query = el.value;
    else if (el.id === "ask-limit") state.ask.limit = Number(el.value);
    else if (el.id === "ask-max") state.ask.max_tokens = Number(el.value);
    else if (el.id === "ask-temp") state.ask.temperature = Number(el.value);
  });
  section.addEventListener("change", (event) => {
    const el = event.target;
    if (el.id === "ret-doc") state.retrieve.document_id = el.value;
    else if (el.id === "ask-doc") state.ask.document_id = el.value;
    else if (el.id === "ask-generate") state.ask.generate = el.checked;
  });
  section.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (event.target.id === "upload-form") await upload(event);
    else if (event.target.id === "retrieve-form") await runRetrieve();
    else if (event.target.id === "ask-form") await runAsk();
  });
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "set-tab") {
      state.tab = btn.dataset.tab;
      render();
    } else if (action === "load-knowledge") await load();
    else if (action === "doc-detail") await showDocDetail(btn.dataset.id);
    else if (action === "reindex-doc") await reindex(btn, btn.dataset.id);
    else if (action === "delete-doc") await removeDoc(btn.dataset.id);
    else if (action === "run-retrieve") await runRetrieve();
    else if (action === "run-ask") await runAsk();
  });
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  bind();
  state.loading = true;
  render();
  await load();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  await load();
}
