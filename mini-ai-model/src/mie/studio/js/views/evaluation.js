import { api } from "../api.js";
import { downloadExport } from "../download.js";
import {
  esc, icon, errorHTML, emptyHTML, pill, skeletonCards, skeletonPanel, formatNumber, formatDate, formatMs, formatDuration,
  titleCase, toast, openModal, fieldError, optionalNumber, truncate,
} from "../ui.js";

const state = {
  loading: true,
  error: null,
  status: null,
  datasets: [],
  runs: [],
  datasetsError: null,
  runsError: null,
  form: {
    model_id: "",
    dataset_ids: [],
    max_tokens: 160,
    temperature: 0,
    top_p: 1,
    repetition_penalty: 1.1,
    seed: 42,
    rag_top_k: 3,
    load_model: true,
    notes: "",
  },
  formReady: false,
  submitting: false,
  submitError: null,
  currentRunId: null,
  run: null,
  report: null,
  reportLoading: false,
  reportError: null,
  polling: false,
  pollTimer: null,
  compare: { baseline: null, candidate: "", tolerance: 0.05, result: null, regression: null, loading: false, error: null },
};

let section;
let ctxRef;

const COMPARE_METRICS = [
  ["latency_ms_mean", "Latency mean", "ms", false],
  ["latency_ms_p95", "Latency p95", "ms", false],
  ["tokens_per_second_mean", "Tokens / second", "tok/s", true],
  ["process_rss_mb_peak", "Peak process RSS", "MB", false],
  ["gpu_vram_used_mb_peak", "Peak GPU VRAM", "MB", false],
];

function activeRun(run) {
  return Boolean(run && ["queued", "running"].includes(run.status));
}

function modelsList() {
  return (ctxRef.global.models && ctxRef.global.models.models) || [];
}

function completedRuns() {
  return state.runs.filter((r) => r.status === "completed");
}

function fmtMetric(value, digits = 3) {
  if (value === null || value === undefined) return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return Math.abs(n) >= 1000 ? n.toFixed(0) : n.toFixed(digits).replace(/\.?0+$/, "");
}

/* ---------- render ---------- */
function renderStatus() {
  if (state.error && !state.status) return errorHTML(state.error, { retry: "eval-load" });
  if (!state.status) return skeletonCards(4);
  const s = state.status;
  return `<div class="grid-4">
    <div class="stat accent"><p class="stat-label">Default model</p><p class="u-break-anywhere u-text-sm stat-value">${esc(s.default_model_id || "—")}</p><p class="stat-sub">currently loaded: ${esc(s.loaded_model || "none")}</p></div>
    <div class="stat"><p class="stat-label">Datasets</p><p class="stat-value">${esc(String(s.dataset_count))}</p><p class="stat-sub">${esc(String(state.datasets.length))} available to this owner</p></div>
    <div class="stat"><p class="stat-label">Stored runs</p><p class="stat-value">${esc(String(s.run_count))}</p><p class="stat-sub">this owner only</p></div>
    <div class="stat ${s.backend_available === false ? "danger" : "accent"}"><p class="stat-label">Backend</p><p class="u-text-sm stat-value">${s.backend_available === false ? "Unavailable" : "Available"}</p><p class="stat-sub">${esc(s.backend_reason || "reported by evaluation status")}</p></div>
  </div>`;
}

function renderRunForm() {
  const f = state.form;
  const models = modelsList();
  const options = models.length
    ? models.map((m) => `<option value="${esc(m.model_id)}" ${f.model_id === m.model_id ? "selected" : ""}>${esc(m.display_name || m.model_id)}${m.state === "ready" ? " (loaded)" : ""}</option>`).join("")
    : `<option value="${esc(f.model_id || state.status?.default_model_id || "")}">${esc(f.model_id || state.status?.default_model_id || "default model")}</option>`;
  return `<div class="panel">
    <div class="panel-head"><div><p class="panel-title">New evaluation run</p></div><span class="badge badge-warn">runs on CPU/GPU — may take minutes</span></div>
    <form id="eval-form" class="form-grid" novalidate>
      <div class="field"><label for="ev-model">Model</label><select class="select" id="ev-model" name="model_id">${options}</select><p class="field-hint">The run loads the model if it is not already ready and <code>load_model</code> is on.</p></div>
      <fieldset class="u-fieldset-reset field">
        <legend class="u-mb-label field-label">Datasets (at least one)</legend>
        <div class="u-gap-2 chips">${state.datasets.map((d) => `<label class="checkbox-row"><input type="checkbox" name="dataset_ids" value="${esc(d.dataset_id)}" ${f.dataset_ids.includes(d.dataset_id) ? "checked" : ""} />${esc(d.name)} <span class="chip">${esc(d.dataset_id)}</span></label>`).join("") || `<span class="hint">No datasets loaded.</span>`}</div>
      </fieldset>
      <div class="form-row">
        <div class="field"><label for="ev-maxtok">Max tokens / item</label><input class="input" id="ev-maxtok" name="max_tokens" type="number" min="16" max="2048" value="${esc(String(f.max_tokens))}" /></div>
        <div class="field"><label for="ev-temp">Temperature</label><input class="input" id="ev-temp" name="temperature" type="number" min="0" max="2" step="0.05" value="${esc(String(f.temperature))}" /></div>
        <div class="field"><label for="ev-seed">Seed</label><input class="input" id="ev-seed" name="seed" type="number" min="-1" step="1" value="${esc(String(f.seed))}" /></div>
      </div>
      <div class="form-row">
        <div class="field"><label for="ev-topp">Top-p</label><input class="input" id="ev-topp" name="top_p" type="number" min="0.01" max="1" step="0.01" value="${esc(String(f.top_p))}" /></div>
        <div class="field"><label for="ev-repeat">Repetition penalty</label><input class="input" id="ev-repeat" name="repetition_penalty" type="number" min="0.5" max="2" step="0.05" value="${esc(String(f.repetition_penalty))}" /></div>
        <div class="field"><label for="ev-ragk">RAG top-k</label><input class="input" id="ev-ragk" name="rag_top_k" type="number" min="1" max="20" value="${esc(String(f.rag_top_k))}" /></div>
      </div>
      <div class="field"><label for="ev-notes">Notes (stored with the run)</label><input class="input" id="ev-notes" name="notes" maxlength="1000" placeholder="e.g. baseline after prompt change" value="${esc(f.notes)}" /></div>
      <label class="checkbox-row"><input type="checkbox" id="ev-load" name="load_model" ${f.load_model ? "checked" : ""} /> Load the model if it is not already loaded</label>
      ${state.submitError ? errorHTML(state.submitError, { compact: true }) : ""}
      <div class="composer-actions">
        <button class="btn btn-primary" type="submit" ${state.submitting ? "disabled" : ""}>${icon(state.submitting ? "activity" : "flask")}<span>${state.submitting ? "Queueing run…" : "Start evaluation run"}</span></button>
        <span class="hint">Scores are never fabricated: failed items are stored as errors and excluded from means.</span>
      </div>
    </form>
  </div>`;
}

function renderDatasets() {
  if (state.datasetsError) return errorHTML(state.datasetsError, { retry: "eval-load", compact: true });
  if (!state.datasets.length) return emptyHTML("layers", "No evaluation datasets", "The evaluation service returned zero datasets for this owner.");
  return `<div class="panel">
    <div class="panel-head"><div><p class="panel-title">Evaluation datasets</p></div><span class="badge">${esc(String(state.datasets.length))}</span></div>
    <div class="doc-list">${state.datasets
      .map((d) => `<div class="doc-row">
        <span class="doc-icon">${icon("layers")}</span>
        <div class="doc-main">
          <span class="doc-name">${esc(d.name)}</span>
          <span class="doc-meta"><span>${esc(d.dataset_id)}</span><span>v${esc(d.version || "1")}</span><span>${esc(d.licence || "licence unspecified")}</span><span>${d.builtin ? "built-in" : "custom"}</span></span>
          <span class="hint">${esc(truncate(d.description || "", 130))}</span>
        </div>
        <button class="btn btn-sm" type="button" data-action="preview-dataset" data-id="${esc(d.dataset_id)}">Preview</button>
      </div>`)
      .join("")}</div>
  </div>`;
}

function runProgress(run) {
  const total = Number(run.item_count) || 0;
  const done = Number(run.completed_items) || 0;
  const pct = total ? Math.min(100, (done / total) * 100) : 0;
  return `<progress class="progress ${run.status === "failed" ? "warn" : ""}" max="100" value="${pct}" aria-label="Run progress: ${done} of ${total} items completed"></progress>
    <div class="progress-label"><span>${done} / ${total} completed · ${esc(String(run.failed_items || 0))} failed</span><span>${esc(formatNumber(pct, 0))}%</span></div>`;
}

function renderRunsList() {
  if (state.runsError) return errorHTML(state.runsError, { retry: "eval-load" });
  if (!state.runs.length) return emptyHTML("flask", "No evaluation runs yet", "Fill in the run form above and start the first benchmark. Live progress and results appear here.");
  return `<div class="stack-lg">${state.runs
    .map((r) => `<button class="session-item ${r.run_id === state.currentRunId ? "active" : ""}" type="button" data-action="open-run" data-id="${esc(r.run_id)}" aria-pressed="${r.run_id === state.currentRunId}">
      <span class="session-title">${esc(r.run_id)} <span class="badge ${r.status === "completed" ? "badge-ok" : r.status === "failed" ? "badge-danger" : "badge-info"}">${esc(r.status)}</span></span>
      <span class="session-meta"><span>${esc(r.model_id || r.requested_model_id || "—")}</span><span>${esc(String((r.datasets || []).length))} dataset(s)</span><span>${esc(String(r.completed_items || 0))}/${esc(String(r.item_count || 0))} items</span><span>${esc(formatDate(r.created_at))}</span></span>
      ${activeRun(r) ? `<span class="u-mt-1 u-block">${runProgress(r)}</span>` : ""}
    </button>`)
    .join("")}</div>`;
}

function renderPerformance(perf) {
  if (!perf) return "";
  const cells = COMPARE_METRICS.map(([key, label, unit]) => {
    const v = perf[key];
    const shown = v === null || v === undefined ? "—" : `${formatNumber(v, 2)}${unit === "ms" ? " ms" : unit === "MB" ? " MB" : unit === "tok/s" ? " tok/s" : ""}`;
    return `<div class="stat"><p class="stat-label">${esc(label)}</p><p class="u-text-lg stat-value">${esc(shown)}</p></div>`;
  }).join("");
  return `<div class="u-mt-4 grid-3">${cells}
    <div class="stat"><p class="stat-label">Process RSS delta</p><p class="u-text-lg stat-value">${perf.process_rss_mb_delta === null || perf.process_rss_mb_delta === undefined ? "—" : `${esc(formatNumber(perf.process_rss_mb_delta, 1))} MB`}</p><p class="stat-sub">peak ${perf.process_rss_mb_peak === null || perf.process_rss_mb_peak === undefined ? "—" : `${esc(formatNumber(perf.process_rss_mb_peak, 1))} MB`}</p></div>
    <div class="stat"><p class="stat-label">GPU VRAM peak</p><p class="u-text-lg stat-value">${perf.gpu_vram_used_mb_peak === null || perf.gpu_vram_used_mb_peak === undefined ? "Not measured" : `${esc(formatNumber(perf.gpu_vram_used_mb_peak, 0))} MB`}</p><p class="stat-sub">${perf.gpu_available ? esc(perf.gpu_name || "GPU") : "no GPU reported by the probe"}</p></div>
    <div class="stat"><p class="stat-label">Measured calls</p><p class="u-text-lg stat-value">${esc(String(perf.calls_measured ?? 0))}</p><p class="stat-sub">${esc(String(perf.tokens_per_second_samples ?? 0))} token-rate sample(s)</p></div>
  </div>`;
}

function renderReport() {
  if (!state.currentRunId) {
    return `<div class="panel">${emptyHTML("flask", "Select a run to inspect results", "Reports separate automated heuristics, measured performance and human scores. Limitations and repeatability notes are shown with every completed report.")}</div>`;
  }
  if (state.reportLoading && !state.run) return `<div class="panel">${skeletonPanel(7)}</div>`;
  if (state.reportError && (!state.run || state.run.status === "completed")) return `<div class="panel">${errorHTML(state.reportError, { retry: "reload-report" })}</div>`;
  const run = state.run || (state.report && state.report.run);
  if (!run) return `<div class="panel">${errorHTML(state.reportError || { message: "Run not found" }, { retry: "reload-report" })}</div>`;
  let body = "";
  if (activeRun(run) || run.status === "planned") {
    body = `<div class="callout ${run.status === "planned" ? "warn" : ""}">${icon(run.status === "planned" ? "clock" : "activity")}<div><strong>${run.status === "planned" ? "Planned, not started." : run.status === "queued" ? "Queued." : "Running."}</strong> ${run.status === "planned" ? "Start this run explicitly; it will execute every item through the model." : "Studio polls the run endpoint and reloads the report when it completes."}</div></div>
      ${run.status === "planned" ? `<div class="u-mt-3"><button class="btn btn-primary" type="button" data-action="start-run" data-id="${esc(run.run_id)}">${icon("play")}<span>Start run now</span></button></div>` : ""}
      <div class="u-mt-3">${runProgress(run)}</div>`;
  } else if (run.status === "failed") {
    body = `<div class="error-state" role="alert"><div class="error-state-title">${icon("alert")}<span>Run failed — ${esc(run.error || "unknown error")}</span></div><p>${esc(String(run.failed_items || 0))} of ${esc(String(run.item_count || 0))} items failed or were not completed. Failed items never receive invented scores.</p></div>`;
  } else if (state.report) {
    const report = state.report;
    const r = report.run || run;
    const summary = r.summary || {};
    const cats = summary.categories || [];
    const metricsRows = cats.flatMap((c) => (c.metrics || []).map((m) => `<tr><td>${esc(titleCase(c.category))}</td><td class="mono">${esc(m.metric)}</td><td><span class="badge ${m.source === "measured" ? "badge-info" : "badge-accent"}">${esc(m.source)}</span></td><td class="num">${esc(fmtMetric(m.mean))}</td><td class="num">${esc(fmtMetric(m.min))}</td><td class="num">${esc(fmtMetric(m.max))}</td><td class="num">${esc(String(m.count))}</td></tr>`)).join("");
    const human = summary.human_evaluation || report.human_evaluation || {};
    const humanNote = human.note || "Human scores are stored separately from automated heuristics and are never blended.";
    body = `
      <div class="callout accent">${icon("check")}<div><strong>Completed ${esc(formatDate(r.completed_at))}.</strong> ${esc(String(r.completed_items))} of ${esc(String(r.item_count))} items completed, ${esc(String(r.failed_items || 0))} failed. Measured with <code>max_tokens=${esc(String(r.settings?.max_tokens ?? "?"))}</code>, seed <code>${esc(String(r.settings?.seed ?? "?"))}</code>.</div></div>
      <p class="u-section-label field-label">Automated heuristic scores &amp; measured retrieval metrics</p>
      ${metricsRows ? `<div class="table-wrap"><table class="data"><thead><tr><th>Category</th><th>Metric</th><th>Source</th><th class="num">Mean</th><th class="num">Min</th><th class="num">Max</th><th class="num">n</th></tr></thead><tbody>${metricsRows}</tbody></table></div>` : `<p class="hint">No automated metrics were recorded.</p>`}
      <p class="u-section-label field-label">Measured performance</p>
      ${renderPerformance(summary.performance)}
      <div class="u-mt-4 answer-model">
        <div class="answer-heading">${icon("edit", "icon-sm")} Human evaluation — kept separate</div>
        <p><strong>${esc(String(human.evaluated_items ?? 0))}</strong> item(s) rated by <strong>${esc(String(human.reviewer_count ?? 0))}</strong> reviewer(s)${human.mean_score !== null && human.mean_score !== undefined ? ` · mean score <strong>${esc(formatNumber(human.mean_score, 2))}</strong>` : " · no mean score yet"}.</p>
        <p class="hint">${esc(humanNote)}</p>
      </div>
      ${(report.limitations || []).length ? `<details class="u-mt-4" open><summary class="u-summary-toggle field-label">Limitations</summary><ul class="u-text-small-muted u-list-sm">${report.limitations.map((l) => `<li>${esc(l)}</li>`).join("")}</ul></details>` : ""}
      ${report.repeatability && Object.keys(report.repeatability).length ? `<details class="u-mt-3"><summary class="u-summary-toggle field-label">Repeatability notes</summary><pre class="u-mt-2 code-block" tabindex="0">${esc(JSON.stringify(report.repeatability, null, 2))}</pre></details>` : ""}
      <p class="u-section-label field-label">Item results (${esc(String((report.items || []).length))})</p>
      ${renderItems(report.items || [])}
      <div class="u-mt-4 composer-actions">
        <button class="btn btn-sm" type="button" data-action="export-report" data-id="${esc(r.run_id)}" data-format="json">${icon("download", "icon-sm")}<span>Export JSON</span></button>
        <button class="btn btn-sm" type="button" data-action="export-report" data-id="${esc(r.run_id)}" data-format="csv">${icon("download", "icon-sm")}<span>Export CSV</span></button>
        <span class="hint">Exports are generated by the API for this run and owner.</span>
      </div>`;
  } else {
    body = `<div class="callout">${icon("info")}<div>No report payload is loaded for this run.</div></div>`;
  }
  return `<div class="panel">
    <div class="panel-head">
      <div><p class="panel-title">${esc(run.run_id)} ${pill(run.status)}</p></div>
      <span class="badge ${state.polling ? "badge-info" : ""}">${state.polling ? "polling" : esc(run.model_id || "—")}</span>
    </div>
    ${run.error && run.status !== "failed" ? `<div class="u-mb-3 callout warn">${icon("alert")}<div>${esc(run.error)}</div></div>` : ""}
    ${activeRun(run) ? `<div class="u-mb-3">${runProgress(run)}</div>` : ""}
    ${body}
  </div>`;
}

function humanScoreChip(reviews) {
  const scores = (reviews || []).map((review) => review.score).filter(Number.isFinite);
  if (!scores.length) return "";
  const mean = scores.reduce((sum, score) => sum + score, 0) / scores.length;
  return `<span class="chip chip-accent">human: ${esc(formatNumber(mean, 2))}</span>`;
}

function renderItems(items) {
  if (!items.length) return `<p class="hint">No item results are stored for this run.</p>`;
  const shown = items.slice(0, 200);
  return `<div class="table-wrap"><table class="data">
    <thead><tr><th>Item</th><th>Category</th><th>Response / error</th><th class="num">Latency</th><th class="num">Tok/s</th><th>Automated / human</th><th class="num">Detail</th></tr></thead>
    <tbody>${shown
      .map((it) => `<tr>
        <td class="mono">${esc(it.item_id)}</td>
        <td>${esc(titleCase(it.category))}</td>
        <td>${it.error ? `<span class="badge badge-danger">error</span> <span class="hint">${esc(truncate(it.error, 100))}</span>` : `<span class="u-text-xs">${esc(truncate(it.response || "—", 120))}</span>`}</td>
        <td class="num">${esc(formatMs(it.latency_ms))}</td>
        <td class="num">${it.tokens_per_second === null || it.tokens_per_second === undefined ? "—" : esc(formatNumber(it.tokens_per_second, 1))}</td>
        <td><div class="chips">${(it.automated_scores || []).slice(0, 3).map((s) => `<span class="chip">${esc(s.name)}: ${esc(formatNumber(s.value, 2))}</span>`).join("")}${humanScoreChip(it.human_evaluations)}</div></td>
        <td class="num"><button class="btn btn-sm" type="button" data-action="item-detail" data-id="${esc(it.item_id)}">Inspect</button></td>
      </tr>`)
      .join("")}</tbody>
  </table></div>${items.length > shown.length ? `<p class="u-mt-2 hint">Showing the first ${shown.length} of ${items.length} items; export the run for the full set.</p>` : ""}`;
}

function renderCompare() {
  const c = state.compare;
  const done = completedRuns();
  if (!done.length) {
    return `<div class="panel"><div class="panel-head"><div><p class="kicker">Model comparison</p><p class="panel-title">Compare &amp; regression</p></div></div><p class="hint">No completed runs yet. Finish at least one run to enable regression checks; two completed runs are needed for side-by-side comparison.</p></div>`;
  }
  const opts = (selected) => done.map((r) => `<option value="${esc(r.run_id)}" ${selected === r.run_id ? "selected" : ""}>${esc(r.run_id)} · ${esc(r.model_id || "?")}</option>`).join("");
  const baseline = c.baseline ?? (done.length > 1 ? done[1].run_id : "");
  const candidate = c.candidate || done[0].run_id;
  const comp = c.result;
  const reg = c.regression;
  return `<div class="panel">
    <div class="panel-head"><div><p class="panel-title">Compare runs and check regressions</p></div></div>
    <div class="form-row">
      <div class="field"><label for="cmp-base">Baseline run</label><select class="select" id="cmp-base"><option value="">Automatic for regression</option>${opts(baseline)}</select></div>
      <div class="field"><label for="cmp-cand">Candidate run</label><select class="select" id="cmp-cand"><option value="">Select candidate…</option>${opts(candidate)}</select></div>
      <div class="field"><label for="cmp-tol">Regression tolerance</label><input class="input" id="cmp-tol" type="number" min="0" max="1" step="any" value="${esc(String(c.tolerance))}" /></div>
    </div>
    <div class="u-mt-3 composer-actions">
      <button class="btn btn-primary" type="button" data-action="run-compare" ${done.length < 2 ? "disabled" : ""}>${icon("layers")}<span>Compare${c.loading ? "…" : ""}</span></button>
      <button class="btn" type="button" data-action="run-regression" ${c.loading ? "disabled" : ""}>${icon("activity")}<span>Check regression</span></button>
      ${done.length < 2 ? `<span class="hint">Two completed runs are required for side-by-side comparison.</span>` : ""}
    </div>
    ${c.error ? `<div class="u-mt-3">${errorHTML(c.error, { compact: true })}</div>` : ""}
    ${comp ? `<div class="u-mt-4">
      <div class="callout ${comp.compatible ? "accent" : "warn"}">${icon("info")}<div><strong>${comp.compatible ? "Compatible runs." : "Runs are not directly comparable."}</strong> ${esc(comp.summary)}</div></div>
      ${(comp.warnings || []).length ? `<div class="u-mt-2 callout warn">${icon("alert")}<div>${comp.warnings.map((w) => `<div>${esc(w)}</div>`).join("")}</div></div>` : ""}
      ${(comp.metrics || []).length ? `<div class="u-mt-3 table-wrap"><table class="data"><thead><tr><th>Category</th><th>Metric</th><th>Source</th><th class="num">Baseline</th><th class="num">Candidate</th><th class="num">Delta</th><th>Winner</th></tr></thead><tbody>${comp.metrics.map((m) => `<tr><td>${esc(titleCase(m.category))}</td><td class="mono">${esc(m.metric)}</td><td>${esc(m.source)}</td><td class="num">${esc(fmtMetric(m.baseline))}</td><td class="num">${esc(fmtMetric(m.candidate))}</td><td class="num">${m.delta > 0 ? "+" : ""}${esc(fmtMetric(m.delta))}</td><td><span class="badge ${m.winner === "candidate" ? "badge-ok" : m.winner === "baseline" ? "badge-warn" : ""}">${esc(m.winner || "tie")}</span></td></tr>`).join("")}</tbody></table></div>` : `<p class="u-mt-3 hint">No compatible automated metrics overlap between these runs.</p>`}
    </div>` : ""}
    ${reg ? `<div class="u-mt-4">
      <div class="callout ${reg.status === "pass" ? "accent" : reg.status === "no_baseline" ? "warn" : "danger"}">${icon(reg.status === "pass" ? "check" : "alert")}<div><strong>Regression status: ${esc(titleCase(reg.status))}</strong> (tolerance ${esc(String(reg.tolerance))}). ${esc(reg.summary || "")}</div></div>
      <div class="u-mt-3 grid-4">
        <div class="stat"><p class="stat-label">Checked</p><p class="stat-value">${esc(String(reg.checked_metrics ?? 0))}</p></div>
        <div class="stat ${(reg.regressions || []).length ? "danger" : ""}"><p class="stat-label">Regressions</p><p class="stat-value">${esc(String((reg.regressions || []).length))}</p></div>
        <div class="stat accent"><p class="stat-label">Improvements</p><p class="stat-value">${esc(String((reg.improvements || []).length))}</p></div>
        <div class="stat"><p class="stat-label">Unchanged</p><p class="stat-value">${esc(String(reg.unchanged_metrics ?? 0))}</p></div>
      </div>
      ${(reg.regressions || []).length ? `<ul class="u-list-md u-text-danger u-text-sm">${reg.regressions.map((g) => `<li>${esc(typeof g === "string" ? g : `${titleCase(g.category || "")} / ${g.metric || ""}: ${formatNumber(g.baseline, 3)} → ${formatNumber(g.candidate, 3)} (delta ${formatNumber(g.delta, 3)}, tolerance ${g.tolerance ?? reg.tolerance})`)}</li>`).join("")}</ul>` : ""}
      ${(reg.human_regressions || []).length ? `<p class="u-mt-2 hint">Human-score regressions: ${esc(String(reg.human_regressions.length))}. Human scores are tracked separately.</p>` : ""}
    </div>` : ""}
  </div>`;
}

function render() {
  const root = section.querySelector("#evaluation-root");
  const body = state.loading && !state.status
    ? skeletonPanel(8)
    : `${renderStatus()}
      <div class="grid-side">${renderRunForm()}${renderDatasets()}</div>
      <div class="grid-side">
        <div class="panel"><div class="panel-head"><div><p class="panel-title">Runs</p></div><span class="badge">${esc(String(state.runs.length))}</span></div>${renderRunsList()}</div>
        <div id="eval-report">${renderReport()}</div>
      </div>
      ${renderCompare()}`;
  root.innerHTML = body;
}

/* ---------- data ---------- */
function stopPolling() {
  state.polling = false;
  clearTimeout(state.pollTimer);
  state.pollTimer = null;
}

function schedulePoll() {
  clearTimeout(state.pollTimer);
  if (!activeRun(state.run)) {
    state.polling = false;
    return;
  }
  state.polling = true;
  state.pollTimer = setTimeout(pollRun, section.hidden ? 2500 : 1500);
}

async function pollRun() {
  const id = state.currentRunId;
  if (!id) return;
  try {
    const run = await api(`/api/v1/evaluation/runs/${encodeURIComponent(id)}`, { query: { owner_id: ctxRef.owner() } });
    if (state.currentRunId !== id) return;
    const wasActive = activeRun(state.run);
    state.run = run;
    state.pollError = null;
    const idx = state.runs.findIndex((r) => r.run_id === id);
    if (idx >= 0) state.runs[idx] = run;
    if (wasActive && !activeRun(run)) {
      toast(run.status === "completed" ? "Evaluation run completed" : "Evaluation run failed", { tone: run.status === "completed" ? "ok" : "error", sub: run.status === "completed" ? `${run.completed_items}/${run.item_count} items` : run.error || "" });
      await loadReport(id);
      await loadRuns();
    }
  } catch (err) {
    state.reportError = err;
    stopPolling();
  }
  if (!section.hidden) render();
  if (activeRun(state.run)) schedulePoll();
  else state.polling = false;
}

async function loadRuns() {
  try {
    const data = await api("/api/v1/evaluation/runs", { query: { owner_id: ctxRef.owner(), limit: 50 } });
    state.runs = Array.isArray(data) ? data : data.runs || [];
    state.runsError = null;
  } catch (err) {
    state.runsError = err;
  }
}

async function loadReport(runId) {
  state.reportLoading = true;
  state.reportError = null;
  try {
    const report = await api(`/api/v1/evaluation/runs/${encodeURIComponent(runId)}/report`, { query: { owner_id: ctxRef.owner() } });
    if (state.currentRunId !== runId) return;
    state.report = report;
    state.run = report.run || state.run;
  } catch (err) {
    if (state.currentRunId !== runId) return;
    state.reportError = err;
    state.report = null;
  } finally {
    if (state.currentRunId === runId) state.reportLoading = false;
  }
}

async function openRun(id, { quiet = false } = {}) {
  stopPolling();
  state.currentRunId = id;
  state.run = state.runs.find((r) => r.run_id === id) || null;
  state.report = null;
  state.reportLoading = false;
  state.reportError = null;
  if (!quiet) render();
  try {
    const run = await api(`/api/v1/evaluation/runs/${encodeURIComponent(id)}`, { query: { owner_id: ctxRef.owner() } });
    if (state.currentRunId !== id) return;
    state.run = run;
    state.reportError = null;
    const idx = state.runs.findIndex((r) => r.run_id === id);
    if (idx >= 0) state.runs[idx] = run;
    if (run.status === "completed") await loadReport(id);
  } catch (err) {
    if (state.currentRunId !== id) return;
    state.reportError = err;
  }
  if (!section.hidden) render();
  if (activeRun(state.run)) schedulePoll();
}

async function load() {
  if (state.loading) render();
  const [statusRes, datasetsRes, runsRes] = await Promise.allSettled([
    api("/api/v1/evaluation/status", { query: { owner_id: ctxRef.owner() } }),
    api("/api/v1/evaluation/datasets", { query: { owner_id: ctxRef.owner() } }),
    api("/api/v1/evaluation/runs", { query: { owner_id: ctxRef.owner(), limit: 50 } }),
  ]);
  if (statusRes.status === "fulfilled") {
    state.status = statusRes.value;
    state.error = null;
    if (!state.form.model_id) state.form.model_id = state.status.default_model_id || "";
  } else {
    state.error = statusRes.reason;
    state.status = null;
  }
  if (datasetsRes.status === "fulfilled") {
    state.datasets = Array.isArray(datasetsRes.value) ? datasetsRes.value : datasetsRes.value.datasets || [];
    state.datasetsError = null;
    if (!state.formReady) {
      state.form.dataset_ids = state.datasets.map((d) => d.dataset_id);
      state.formReady = true;
    } else {
      state.form.dataset_ids = state.form.dataset_ids.filter((id) => state.datasets.some((d) => d.dataset_id === id));
    }
  } else state.datasetsError = datasetsRes.reason;
  if (runsRes.status === "fulfilled") {
    state.runs = Array.isArray(runsRes.value) ? runsRes.value : runsRes.value.runs || [];
    state.runsError = null;
  } else state.runsError = runsRes.reason;
  state.loading = false;
  const c = state.compare;
  const done = completedRuns();
  if (c.candidate && !done.some((r) => r.run_id === c.candidate)) c.candidate = "";
  if (c.baseline && !done.some((r) => r.run_id === c.baseline)) c.baseline = "";
  if (state.currentRunId) {
    const fresh = state.runs.find((r) => r.run_id === state.currentRunId);
    if (fresh) state.run = fresh;
    if (state.run && state.run.status === "completed" && !state.report) await loadReport(state.currentRunId);
  }
  render();
}

/* ---------- actions ---------- */
async function submitRun() {
  const f = state.form;
  state.submitError = null;
  const form = section.querySelector("#eval-form");
  const checked = Array.from(section.querySelectorAll('#eval-form input[name="dataset_ids"]:checked')).map((x) => x.value);
  if (!checked.length) {
    state.submitError = { message: "Select at least one dataset for the evaluation run." };
    render();
    return;
  }
  const body = {
    owner_id: ctxRef.owner(),
    model_id: form.elements.model_id.value || null,
    dataset_ids: checked,
    max_tokens: Math.max(16, Math.min(2048, Math.round(Number(f.max_tokens) || 160))),
    temperature: Math.max(0, Math.min(2, Number(f.temperature) || 0)),
    top_p: Math.max(0.01, Math.min(1, Number(f.top_p) || 1)),
    repetition_penalty: Math.max(0.5, Math.min(2, Number(f.repetition_penalty) || 1.1)),
    seed: Math.round(Number(f.seed) || 0),
    rag_top_k: Math.max(1, Math.min(20, Math.round(Number(f.rag_top_k) || 3))),
    load_model: f.load_model,
    notes: f.notes.trim() || null,
  };
  state.submitting = true;
  render();
  try {
    const run = await api("/api/v1/evaluation/runs", { method: "POST", body, timeout: 120000 });
    state.currentRunId = run.run_id;
    state.run = run;
    state.report = null;
    state.runs = [run, ...state.runs.filter((r) => r.run_id !== run.run_id)];
    await startRun(run.run_id, { alreadyRendered: false });
  } catch (err) {
    state.submitError = err;
    toast("Could not create evaluation run", { tone: "error", sub: err.message });
  } finally {
    state.submitting = false;
    await loadRuns();
    render();
  }
}

async function startRun(id, { alreadyRendered = true } = {}) {
  try {
    const run = await api(`/api/v1/evaluation/runs/${encodeURIComponent(id)}/start`, {
      method: "POST", query: { owner_id: ctxRef.owner(), wait: "false" }, timeout: 60000,
    });
    state.run = run;
    state.currentRunId = id;
    const idx = state.runs.findIndex((r) => r.run_id === id);
    if (idx >= 0) state.runs[idx] = run;
    else state.runs.unshift(run);
    toast("Run started", { tone: "ok", sub: `${run.run_id} · polling progress` });
    if (alreadyRendered) render();
    schedulePoll();
  } catch (err) {
    state.reportError = err;
    toast("Could not start run", { tone: "error", sub: err.message });
    if (alreadyRendered) render();
  }
}

async function previewDataset(id) {
  try {
    const ds = await api(`/api/v1/evaluation/datasets/${encodeURIComponent(id)}`, { query: { owner_id: ctxRef.owner() } });
    const items = ds.items || [];
    openModal({
      title: ds.name || id,
      kicker: `GET /api/v1/evaluation/datasets/${id}`,
      submitLabel: "Close",
      cancelLabel: "Dismiss",
      bodyHTML: `<dl class="kv">
          <dt>Dataset ID</dt><dd class="mono">${esc(ds.dataset_id)}</dd>
          <dt>Version</dt><dd>${esc(ds.version || "—")}</dd>
          <dt>Licence</dt><dd>${esc(ds.licence || "unspecified")}</dd>
          <dt>Source</dt><dd>${esc(ds.source || "—")}</dd>
          <dt>Items</dt><dd>${esc(String(items.length))}</dd>
        </dl>
        <p class="u-text-small-muted">${esc(ds.description || "")}</p>
        <div class="stack-lg">${items
          .map((it) => `<div class="memory-card"><div class="memory-meta"><span class="chip">${esc(it.item_id)}</span><span class="chip">${esc(it.category)}</span>${it.expect_error_code ? `<span class="chip">expect error: ${esc(it.expect_error_code)}</span>` : ""}</div><p class="u-pre-wrap memory-content">${esc(it.prompt)}</p>${it.reference_answer || it.reference_text ? `<p class="hint"><strong>Reference</strong> ${esc(it.reference_answer || it.reference_text)}</p>` : ""}</div>`)
          .join("")}</div>`,
      async onSubmit() { return true; },
      onOpen() { const foot = document.getElementById("modal-foot"); if (foot) foot.querySelector('[data-modal-close]')?.remove(); },
    });
  } catch (err) {
    toast("Could not load dataset preview", { tone: "error", sub: err.message });
  }
}

function showItemDetail(itemId) {
  const report = state.report;
  const item = report && (report.items || []).find((x) => x.item_id === itemId);
  if (!item) {
    toast("Item not found in the loaded report", { tone: "warn" });
    return;
  }
  const scores = (item.automated_scores || []).map((s) => `<tr><td>${esc(s.name)}</td><td><span class="badge ${s.source === "measured" ? "badge-info" : "badge-accent"}">${esc(s.source)}</span></td><td class="num">${esc(formatNumber(s.value, 3))}</td></tr>`).join("");
  const humans = (item.human_evaluations || []).map((h) => `<tr><td>${esc(h.reviewer)}</td><td class="num">${esc(formatNumber(h.score, 2))}</td><td>${esc(h.notes || "")}</td><td>${esc(formatDate(h.updated_at))}</td></tr>`).join("");
  openModal({
    title: `Item ${item.item_id}`,
    kicker: `GET /api/v1/evaluation/runs/${state.currentRunId}/items`,
    submitLabel: "Save human evaluation",
    cancelLabel: "Close",
    bodyHTML: `<dl class="kv"><dt>Category</dt><dd>${esc(titleCase(item.category))}</dd><dt>Latency</dt><dd>${esc(formatMs(item.latency_ms))}</dd><dt>Tokens</dt><dd>${esc(String(item.completion_tokens ?? "—"))} out / ${esc(String(item.prompt_tokens ?? "—"))} in</dd><dt>Finish reason</dt><dd>${esc(item.finish_reason || "—")}</dd></dl>
      <div><p class="u-mb-label field-label">Prompt</p><pre class="code-block" tabindex="0">${esc(item.prompt)}</pre></div>
      <div><p class="u-mb-label field-label">Model response</p><pre class="code-block" tabindex="0">${esc(item.error ? `ERROR: ${item.error}` : item.response || "(empty)")}</pre></div>
      ${scores ? `<div class="table-wrap"><table class="data"><thead><tr><th>Automated score</th><th>Source</th><th class="num">Value</th></tr></thead><tbody>${scores}</tbody></table></div>` : ""}
      ${humans ? `<div class="table-wrap"><table class="data"><thead><tr><th>Reviewer</th><th class="num">Score</th><th>Notes</th><th>Updated</th></tr></thead><tbody>${humans}</tbody></table></div>` : `<p class="hint">No human evaluations yet for this item.</p>`}
      <fieldset class="u-review-fields">
        <legend class="u-px-2 field-label">Add human evaluation (stored separately)</legend>
        <div class="form-row">
          <div class="field"><label for="he-reviewer">Reviewer</label><input class="input" id="he-reviewer" name="reviewer" maxlength="100" required placeholder="your name" /></div>
          <div class="field"><label for="he-score">Score (0–1)</label><input class="input" id="he-score" name="score" type="number" min="0" max="1" step="any" required placeholder="e.g. 0.75" /></div>
        </div>
        <div class="field"><label for="he-notes">Notes</label><textarea class="textarea" id="he-notes" name="notes" maxlength="4000" placeholder="Why did you give this score?"></textarea></div>
      </fieldset>`,
    async onSubmit(fd) {
      const reviewer = String(fd.get("reviewer") || "").trim();
      const score = optionalNumber(fd.get("score"));
      if (!reviewer) return "Reviewer is required.";
      if (!Number.isFinite(score) || score < 0 || score > 1) return "Score must be a number between 0 and 1.";
      await api(`/api/v1/evaluation/runs/${encodeURIComponent(state.currentRunId)}/items/${encodeURIComponent(item.item_id)}/human-evaluation`, {
        method: "POST",
        query: { owner_id: ctxRef.owner() },
        body: { reviewer, score, notes: String(fd.get("notes") || "").trim() || null },
      });
      toast("Human evaluation saved", { tone: "ok", sub: `${reviewer} · score ${score}` });
      await loadReport(state.currentRunId);
      render();
      return true;
    },
  });
}

async function runCompare(kind) {
  const c = state.compare;
  const baseline = section.querySelector("#cmp-base").value;
  const candidate = section.querySelector("#cmp-cand").value;
  const tolerance = Number(section.querySelector("#cmp-tol").value);
  c.baseline = baseline;
  c.candidate = candidate;
  c.tolerance = tolerance;
  c.error = null;
  if (!candidate || (kind === "compare" && !baseline)) {
    c.error = { message: kind === "compare" ? "Choose both a baseline run and a candidate run." : "Choose a candidate run." };
  } else if (baseline === candidate) {
    c.error = { message: "Choose two different runs." };
  } else if (kind === "regression" && !(tolerance > 0 && tolerance <= 1)) {
    c.error = { message: "Regression tolerance must be greater than 0 and at most 1." };
  }
  if (c.error) {
    render();
    return;
  }
  c.loading = true;
  render();
  try {
    if (kind === "compare") {
      c.result = await api("/api/v1/evaluation/compare", { query: { owner_id: ctxRef.owner(), baseline_run_id: baseline, candidate_run_id: candidate } });
    } else {
      c.regression = await api("/api/v1/evaluation/regression", { query: { owner_id: ctxRef.owner(), baseline_run_id: baseline, candidate_run_id: candidate, tolerance } });
    }
  } catch (err) {
    c.error = err;
  } finally {
    c.loading = false;
    render();
  }
}

/* ---------- events ---------- */
function bind() {
  section.addEventListener("input", (event) => {
    const el = event.target;
    const map = { "ev-notes": "notes", "ev-maxtok": "max_tokens", "ev-temp": "temperature", "ev-topp": "top_p", "ev-repeat": "repetition_penalty", "ev-seed": "seed", "ev-ragk": "rag_top_k" };
    if (map[el.id]) state.form[map[el.id]] = el.value;
    if (el.id === "cmp-tol") state.compare.tolerance = Number(el.value) || 0;
  });
  section.addEventListener("change", (event) => {
    const el = event.target;
    if (el.id === "ev-model") state.form.model_id = el.value;
    else if (el.id === "ev-load") state.form.load_model = el.checked;
    else if (el.id === "ev-form") { /* noop */ }
    else if (el.name === "dataset_ids" && el.closest("#eval-form")) {
      state.form.dataset_ids = Array.from(section.querySelectorAll('#eval-form input[name="dataset_ids"]:checked')).map((x) => x.value);
    } else if (el.id === "cmp-base") state.compare.baseline = el.value;
    else if (el.id === "cmp-cand") state.compare.candidate = el.value;
  });
  section.addEventListener("submit", async (event) => {
    if (event.target.id !== "eval-form") return;
    event.preventDefault();
    if (state.submitting) return;
    await submitRun();
  });
  section.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-action], [data-retry]");
    if (!btn) return;
    const action = btn.dataset.action || btn.dataset.retry;
    if (action === "eval-load") {
      state.loading = true;
      state.error = null;
      await load();
    } else if (action === "preview-dataset") await previewDataset(btn.dataset.id);
    else if (action === "open-run") await openRun(btn.dataset.id);
    else if (action === "start-run") {
      btn.disabled = true;
      await startRun(btn.dataset.id);
    } else if (action === "reload-report") {
      if (state.currentRunId) {
        await openRun(state.currentRunId);
        if (state.reportError) toast("Could not load report", { tone: "error", sub: state.reportError.message });
      }
    } else if (action === "export-report") {
      const { id, format } = btn.dataset;
      await downloadExport(btn, `/api/v1/evaluation/runs/${encodeURIComponent(id)}/export`,
        { owner_id: ctxRef.owner(), format }, `${id}_evaluation.${format}`);
    } else if (action === "item-detail") showItemDetail(btn.dataset.id);
    else if (action === "run-compare") await runCompare("compare");
    else if (action === "run-regression") await runCompare("regression");
  });
}

export async function init(root, ctx) {
  section = root;
  ctxRef = ctx;
  bind();
  // A direct link can open before the model catalog has finished loading.
  if (!ctx.global.loadedAt) await ctx.refreshGlobal({ quiet: true });
  await load();
}

export async function refresh(root, ctx) {
  section = root;
  ctxRef = ctx;
  await load();
  if (state.currentRunId && activeRun(state.run)) schedulePoll();
}
