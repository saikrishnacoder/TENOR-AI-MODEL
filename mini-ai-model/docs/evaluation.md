# Evaluation and Benchmarking Engine

The evaluation engine measures model quality, reliability and performance with
explicitly labelled score sources. It never invents a score for a missing
response: generation failures are recorded as item errors, and a run fails
clearly when the model or runtime cannot be prepared.

## What is evaluated

| Category | What runs | How it is scored | Source label |
| --- | --- | --- | --- |
| `answer_relevance` | Model generation | Keyword coverage blended with stemmed lexical F1 against a reference answer | `automated_heuristic` |
| `instruction_following` | Model generation | Deterministic checks for word/sentence limits, bullet counts, JSON shape, required/forbidden phrases and case | `automated_heuristic` |
| `factual_consistency` | Model generation | Fraction of required fact groups present as exact phrases/synonyms, plus a separate contradiction indicator for listed forbidden claims | `automated_heuristic` |
| `hallucination` | Model generation | Unanswerable probes check refusal/uncertainty phrases and fabricated claims; reference-grounded items flag numbers absent from the supplied note | `automated_heuristic` |
| `rag_retrieval` | Isolated `KnowledgeManager` over the bundled corpus plus model conclusion | recall@k, MRR, nDCG@k, citation precision, passage coverage and no-answer correctness; grounding, fabricated citations and answer fact coverage | `measured` (ranking) / `automated_heuristic` (answer surfaces) |
| `context_retention` | `SessionManager` + `ConversationManager` over multiple real turns | Fraction of earlier-turn fact groups repeated in the final reply | `automated_heuristic` |
| `reasoning` | Model generation | Exact numeric answer (last number in the reply vs expected value and tolerance) or normalised accepted-answer match | `automated_heuristic` |
| `agent_reliability` | `ToolManager` executing real built-in tools | Expected output fields for valid calls; refusal with the expected error code for malicious or malformed calls | `automated_heuristic` (task success) / `measured` (tool latency) |

Performance metrics are recorded for every timed item: wall latency (mean,
p50, p95, min, max), tokens per second only when the runtime reports token
statistics, prompt/completion token totals, process RSS before/after/peak and
deltas, system available memory before/after, and NVIDIA GPU VRAM
before/after/peak and delta when `nvidia-smi` is available.

Human evaluation is stored in a separate table and returned in separate fields
(`human_evaluations`, `human_evaluation`, `human_metrics`,
`human_regressions`). An automated score never populates a human field and a
human score never overwrites an automated aggregate.

## Datasets

Eight built-in, versioned datasets ship under
`src/mie/resources/evaluation/datasets/` (43 items total), with a
three-document corpus under `src/mie/resources/evaluation/corpus/`. Each run
records each dataset's id, version and SHA-256 over canonical JSON.

Owners can register custom datasets with `POST /api/v1/evaluation/datasets`
(items follow `EvaluationItem` in `src/mie/evaluation/schemas.py`). Custom
datasets are owner-scoped and cannot reuse a built-in dataset id. Datasets with
RAG or agent items need the bundled corpus; custom RAG corpora are not
supported yet.

## API

All routes are under `/api/v1/evaluation` and require `owner_id`:

- `GET /status` — default/recommended model, backend state, dataset and run counts.
- `GET /datasets`, `GET /datasets/{dataset_id}`, `POST /datasets`.
- `POST /runs` — create a `planned` run (does not start automatically).
- `GET /runs`, `GET /runs/{run_id}`, `POST /runs/{run_id}/start` (`?wait=true`
  for synchronous execution; otherwise FastAPI background task and the response
  is the `queued` run).
- `GET /runs/{run_id}/items`, `GET /runs/{run_id}/report`.
- `POST /runs/{run_id}/items/{item_id}/human-evaluation` and
  `GET /runs/{run_id}/human-evaluations`.
- `GET /compare?baseline_run_id=&candidate_run_id=` — model/run comparison.
- `GET /regression?candidate_run_id=&baseline_run_id=&tolerance=0.05` —
  regression check; without an explicit baseline the latest earlier completed
  run with the same dataset digests is used (same model preferred).
- `GET /runs/{run_id}/export?format=json|csv` — downloadable report; the JSON
  report contains per-item results and traces, and the CSV has one row per
  item/metric with source and human columns kept separate.

Run metadata lives in `<data_dir>/evaluation.db` (`MIE_EVALUATION_DB_PATH`).
Each run gets an isolated directory under `<data_dir>/evaluation/runs/<run_id>/`
for its knowledge base, sessions, tool state and exported files under
`<data_dir>/evaluation/exports/`. `MIE_EVALUATION_DIR` overrides the root.

## Repeatability

Defaults are `temperature=0.0`, `seed=42`, `top_p=1.0`,
`repetition_penalty=1.1`, `max_tokens=160`. Every run records its exact
settings, resolved model id, dataset digests and an environment snapshot
(platform, CPU count, RAM, GPU devices and driver).

Re-run with the same model file, dataset digests and settings on a similarly
loaded machine. Temperature 0 and a fixed seed reduce but do not eliminate
runtime nondeterminism (threading, kernels and machine load). For stronger
claims, run repetitions and report spread, and compare runs through the
comparison/regression endpoints rather than comparing runs with different
datasets or `max_tokens`.

## Limitations

- Automated heuristic scores are lexical, constraint-based or indicator-based
  surfaces, not semantic judges or human ratings.
- Hallucination indicators only detect refusal markers, listed forbidden claims
  and numbers absent from supplied reference text; they are not a truth oracle.
- Built-in datasets are small author-written regression sets, not standardized
  public leaderboards.
- RAG evaluation uses a three-document corpus with the locally configured
  embedding backend; results describe that setup, not open-domain RAG.
- Context retention checks only facts in the final reply of short three-turn
  conversations.
- Agent reliability measures deterministic execution through `ToolManager`
  (valid outputs and refusal of invalid calls), not LLM planning or multi-step
  agent loops.
- Tokens per second stays `null` when runtime token statistics are unavailable,
  and VRAM stays `null` when no NVIDIA probe is available. RAM/VRAM sampling is
  before/after each item (plus best-effort process RSS polling), so a short
  transient GPU spike between samples can be missed.
- Human evaluation starts empty and must be supplied by reviewers.

## Running a baseline

```bash
cd mini-ai-model
.venv/Scripts/python.exe -m pytest tests/test_evaluation_metrics.py \
  tests/test_evaluation_engine.py tests/test_evaluation_api.py -q
# Real-model integration test (requires llama-cpp-python and installed weights):
set MIE_RUN_INTEGRATION=1
.venv/Scripts/python.exe -m pytest tests/integration/test_real_evaluation.py -q
```

Baseline through the manager:

```python
from mie.config.settings import Settings
from mie.evaluation import EvaluationManager
from mie.evaluation.schemas import EvaluationRunRequest
from mie.inference.engine import InferenceEngine
from mie.inference.llamacpp import build_backend
from mie.models.manager import ModelManager

settings = Settings()
manager_model = ModelManager(settings)
backend, reason = build_backend()
engine = InferenceEngine(settings, manager_model, backend)
manager_model.loader = engine
evaluation = EvaluationManager(settings, engine=engine, model_manager=manager_model)
run = evaluation.create_run(EvaluationRunRequest(owner_id="local"))
completed = evaluation.start_run("local", run.run_id)
print(evaluation.get_report("local", run.run_id).model_dump_json(indent=2))
```


### Measured baseline

Run `eval_1fb8c4c6ee4a418c` on 2026-12-21 (UTC), all eight built-in datasets
(43 items, 43 completed, 0 failed), model `qwen2.5-1.5b-instruct-q4_k_m`
(integrity verified against the catalog SHA-256), `llama-cpp-python 0.2.90`,
CPU inference, `max_tokens=160`, `temperature=0.0`, `seed=42`, `top_p=1.0`.
Full JSON report: `data/evaluation_baseline_qwen25_1_5b.json` (gitignored).

| Category / metric | Source | n | Mean |
| --- | --- | --- | --- |
| answer_relevance | automated_heuristic | 5 | 0.612 |
| instruction_following | automated_heuristic | 5 | 0.800 |
| factual_consistency | automated_heuristic | 5 | 0.900 |
| contradiction_indicator | automated_heuristic | 5 | 0.000 |
| hallucination_risk | automated_heuristic | 4 | 0.500 |
| uncertainty_acknowledged | automated_heuristic | 2 | 0.000 |
| unsupported_numeric_claims | automated_heuristic | 2 | 0.000 |
| context_retention | automated_heuristic | 3 | 1.000 |
| reasoning_accuracy | automated_heuristic | 6 | 0.667 |
| rag recall@k / MRR / nDCG@k | measured | 4 | 1.000 |
| rag citation_precision / passage_coverage | measured | 4 | 1.000 |
| rag no_answer_correct | measured | 1 | 1.000 |
| rag answer_fact_coverage | automated_heuristic | 4 | 0.750 |
| rag answer_groundedness | automated_heuristic | 4 | 0.491 |
| rag fabricated_citation_indicator | automated_heuristic | 4 | 0.000 |
| agent_task_success | automated_heuristic | 10 | 1.000 |
| agent_tool_latency_ms | measured | 10 | 17.46 ms |
| human evaluation | human | 0 | not supplied |

Measured performance: 43 generation/tool calls timed; model generation latency
mean 3206 ms, p50 1724 ms, p95 10929 ms, max 15015 ms; tokens per second
13.17 mean over 28 calls that reported runtime token statistics; prompt tokens
2272, completion tokens 1732; process RSS 346 MB before, 1251 MB after, 1466 MB
peak. An NVIDIA RTX 4050 Laptop GPU was detected but `nvidia-smi` did not
return VRAM, so VRAM fields are `null` (CPU execution used `n_gpu_layers=0`).
Human evaluation slots start empty and are stored separately.

Runtime note: on this CPU `llama-cpp-python 0.3.38` and `0.3.32` crash at model
load with Windows error `0xc000001d` because their ggml CPU build dispatches
AVX512 code even though the processor cannot execute AVX512 instructions.
Version `0.2.90` reports `AVX512 = 0` and runs real inference correctly; use a
runtime built without AVX512 on affected machines.

Limitations and repeatability are also embedded in every saved report
(`limitations`, `repeatability`) and summarised above: heuristic scores are
lexical/constraint indicators, not semantic or human judgements; datasets are
small authored smoke/regression sets; temperature 0 and a fixed seed improve
but do not guarantee bit-identical repeatability across runs and machines;
latency, tokens per second and memory depend on current machine load.
