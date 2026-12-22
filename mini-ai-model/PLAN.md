# MIE — Mini Intelligence Engine (Phase 1 Plan)

## Goal and users
A self-hosted AI platform foundation ("Mini AI Studio") for a single developer running it on a
local Windows workstation. Phase 1 delivers a clean, tested foundation: a FastAPI service that
detects and reports the real machine (CPU, RAM, disk, NVIDIA GPU/VRAM/driver/CUDA), a SQLite-backed
model registry, and a dashboard that reads that state live. "Working" means: the API runs, the
dashboard shows true hardware values from the API, and the pytest suite passes.

## Scope
In scope (Phase 1 only):
- Environment/hardware detection module with graceful failure reporting (no invented values).
- FastAPI app: config, logging, health + hardware + model-registry endpoints, OpenAPI docs.
- SQLite store: `models` registry table; startup scan of `data/models` registers discovered files.
- Mini AI Studio dashboard (static HTML/CSS/JS) wired to the live API, with an explicitly
  "not implemented" AI Playground placeholder and an API connection indicator.
- pytest suite (startup, health, hardware, config, schema, frontend serving).
- Docs: README, requirements.txt, .env.example, .gitignore, PowerShell commands.

Out of scope (later phases, not built here): model download/load, inference, training, RAG,
memory, agents, multi-user auth, deployment, PostgreSQL/Redis. The Playground performs no inference.

## Architecture
- **FastAPI + uvicorn** — requested backend; async-ready, OpenAPI for free.
- **SQLite (stdlib `sqlite3`)** — requested local database; one file `data/mie.db`, WAL mode.
- **pydantic-settings** — typed config from env/`.env` with the `MIE_` prefix.
- **Frontend: static HTML/CSS/vanilla JS** served by `StaticFiles` at `/`, fetching `/api/v1/...`.
- **No model runtime** in Phase 1; `app/inference/` holds only the backend interface stub.

Distribution, packaging, profiles and the full product decomposition are specified in
`ARCHITECTURE.md` (revised after Phase 1 for the portable product requirement).

Data model (SQLite):
`models(id INTEGER PK, name TEXT UNIQUE, path TEXT, size_bytes INTEGER, format TEXT,
status TEXT default 'discovered', created_at TEXT)`.

Key routes:
- `GET /api/v1/system/health` — status, version, uptime, db + subsystem checks.
- `GET /api/v1/system/hardware` — OS, Python, Git, CPU, RAM, disk, GPU (nvidia-smi).
- `GET /api/v1/system/models` — registry rows from SQLite (real query, may be empty).
- `GET /docs` — OpenAPI UI; `/openapi.json`.

Auth: none in Phase 1 (single-user local machine); bind to 127.0.0.1 by default.
Storage: `data/mie.db`, model files under `data/models`, logs to stdout (+ optional file).
Hosting: local only. Secrets: none required yet; `.env` is gitignored.

## Risks and assumptions
- `nvidia-smi` is present; if not, GPU fields report `available: false` with a reason instead of
  guessing. CUDA runtime availability requires PyTorch (Phase 2), so only the *driver* CUDA
  version is reported.
- RTX 4050 Laptop 6 GB VRAM is tight for large models: Phase 2 targets ≤3B 4-bit or small custom LM.
- Existing Django project in the parent folder is untouched; MIE lives in `mini-ai-model/`.

## Phase 1: Foundation — detection, API, dashboard, tests
Goal: a runnable, tested FastAPI service whose dashboard shows real hardware from SQLite-backed API.

- [x] Unpack project skeleton (`app/`, `frontend/`, `tests/`, `scripts/`, `configs/`, `data/`).
- [x] Isolated venv (`.venv`) + pinned `requirements.txt`.
- [x] Config, logging, hardware detection, SQLite registry store.
- [x] FastAPI app with health/hardware/models endpoints and static frontend mount.
- [x] Dashboard UI (dark charcoal, green/cyan, responsive, live API wiring, Playground placeholder).
- [x] pytest suite covering startup, endpoints, schemas, config, frontend page (38 tests passed).

Acceptance: `uvicorn` serves `/`, `/docs`, `/api/v1/system/health`, `/api/v1/system/hardware`
showing the machine's real values; `pytest` green.

## Phase 2: Packaging foundation
Goal: the Phase 1 service becomes an installable, importable package without behaviour change.
- [x] Restructure to `src/mie` (config, core, hardware, models, inference, runtime, api, utils, studio resources), URLs unchanged. SDK module deferred to a later phase.
- [x] `pyproject.toml` with base / `[cpu]` / `[nvidia]` / `[transformers]` / `[dev]` extras; single-source version.
- [x] SQLite registry schema v2 (catalog + installations + local-file scan) and bundled `catalog/models.json` with licence, minimum-VRAM and SHA-256 fields (hashes filled at download time in Phase 3).
- [x] CLI (`mie serve|doctor|models|version`); SDK skeleton deferred with the SDK module.
- [x] Security: Host allowlist, model-path containment checks, body size limit, optional bearer token.
- [x] Wheel built and installed into a fresh venv; `pytest` green on the new layout (126 passed).

Acceptance: `pip install .` in a clean venv runs `mie serve` and serves the same endpoints;
`mie doctor` reports the real device; no inference is claimed. Verified with a wheel installed
into a fresh 3.12 venv: `mie version`, `mie doctor`, studio page, CSS and catalog all served.

## Phase 3: Model manager
Goal: reliable, fully local model management — registry, storage, downloads, lifecycle — with no
automatic downloads and no bundled weights.
- [x] Catalog v2: version, per-file URL/size/SHA-256, licence and source metadata; two entries
      (Qwen3 4B, Phi-3.5 mini) carry `download_available: false` because upstream publishes no GGUF.
- [x] SQLite registry v3: state, progress, versions, installation digests and per-model config, with
      in-place migration of existing databases.
- [x] Downloader: resumable HTTP (`Range`), progress, cancellation, size and SHA-256 verification,
      atomic rename; configurable model directory (`MIE_MODEL_DIR`, default `%LOCALAPPDATA%\MIE\models`).
- [x] Lifecycle `not_installed → downloading → installed → loading → ready → unloading → error` with
      validated transitions and restart recovery.
- [x] Availability checks (source, disk, RAM, VRAM, installation), discovery, storage report and quota.
- [x] `/api/v1/models/*` endpoints and Studio Models panel (download progress, load/unload, verify, remove).
- [x] Tests: registry and migration, state machine, downloader resume/failure/checksum, manager and API
      end to end over a real local HTTP server (176 passed).

Acceptance: from the Studio or API a model is downloaded with progress, verified, loaded, unloaded and
removed; a corrupt or missing file is detected; entries without a verified source are refused.

## Phase 4: CPU inference and Playground
Goal: real CPU inference from a verified model installed by the model manager.
- [ ] llama.cpp backend (CPU) behind the backend protocol; conformance tests.
- [ ] Runtime load/unload attaches the backend loader to the model manager's ready state; memory
      estimate and compatibility refusal; status reporting.
- [ ] `/inference/complete` and SSE `/inference/stream`; Studio Playground goes live.
- [ ] Live check: download one small model, generate, unload; GPU still unused.

Acceptance: on this machine, a verified model runs on CPU and the Studio answer streams from it.

## Phase 5: Memory and RAG engines
Goal: persistent memory and cited answers from real local documents.
- [ ] Memory tiers (working, episodic, semantic) in SQLite with retention and scope isolation.
- [ ] Ingest PDF/MD/TXT, chunk with offsets, index with FTS5 plus local embeddings.
- [ ] Retrieval with relevance floor and citations back to the source chunk.
- [ ] API: `/api/v1/memory/*`, `/api/v1/knowledge/*`; Studio memory and knowledge screens.

Acceptance: an ingested document is retrieved and cited in a generated answer, from local data only.

## Phase 6: Reasoning, agents, tools and evaluation
Goal: multi-step autonomous work with a security boundary, and measured quality.
- [ ] Reasoning loop (plan → act → observe) with step limits, abort and self-check.
- [ ] Agent definitions, per-agent tool allowlists, persisted run records and resume.
- [ ] Tool execution: JSON-schema validation, sandboxed file access, HTTP allowlist, approval gate.
- [ ] Evaluation harness: suites, graders, latency/tok/s records, regression report.
- [ ] Live check: three-step plan with one gated tool call, run recorded end to end.

Acceptance: a real multi-step run completes under the approval gate, and the evaluation report is
produced from executed tests.

## Phase 7: GPU path and Windows distribution
Goal: CUDA where VRAM allows, plus installable builds of the same engine.
- [ ] CUDA backend build and device/VRAM gating tested on this RTX 4050 (6 GB).
- [ ] PyInstaller onedir build with `--self-test` smoke check (no manual Python config).
- [ ] Inno Setup CPU and CUDA installers, per-user install, models kept outside the installer.
- [ ] Packaging tests: fresh-venv wheel, exe self-test, installer compile.
- [ ] Docs and clean-Windows checklist executed on a real machine.

Acceptance: the installed app starts, detects hardware, downloads a model and answers on CPU and,
where compatible, on the GPU; untested hardware is listed as such.
