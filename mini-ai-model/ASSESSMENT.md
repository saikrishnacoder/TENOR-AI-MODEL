# MIE — Repository and Hardware Audit (assessment for approval)

> Historical baseline captured on 2026-12-13, before the current runtime,
> inference engine and modular Studio were implemented. It is retained for
> context and does not describe the current product state. See `PLAN.md` and the
> current test suite for the verified state.

Scope: assessment only. No model was downloaded, no inference component was implemented, and
nothing was integrated with TENOR (grep for "tenor" across the repository returns no matches).

Paths are relative to `mini-ai-model/`, the MIE repository root.

## 1. Hardware assessment (probed on this machine, 2026-12-13)

| Item | Measured value | Source |
|---|---|---|
| OS | Windows 11 10.0.26200, AMD64, host `LAPTOP-6JTE51C1` | `platform` |
| CPU | Intel Core i7-14700HX, 28 logical cores | `platform`, `os.cpu_count()` |
| Physical cores | Not exposed by the Python stdlib on Windows (`null`); Intel lists 20 (8P + 12E) | not probed |
| CPU vector support | AVX2 / AVX-VNNI expected for Raptor Lake; AVX-512 is fused off on hybrid parts. Not probed in code — llama.cpp selects the kernel at runtime | documented, not verified here |
| RAM | 15.71 GB total, 2.53 GB free (83.9 % used at probe time) | `GlobalMemoryStatusEx` |
| Disk (D:) | 323.8 GB total, 224.2 GB free | `shutil.disk_usage` |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB VRAM | `nvidia-smi --query-gpu` |
| GPU driver | 617.14 | `nvidia-smi` |
| CUDA (driver) | 13.4 | `nvidia-smi` header |
| CUDA (runtime) | Not present: PyTorch and the CUDA toolkit are not installed | `importlib`/`PATH` probe |
| Python | 3.12.14 CPython in `.venv` (3.12.10 launcher) | `platform` |

Interpretation:
- The GPU has ~6.1 GB VRAM, of which Windows plus the desktop uses a share; realistically **≈5 GB
  usable** for model weights and KV cache.
- 16 GB RAM with ~2.5 GB free while the browser and this agent run: CPU-only inference of a 1–2 B
  model is fine, a 4 B model on CPU is slow but possible, 7–8 B on CPU is not recommended.
- The 28-thread CPU makes CPU inference viable as the guaranteed fallback, at single-digit to
  low-double-digit tokens/s for ≤2 B Q4 models.

## 2. Repository audit

Existing, working (Phase 1, 38 tests passing at the end of the last verification run):

| File | Lines | State |
|---|---|---|
| `app/main.py` | 82 | App factory, lifespan, SQLite init, static mount — complete |
| `app/api/system.py` | 92 | health / hardware / models endpoints — complete |
| `app/core/config.py` | 83 | `MIE_`-prefixed pydantic-settings — complete |
| `app/core/hardware.py` | 324 | OS/CPU/RAM/disk/GPU/CUDA probe with caching — complete |
| `app/core/logging.py` | 60 | dictConfig-based logging — complete |
| `app/models/schemas.py` | 125 | API contract models — complete |
| `app/models/store.py` | 134 | SQLite registry: scan/upsert/mark-missing — complete for Phase 1 scope |
| `app/inference/base.py` | 39 | Backend protocol + `UnimplementedBackend` — **stub by design** |
| `frontend/` | 522 | Mini AI Studio dashboard, live-wired — complete for Phase 1 scope |
| `tests/` | 406 | 38 tests: startup, config, API, schemas, frontend |

Dependencies installed in `.venv`: fastapi 0.168.0, uvicorn 0.56.0, pydantic 2.14.4,
pydantic-settings 2.16.4, httpx 0.29.0, pytest 9.2.0, python-dotenv, plus their transitive deps.
No torch, no llama.cpp, no numpy, no PyInstaller.

Missing for the target product (all confirmed absent):
- No `pyproject.toml`, no installable package, no `mie` CLI, no SDK, no API client.
- No inference runtime, tokenizer, prompt processor or response generator.
- No memory, RAG/knowledge, reasoning, agent or tool-execution modules.
- No model catalog, licence metadata, SHA-256 verification or download flow; the registry records
  only files already on disk.
- No runtime endpoints (`load`/`unload`/`status`/`generate`), no streaming, no auth.
- No packaging: no PyInstaller spec, no Inno Setup script, no desktop launcher.
- No evaluation or benchmarking harness; no structured performance metrics.
- `app/inference/` holds only the interface; `data/` holds no weights.

Nothing needs deleting. The Phase 1 code is the correct base: hardware detection, config, logging,
SQLite and the dashboard are reused by every later module.

## 3. Model candidates (evaluated against this machine and lower-spec targets)

Sizes are approximate GGUF Q4_K_M for the quantized file, the size that matters for download and
disk. "CPU floor" is the RAM needed to run the quantized model with a 4k context.

| # | Model | Params | Q4_K_M size | Licence | 6 GB VRAM | CPU floor | Notes |
|---|---|---|---|---|---|---|---|
| A | **Qwen2.5-1.5B-Instruct** | 1.5 B | ≈ 1.0 GB | Apache-2.0 | fits fully, large KV headroom | ≈ 2.5 GB | strong instruction following, JSON and tool-call format, 32k context, multilingual |
| B | **Qwen3-4B-Instruct-2507** | 4 B | ≈ 2.5 GB | Apache-2.0 | fits with ~4k–8k context | ≈ 5 GB, slow on CPU | noticeably better reasoning; thinking mode costs latency |
| C | **Llama-3.2-1B-Instruct** | 1.2 B | ≈ 0.85 GB | Llama 3.2 Community Licence | fits fully | ≈ 2.2 GB | good quality; licence imposes attribution and naming duties on redistribution |
| D | **Phi-3.5-mini-instruct** | 3.8 B | ≈ 2.3 GB | MIT | fits with ~4k context | ≈ 5 GB | most permissive licence; strong reasoning for size |
| E | Qwen2.5-0.5B-Instruct | 0.5 B | ≈ 0.4 GB | Apache-2.0 | trivial | ≈ 1.2 GB | fallback for 8 GB-RAM machines; weak reasoning |

**Recommendation:** ship **A (Qwen2.5-1.5B-Instruct, Q4_K_M)** as the default model — Apache-2.0,
≈1 GB download, runs on any 8 GB Windows machine on CPU and fully on this GPU with room for a long
context. Offer **B (Qwen3-4B-Instruct-2507)** as the quality tier for this 6 GB GPU, **D
(Phi-3.5-mini, MIT)** as the permissive-licence alternative, and **E (Qwen2.5-0.5B)** as the
low-spec fallback. Do not make C the default: its licence adds attribution/naming obligations to
every installer that bundles or downloads it.

Caveat: licence names and terms must be re-read from the official model card at download time; the
downloader will refuse a model whose licence was not explicitly acknowledged, and the catalog stores
the SPDX id and licence URL per entry.

Approximate KV-cache cost at fp16, for planning context limits:
Qwen2.5-1.5B (28 layers, 2 KV heads, head_dim 128) ≈ 28 KB/token → 8k ≈ 0.22 GB;
Qwen3-4B (36 layers, 8 KV heads, head_dim 128) ≈ 144 KB/token → 8k ≈ 1.2 GB (4-bit KV halves this).

## 4. Licence analysis

- **Apache-2.0 (A, B, E):** permissive, commercial use allowed, redistribution allowed with the
  licence text and NOTICE, patent grant included. No user-count or naming restrictions. Best fit for
  a distributable engine and installer.
- **MIT (D):** permissive, attribution only. Easiest to redistribute.
- **Llama 3.2 Community Licence (C):** source-available, commercial use under 700 M MAU, but
  redistribution requires passing the licence, "Built with Llama" attribution, derivative naming
  rules, and acceptable-use terms. Workable, but more obligations than Apache/MIT.
- **Gemma Terms of Use (not shortlisted):** custom terms with use restrictions and pass-through
  duties; avoided for the default bundle.
- MIE itself should ship under Apache-2.0 to keep the engine's licence compatible with all of the
  above model choices. **Decision needed:** confirm Apache-2.0 for MIE.

## 5. System architecture (12 modules)

```
mie/
├── core/        config, logging, hardware, errors, events          (M1)
│   ├── manager.py     model manager: catalog + installed state    (M2)
│   ├── loader.py      file resolution, format validation, sha256   (M2)
│   ├── tokenizer.py   token counting, context budgeting            (M3)
│   ├── prompt.py      chat templates, system prompts, truncation   (M3)
│   └── response.py    output parsing, stop sequences, citations    (M3)
├── runtime/     engine lifecycle, device selection, memory         (M4)
│   ├── backends/{base,llamacpp,transformers}.py
│   └── download.py    licence gate, .part download, hash, atomic install
├── reasoning/   planner, step executor, self-check, scratchpad     (M5)
├── memory/      working, episodic, semantic tiers; SQLite store    (M6)
├── knowledge/   ingest, chunk, embed, index (FTS5 + vectors), cite (M7)
├── agents/      registry, orchestration, run records               (M8)
├── tools/       registry, policy, sandbox, approval gate           (M9)
├── evaluation/  suites, graders, benchmark records                 (M10)
├── api/         FastAPI app, security, routes, SSE                 (M11)
├── sdk/         local + HTTP clients, typed models                 (M11)
├── studio/      HTML/CSS/JS dashboard (package data)               (M11)
└── cli.py       serve | doctor | models | run | ingest | eval
```

Desktop packaging (M12) lives outside the import package, in `desktop/` (PyInstaller spec and
launcher) and `installer/` (Inno Setup), and freezes the same `mie` package.

Dependency direction is one-way: `core → runtime → {reasoning, memory, knowledge, tools} → agents →
api → {sdk, studio, cli}`. No module imports FastAPI except `api`; no module imports Django.
`mini` (Django) talks to MIE only through the SDK or REST API.

## 6. Module-by-module implementation plan

| Module | What it delivers | Key tests | Depends on |
|---|---|---|---|
| M1 Core | settings, structured JSON logging, error taxonomy, hardware probe (exists), event bus | config precedence, log shape, hardware honesty | — |
| M2 Model Manager | catalog v2 (licence, sha256, size, min RAM/VRAM), installed-state registry, loader path validation, removal | path traversal refusal, hash mismatch, licence gate, remove-only-inside-root | M1 |
| M3 Inference Engine | backend protocol, llama.cpp CPU backend, tokenizer/context budget, prompt templating, response parsing | conformance suite vs real backend, context overflow, stop tokens | M2 |
| M4 Runtime Manager | device selection, memory estimate, load/unload, VRAM/RAM gating, status, download manager | estimate math, refusal when over budget, double-load, unload frees memory | M2, M3 |
| M5 Reasoning Engine | plan → act → observe loop, step limits, self-check, abort | loop terminator, max-step enforcement, malformed plan handling | M3 |
| M6 Memory Engine | working/episodic/semantic tiers in SQLite, retention, retrieval | scope isolation, retention expiry, retrieval relevance floor | M1 |
| M7 Knowledge/RAG | ingest PDF/MD/TXT, chunk, local embeddings, FTS5 + vector index, citations | chunk offsets, dedupe, citation to source page, empty corpus | M2, M6 |
| M8 Agent Engine | agent definitions, tool allowlist per agent, run records, resume | permission boundary, run persistence, concurrent runs | M5, M9 |
| M9 Tool System | registry, JSON-schema validation, sandboxed FS + HTTP allowlist, approval gate | escape attempts, destructive-command denial, approval bypass | M1 |
| M10 Evaluation | suites, graders (exact/regex/rubric), latency + tok/s records, regression gate | grader correctness, deterministic scoring, report schema | M3 |
| M11 API + SDK + Studio | v1 REST incl. load/generate/stream, token auth, SDK client, dashboard screens | contract tests, SSE, auth rejection, SDK round-trip | M4, M6–M10 |
| M12 Distribution | pyproject + extras, wheel, CLI, PyInstaller, Inno Setup, desktop launcher | fresh-venv install, `--self-test`, installer compile | all |

## 7. Dependencies and installation plan

Base install (API + SDK, no inference): fastapi, uvicorn, pydantic, pydantic-settings, httpx.
Inference: **llama-cpp-python** — CPU wheel for `[cpu]`, CUDA build for `[nvidia]`.
RAG: local embeddings through the same llama.cpp runtime (a small GGUF embedding model) or optional
`sentence-transformers`; SQLite FTS5 from the stdlib. No paid APIs, no Firebase, no cloud calls.
Desktop build: PyInstaller (dev extra) + Inno Setup (external installer authoring tool).
PDF ingest later would add `pypdf` only if PDF support is approved.

Blocking packaging risk, verified: `llama-cpp-python` is published on PyPI as source only
(0.3.38) and needs MSVC Build Tools to compile; prebuilt wheels live on the abetlen wheel index,
which this sandbox cannot reach. Either the index must be network-approved or Build Tools installed
before CPU inference can be claimed.

## 8. Storage and memory requirements

| Item | Disk | Runtime RAM/VRAM |
|---|---|---|
| MIE code + base venv | ≈ 80 MB | ≈ 120 MB |
| llama.cpp CPU wheel | ≈ 40–80 MB | weights + KV |
| llama.cpp CUDA build + CUDA runtime DLLs | ≈ 1.5–2 GB | same + VRAM |
| Qwen2.5-1.5B Q4_K_M | ≈ 1.0 GB | ≈ 1.5 GB weights + 0.2–0.3 GB KV (8k) |
| Qwen3-4B Q4_K_M | ≈ 2.5 GB | ≈ 2.7 GB + 1.2 GB KV (8k) |
| Embedding model (RAG) | ≈ 0.1–0.3 GB | ≈ 0.4 GB |
| Facts/memory DB, RAG index | grows with use; plan 1 GB | disk only |
| PyInstaller onedir (CPU) | ≈ 120–180 MB | — |
| Installer (CPU / CUDA) | ≈ 90 / 1.8 GB compressed | — |

Free space today: 224 GB — sufficient for every combination above (≈ 8 GB total for defaults).

## 9. Testing and benchmarking strategy

- **Unit:** config precedence, catalogue/licence gating, path traversal, hash verification, memory
  estimate, device selection, retention, chunking, tool policy.
- **Backend conformance:** one suite, two targets — the deterministic test double and the real
  llama.cpp backend with the smallest catalogued model.
- **API/SDK:** TestClient + live server, contract schemas, auth/Host rejection, SSE stream, SDK
  round-trip.
- **Integration:** ingest a document → ask a question → assert the answer cites the chunk; run a
  3-step plan with one tool call under an approval gate.
- **Benchmark suite (measured, not claimed):** fixed 12-prompt set per model, reporting prompt-eval
  tok/s, generation tok/s, TTFT, peak RAM, peak VRAM, at 4k and 8k context, CPU vs CUDA offload —
  run only after the model download is approved.
- **Packaging:** wheel in a fresh venv, `mie doctor`, PyInstaller `--self-test`, installer compile.
- **Hardware matrix, honestly:** testable here — i7-14700HX CPU, RTX 4050 Laptop 6 GB, Win 11.
  Not testable here — Windows 10, <16 GB RAM, AMD/Intel GPUs, multi-GPU, Linux: report as untested.

## 10. Estimated development phases

| Phase | Content | Gate |
|---|---|---|
| 1 (done) | Foundation: API, hardware detection, SQLite registry, Studio, 38 tests | complete |
| 2 | Package restructure (`src/mie`), registry v2 + catalog, CLI, SDK skeleton, security hardening | wheel installs cleanly |
| 3 | Runtime + CPU inference: llama.cpp CPU, tokenizer/prompt, load/unload, complete + SSE, Studio live | CPU generation works |
| 4 | Memory + RAG: tiers, ingest, embeddings, citations | cited answer from a real document |
| 5 | Reasoning + agents + secure tools + evaluation harness | 3-step tool run under approval |
| 6 | GPU path, PyInstaller + Inno Setup installers, docs, clean-Windows checklist | installers run on this machine |

## Open decisions before Phase 2

- **Licence of MIE itself:** Apache-2.0 (recommended) or another OSI licence?
- **Default model:** Qwen2.5-1.5B-Instruct (recommended) vs Phi-3.5-mini (MIT) vs Qwen3-4B quality
  tier only.
- **llama.cpp wheels:** allow the abetlen wheel index or install MSVC Build Tools locally?
- **Embeddings for RAG:** GGUF embedding model via llama.cpp (one runtime) vs optional
  `sentence-transformers` (extra ~500 MB torch dependency).
