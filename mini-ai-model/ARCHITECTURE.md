# MIE — Portable Product Architecture (proposal for approval)

Status: **design only, no implementation in this turn.** Supersedes the phase sketch in `PLAN.md`
from Phase 1; Phase 1 code is preserved and migrated, not duplicated.

## 1. Product decomposition

| Module | Import / artifact | Responsibility |
|---|---|---|
| **MIE Core** | `mie.core` | Model manager, registry, loader, tokenizer, prompt processor, response generator, hardware detection, configuration, resource monitoring |
| **MIE Runtime** | `mie.runtime` | Device selection, backend lifecycle, load/unload, memory estimation, download + verification, status reporting |
| **MIE SDK** | `mie.sdk` | In-process `MIE` object and HTTP `MIEClient`; typed models shared with the API |
| **MIE API** | `mie.api` | Local FastAPI app, v1 routes, auth/Host checks, static Studio mount |
| **MIE Studio** | `mie/studio/` (package data) | Existing HTML/CSS/JS dashboard, extended with model + playground screens |
| **MIE CLI** | `mie` console script | `serve`, `studio`, `models`, `doctor`, `version` |
| **MIE Desktop** | `desktop/` + `installer/` | PyInstaller onedir build, launcher, Inno Setup installers (CPU and CUDA) |

Core never imports FastAPI, Studio or Django. The API and the SDK both call Core/Runtime; the
desktop app freezes the same `mie` package — one engine, three entry points.

## 2. Repository structure

```
mini-ai-model/
├── pyproject.toml                 # dist: mini-intelligence-engine, import: mie
├── src/mie/
│   ├── __init__.py                # __version__ via importlib.metadata
│   ├── core/{config,hardware,registry,manager,loader,tokenizer,prompt,response,monitoring}.py
│   ├── runtime/
│   │   ├── engine.py devices.py memory.py status.py download.py
│   │   └── backends/{base,llamacpp,transformers}.py
│   ├── sdk/{client,local,types}.py
│   ├── api/{app.py,security.py,routes/{system,models,runtime,inference}.py}
│   ├── studio/{index.html,css/,js/,assets/}
│   ├── resources/{catalog/models.json, logging.json}
│   └── cli.py
├── desktop/{launcher.py, mie.spec, version_info.txt, icons/}
├── installer/{mie.iss, build_installers.ps1}
├── examples/{sdk_quickstart.py, rest_client.py}
├── docs/{install-cpu.md, install-nvidia.md, developer.md, desktop.md, models.md, qa-clean-install.md}
├── tests/{unit,api,runtime,packaging}/
├── scripts/{run_dev.ps1, build_desktop.ps1}
├── data/                          # dev model/db dir (gitignored)
└── PLAN.md  README.md  ARCHITECTURE.md
```

## 3. Migration from Phase 1 (preserve, don't duplicate)

| Phase 1 path | New path | Change |
|---|---|---|
| `app/core/*.py` | `src/mie/core/*.py` | imports only |
| `app/models/schemas.py` | `src/mie/api/schemas.py` + `src/mie/sdk/types.py` | split API contract from SDK |
| `app/models/store.py` | `src/mie/core/registry.py` | schema v2 (below) |
| `app/api/system.py` | `src/mie/api/routes/system.py` | unchanged paths, + security dependency |
| `app/main.py` | `src/mie/api/app.py` (`create_app`) + `cli.py serve` | app factory kept |
| `frontend/` | `src/mie/studio/` | packaged as package data, same page |
| `tests/*.py` | `tests/api`, `tests/unit` | imports updated, assertions kept |
| `requirements.txt`, `configs/logging.json` | `pyproject.toml`, `resources/logging.json` | single source of truth |

Public URLs stay `/`, `/docs`, `/api/v1/system/health|hardware|models` with identical schemas.

### Registry schema v2 (SQLite)

`models` (catalog metadata, from bundled `catalog/models.json`): `id TEXT PK, display_name,
family, params_b REAL, quantization, format, size_bytes, sha256, licence_spdx, licence_url,
source_url, min_ram_gb, min_vram_mb, backend, context_length`.
`installations` (what is on this disk): `model_id FK, path, size_bytes, verified_at, status`
(`missing|downloaded|loading|loaded`). Licence text and source are never inferred from a filename.

## 4. Runtime and backend strategy

- `RuntimeEngine` owns exactly one loaded model; `load(model_id, device, n_ctx, n_gpu_layers)` and
  `unload()` are serialized by a lock; status endpoint reports device, backend, model, timings.
- Backends implement one protocol (`availability`, `load`, `unload`, `generate`, `stream`, `memory_estimate`).
- Primary backend: **llama.cpp (GGUF, Q4_K_M)** — CPU and CUDA from one API, small weights.
  Secondary/optional: **transformers** (`[transformers]` extra) for HF checkpoints, not shipped in
  the default extras.
- Device selection: `auto` → CUDA when a compatible GPU has enough free VRAM for the estimate,
  otherwise CPU. The estimate (`params × bytes_per_weight + KV cache`) is shown before loading and
  the load is refused when it exceeds available VRAM/RAM.
- Memory estimation and compatibility checks are pure functions with unit tests.

## 5. Dependency and installation profiles

`pyproject.toml` (hatchling, `requires-python = ">=3.12,<3.13"`):

| Profile | Command | Adds |
|---|---|---|
| Base API/SDK | `pip install mini-intelligence-engine` | fastapi, uvicorn, pydantic, pydantic-settings, httpx (no inference backend) |
| CPU | `pip install "mini-intelligence-engine[cpu]"` | llama-cpp-python (CPU wheel) |
| NVIDIA | `pip install "mini-intelligence-engine[nvidia]"` | llama-cpp-python (CUDA 12 build, driver ≥ 527 on Windows) |
| Developers | `pip install -e ".[dev]"` | pytest, ruff, build, twine, pyinstaller |
| Desktop build | `.[cpu]` or `.[nvidia]` + pyinstaller | frozen onedir, then Inno Setup |

CPU users never get CUDA libraries. `mie doctor` prints detected device, selected backend and the
exact reason a backend is unavailable.

Known packaging risk: `llama-cpp-python` publishes only an sdist on PyPI (0.3.38); prebuilt wheels
come from the abetlen wheel index, which this sandbox cannot reach, and building the sdist needs
MSVC Build Tools. Phase 3 will resolve this with either the wheel index (needs network approval) or
a local build; until one is proven on this machine, CPU inference is **not** claimed supported.

## 6. Local API surface (v1)

Existing: `GET /api/v1/system/{health,hardware,models}`.
Added: `GET /api/v1/runtime/status`, `POST /api/v1/runtime/load`, `POST /api/v1/runtime/unload`,
`POST /api/v1/models/{id}/download`, `DELETE /api/v1/models/{id}`,
`POST /api/v1/inference/complete`, `POST /api/v1/inference/stream` (SSE), `GET /api/v1/catalog`.

Security: bind `127.0.0.1`; Host-header allowlist (blocks DNS rebinding); JSON body size and prompt
length limits; model paths resolved and required to stay inside the models directory; no shell,
no arbitrary file read; download URLs only from the bundled catalog with SHA-256 verification and an
explicit licence acknowledgement. Token auth (`MIE_REQUIRE_TOKEN=1`, token in `data/secret.key`,
`Authorization: Bearer …`) for the SDK and other local clients; Studio receives the token through
its launcher and keeps it in `sessionStorage`. No secret is ever logged or shipped.

## 7. Model distribution

Weights never ship in the wheel or installer. `catalog/models.json` carries id, family, params,
quantization, size, SHA-256, licence (SPDX + URL), source URL, minimum RAM/VRAM. Downloads go to
`<models_dir>` (`%LOCALAPPDATA%\MIE\models` on Windows, `data/models` for dev), streamed to a
`.part` file, hashed, then atomically renamed; removal deletes only inside the models root.
Candidate small models for 6 GB VRAM / 16 GB RAM: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct,
Llama-3.2-1B-Instruct (licences checked at Phase 3 implementation, Apache-2.0 vs Llama licence).

## 8. Desktop edition

- Two artifacts, built from the same `mie` package: `MIE-Setup-CPU-<ver>.exe` and
  `MIE-Setup-CUDA-<ver>.exe`. One frozen build cannot carry both CPU and CUDA llama.cpp binaries.
- PyInstaller **onedir** (faster start, easier to patch), console-free launcher, `--self-test` flag
  that boots the server on an ephemeral port, hits `/api/v1/system/health`, prints JSON and exits
  with a real exit code so the build can be smoke-tested without a human.
- Inno Setup: per-user install (no admin), Start-menu shortcut, optional "start with Windows",
  uninstaller that leaves models unless the user opts in; unsigned binaries documented as such.
- CUDA DLLs (cudart, cublas) bundled explicitly and tested on a machine with driver only — never
  assumed portable.

## 9. Testing strategy and honest hardware matrix

| Layer | Checks |
|---|---|
| Unit | registry/licence gating, path-traversal refusal, memory estimate math, device selection, config |
| Backend conformance | one suite run against the test double and against the real llama.cpp backend |
| API | TestClient per route, status codes, validation errors, token/Host rejection, SSE stream |
| SDK | local + HTTP clients round-trip against a test server |
| Packaging | wheel built with `python -m build`, installed into a **fresh** venv, `mie doctor` runs; PyInstaller `--self-test`; `iscc` compile of both installers |
| Live | real server, real download of one small model (licence-checked), load → generate → unload |
| Clean Windows | documented checklist in `docs/qa-clean-install.md`; **cannot be executed here** — no VM or second machine, will be reported as untested until you run it |

Tested on this machine (i7-14700HX, 16 GB, RTX 4050 Laptop 6 GB, Win 11): CPU path and single-GPU
CUDA path only. Not tested: Windows 10, <16 GB RAM, AMD/Intel GPUs, multi-GPU, Linux.

## 10. Phase 1 changes required before Phase 2

1. Move code to `src/mie` (behaviour and endpoints unchanged).
2. `pyproject.toml` with extras; `requirements.txt` kept only as the desktop-build lockfile.
3. Registry schema v2 + catalog resource (SQLite migration from Phase 1's `models` table).
4. Studio assets shipped as package data (same page, same endpoints).
5. Security hardening: Host allowlist, path whitelist, size limits, optional token.
6. `mie` CLI entry point and single-source versioning.
7. Tests re-pointed at `mie`; packaging test folder added.
8. Logging config moves into package resources with a user override path.

## 11. Phase plan after approval (no phase starts automatically)

Status note (updated after implementation): packaging, the llama.cpp (GGUF)
model manager with SHA-256 verification, CPU inference with generation and SSE
streaming, memory, RAG, tools, training and evaluation are built in `src/mie`.
Multi-step agent orchestration, CUDA execution and the Windows desktop
installer are not complete. The phase list below is the original plan text,
kept for history; consult `README.md` for what is actually in place.

- **Phase 2 — Packaging foundation:** restructure to `src/mie`, pyproject + extras, CLI, SDK skeleton,
  security hardening, registry v2, wheel-install proof in a fresh venv. No inference claimed.
- **Phase 3 — CPU inference and model distribution:** llama.cpp CPU backend, catalog, download +
  SHA-256 + licence gate, load/unload, `/inference/complete` and SSE stream, Studio playground live.
- **Phase 4 — Memory and RAG:** memory tiers in SQLite, document ingest, local embeddings, FTS5 +
  vector index, retrieval with citations; memory and knowledge screens in Studio.
- **Phase 5 — Reasoning, agents, tools and evaluation:** plan/act/observe loop, agent registry with
  per-agent tool allowlists, sandboxed tool execution with an approval gate, evaluation harness.
- **Phase 6 — GPU path and Windows distribution:** CUDA backend wheel/build, device + VRAM gating,
  PyInstaller `--self-test`, Inno Setup CPU and CUDA installers, clean-Windows checklist.

MIE stays independent: no TENOR, Django or other application integration in any of these phases.

## 12. Assumptions and open decisions

- **A1** `mini-ai-model/` inside the current workspace is the repository root for MIE (parent folder
  is not a git repo; no nested repo created). The Django `mini` repo stays read-only for examples.
- **A2** First real backend is llama.cpp/GGUF; transformers stays optional until a need appears.
- **A3** Two desktop installers (CPU, CUDA) rather than one double-size installer.
- **A4** No code signing certificate: installers ship unsigned, with SmartScreen guidance in docs.
- **A5** Python 3.12 x64 only; no 32-bit, no Windows 7/8.
- **Open:** allow the abetlen wheel index (github.io) for prebuilt llama.cpp wheels, or install MSVC
  Build Tools and compile locally?
- **Open:** is a clean Windows 10/11 VM available for the installer test, or should that stay a
  documented manual checklist?
