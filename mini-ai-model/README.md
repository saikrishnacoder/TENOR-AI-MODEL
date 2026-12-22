# Mini Intelligence Engine (MIE) — Phase 2

Local, open-source AI platform foundation for a single developer workstation.
Phase 2 turns the Phase 1 prototype into an installable Python package with a
clean module layout, typed configuration, structured logging, hardware
detection, a SQLite model registry and the **Mini AI Studio** dashboard, all
served by a local FastAPI service.

Phase 2 does **not** load models or run inference. The AI Playground is
intentionally disabled and says so.

## What is in place

| Layer | Delivered |
|---|---|
| Package | `src/mie` layout, `pyproject.toml`, `pip install -e ".[dev]"`, `mie` CLI |
| API | FastAPI app factory: `/api/v1/system/health`, `/hardware`, `/models`, `/catalog`, `/resources`, `/api/v1/runtime/status`, `/docs` |
| Detection | OS, Python, Git, CPU, RAM, disk, NVIDIA GPU/VRAM/driver/CUDA, PyTorch presence |
| Runtime | Device choice (CPU/CUDA), threads, context, memory estimate, warnings |
| Storage | SQLite registry (`data/mie.db`): catalog table, installations, local-file scan |
| Models | Bundled catalog with licence and minimum-VRAM metadata; no weights shipped |
| Config | Typed `pydantic-settings`: defaults → `mie.toml` → `.env` → `MIE_*` env vars |
| Logging | Structured console/JSON logging, configurable via `MIE_LOG_*` |
| Frontend | Dark charcoal / green-cyan studio dashboard with sidebar, system status, hardware, models, API status, disabled Playground placeholder |
| Tests | 126 pytest tests over config, hardware probes, registry, runtime, API, security, schemas, CLI and studio page |

## Requirements

- Windows 10/11 (developed on Windows 11)
- Python 3.12
- Git (optional, detected and reported if present)
- NVIDIA driver, for GPU facts. Without it the API reports `gpu.available = false` with a reason.

## Setup (Windows PowerShell)

From the `mini-ai-model` folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Run the service and open the studio:

```powershell
mie serve
# http://127.0.0.1:8000/        Mini AI Studio
# http://127.0.0.1:8000/docs    OpenAPI docs
```

Inspect the machine and the catalog without starting a server:

```powershell
mie version
mie doctor
mie models list
```

Tests:

```powershell
python -m pytest
```

Detailed guides: [installation](docs/installation.md) and
[development](docs/development.md).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/system/health` | Liveness plus component checks (database, model directory, catalog) |
| GET | `/api/v1/system/hardware` | Real hardware facts (`?refresh=true` bypasses the cache) |
| GET | `/api/v1/system/models` | Model files present in the local model directory |
| GET | `/api/v1/system/catalog` | Bundled catalog with installed flags and recommendations |
| GET | `/api/v1/system/resources` | Process and machine resource snapshot |
| GET | `/api/v1/runtime/status` | Device/backend choice, memory estimate, warnings |
| GET | `/docs`, `/openapi.json` | OpenAPI documentation |
| GET | `/` | Mini AI Studio |

## Configuration

Settings come from (in increasing priority) defaults, `mie.toml`
(or `MIE_CONFIG_FILE`), `.env`, `MIE_*` environment variables and constructor
arguments. See `.env.example`. By default data lives in `%LOCALAPPDATA%\MIE`;
`.env.example` sets `MIE_DATA_DIR=data` for development.

Security defaults: bind to `127.0.0.1`, Host allowlist (HTTP 421 on mismatch),
request size limit, optional bearer token (`MIE_REQUIRE_TOKEN=true`).

## Repository layout

```
src/mie/{config,core,hardware,models,inference,runtime,api,utils,resources,studio}
tests/
docs/
```

## Phase 2 limitations

- No inference backend is selected or shipped; `mie.runtime` reports
  `backend = "none"` and the Playground is disabled.
- Catalog SHA-256 hashes are not filled in yet; they are set when model
  download lands (Phase 3).
- CPU/NVIDIA dependency extras are declared but their wheel indexes are decided
  in Phase 3.
- The desktop installer (PyInstaller/Inno Setup) and clean-machine testing are
  later phases.

## Licence

Apache-2.0.
