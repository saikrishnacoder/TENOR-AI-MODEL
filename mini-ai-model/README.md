# Mini Intelligence Engine (MIE)

Open-source AI engine for local workstations and dedicated inference servers.
MIE runs open-weight GGUF models through
[llama.cpp](https://github.com/ggerganov/llama.cpp) (`llama-cpp-python`), with a
local FastAPI service, a SQLite model registry, a Python SDK and the Mini AI
Studio dashboard. Inference runs locally; model downloads use the catalog's
configured sources. Generation failures are returned as typed errors.

In the hosted TENOR AI product, Mini is the model runtime and inference API.
The Django application owns accounts and account-facing runs, memory,
knowledge, datasets, training-job records and evaluations. Mini Studio is a
separate local operator workbench: its chat sessions and lab data are stored
locally and do not sync with Django. See the repository's
[architecture and data ownership map](../docs/ARCHITECTURE.md).

## What is in place

| Layer | Delivered |
|---|---|
| Package | `src/mie` layout, `pyproject.toml`, `pip install -e ".[dev]"`, `mie` CLI |
| Inference | llama.cpp backend for GGUF models: load/unload, text generation, SSE streaming, typed OOM and availability errors |
| Models | Bundled catalog with SHA-256 integrity verification, downloads, lifecycle (`installed → loading → ready → error`), one loaded model at a time |
| API | FastAPI under `/api/v1`: system health/hardware/resources, model catalog, download/load/unload, inference complete/stream, runtime status, knowledge, memory, tools, tasks, training, evaluation |
| SDK | `from mie import MIEEngine` — `load_model`, `generate`, `stream`, memory, knowledge and more |
| Runtime status | `/api/v1/runtime/status` reports the real backend, its availability, the loaded model, inference readiness and lifecycle state |
| Detection | OS, Python, Git, CPU, RAM, disk, NVIDIA GPU/VRAM/driver/CUDA, PyTorch presence |
| Storage | SQLite registry (`data/mie.db`): catalog, installations, lifecycle states, per-model config |
| Config | Typed `pydantic-settings`: defaults → `mie.toml` → `.env` → `MIE_*` env vars |
| Logging | Structured console/JSON logging, configurable via `MIE_LOG_*` |
| Studio | Modular local client: dashboard, streaming and session chat, model manager, memory, knowledge, tools, task planning, evaluation, training and settings |
| Tests | 519+ pytest checks covering config, hardware, registry, runtime, API, security, inference, SDK and Studio assets; real-model integration tests are gated behind `MIE_RUN_INTEGRATION=1` |

## Requirements

- Windows 10/11 (developed on Windows 11); other desktop platforms work where
  `llama-cpp-python` installs
- Python 3.12
- A C++ toolchain (Visual Studio Build Tools and CMake on Windows) when a
  prebuilt wheel is not available for your Python version
- NVIDIA driver for GPU facts. Without it the API reports `gpu.available = false`
  with a reason.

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

## Using Studio

Open **Model Manager**, choose an installed model and select **Load**. Wait for
**Ready for chat** on the dashboard, then open **AI Playground**. The first
message creates a saved conversation. **Direct stream** runs a single prompt
without adding it to that conversation. After a server restart, load the
installed weights again, or use the local startup option below.

### Local startup with release checks

After installing the CPU or GPU runtime and the reviewed Qwen2.5 1.5B
Instruct Q4_K_M weights, start Studio from this directory with the virtual
environment active.

```powershell
mie serve --local-studio --port 8000
# Verify files and persistent stores first
mie check-local
```

This mode binds only to `127.0.0.1`, enables token authentication, disables
cross-origin access and the separate chat service, and verifies the installed
checkpoint before loading it. To use the reviewed smaller model, set
`MIE_STARTUP_MODEL=qwen2.5-0.5b-instruct-q4_k_m`. Missing or changed weights
stop startup. The launcher checks the process lock, port and token before
opening model state. Nothing downloads automatically. Keep one process per registry.
The hosted dashboard connects to Mini's inference-only API. Studio on this
machine is for local model operations and experiments; its operator account
and records are separate from Django accounts and data.

For a separately provisioned service, `MIE_INFERENCE_API_KEY` opts into
non-streaming `POST /v1/chat/completions` during normal `mie serve` startup.
Use a random key of at least 32 printable characters without spaces, distinct
from the Studio token. This key grants no management access. Never publish
the Studio port or send the management token to the dashboard.

Studio uses the same origin as its API. Open Studio on the target server to
switch hosts. In **System Settings**, use **Test connection** to check the
current form values before saving. Changing the owner reloads Studio. An
owner ID groups records and does not authenticate a user. With token
authentication enabled, only a loopback-only server can supply a token
automatically to a local client. A manual token stays in the current tab.

## Tests

Run the Python suite and the dependency-free JavaScript tests with Node 22.7
or newer.

```powershell
python -m pytest
node --test tests/studio_api.test.mjs
```

For real inference checks, install a catalog model and start the local service
on port 8000. Load the model in Studio. Run these commands in another shell
with the same Python environment. The DOM test uses jsdom only for testing.

```powershell
npm install --prefix test_tmp/studio-checks --no-save --package-lock=false --ignore-scripts jsdom@26.1.0
$env:NODE_PATH = (Resolve-Path test_tmp/studio-checks/node_modules).Path
$env:MIE_RUN_INTEGRATION = "1"
python -m pytest -q -rs
node --test tests/studio_live.test.mjs
```

The Python integration tests copy the registry into a temporary directory
and use the installed weights. The Studio test exercises all ten views,
navigation, connection testing, direct streaming and two saved chat turns.
It verifies the history and deletes the session under its unique test owner.
Use a browser for visual checks at desktop and mobile widths.

Detailed guides: [installation](docs/installation.md),
[inference](docs/inference.md) and [development](docs/development.md).
For an always-on NVIDIA GPU deployment, see the repository's
[RunPod deployment guide](../RUNPOD_DEPLOYMENT.md).

## Endpoints (selected)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/system/health` | Liveness plus component checks (database, model directory, catalog) |
| GET | `/api/v1/system/hardware` | Real hardware facts (`?refresh=true` bypasses the cache) |
| GET | `/api/v1/system/resources` | Process and machine resource snapshot |
| GET | `/api/v1/models` | Catalog with lifecycle state and installed flags |
| POST | `/api/v1/models/{id}/download` | Download and verify model weights (SHA-256) |
| POST | `/api/v1/models/{id}/load` | Load an installed model into the runtime |
| POST | `/api/v1/models/{id}/unload` | Release the loaded model |
| POST | `/api/v1/inference/complete` | Text generation |
| POST | `/api/v1/inference/stream` | Server-Sent Events token streaming |
| GET | `/api/v1/runtime/status` | Backend, availability, loaded model, readiness |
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

## Current limitations

- GPU inference requires a CUDA-enabled llama.cpp build; the CUDA extra must be
  compiled locally and CUDA support has not been verified on this project's
  test machines. CPU execution is the tested path.
- There is no Windows desktop installer yet (PyInstaller is a dev extra only).
- Agent orchestration beyond single-step task planning is not implemented.
- Model weights are never bundled; they are downloaded from the catalog and
  verified against SHA-256 digests.
- Performance figures are not published; measure your own hardware with the
  token statistics returned by the API.

## Licence

The Mini engine and Studio code use the [Apache License 2.0](src/mie/studio/assets/LICENSE.txt).
The [third-party notices](src/mie/studio/assets/third-party-notices.txt) identify
icon credits, the evaluation sets and the separately downloaded Qwen weights.
Model and dataset terms apply independently. Review the publisher links in
Models and Training before using or publishing an adapter.
