# Installing MIE

MIE runs locally on Windows 10/11. The base install needs only Python 3.12; no
model weights, GPU toolkit or cloud account is required. Real inference uses the
llama.cpp runtime (`llama-cpp-python`), installed through the `cpu` or `nvidia`
extra; without it the API reports the backend as unavailable instead of failing.

## Requirements

| Item | Minimum | Notes |
|---|---|---|
| Windows | 10 or 11 (x64) | Developed and tested on Windows 11 26200 |
| Python | 3.12 | 3.12.14 is what the test suite runs on |
| Disk | ~500 MB | Application, virtual environment and `%LOCALAPPDATA%\MIE` data |
| RAM | 8 GB | Model loading is refused with `insufficient_memory` when weights plus KV-cache scratch do not fit |
| NVIDIA driver | optional | Used to report GPU facts and VRAM; GPU offload additionally needs a CUDA-enabled llama.cpp build |
| C++ toolchain | for first runtime install | Visual Studio Build Tools and CMake on Windows when no prebuilt wheel matches your Python version |

## Developer install (editable)

From PowerShell in the repository root (`mini-ai-model`):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Check the install:

```powershell
mie version
mie doctor
mie doctor --json
mie models list
```

Start the local service and open Mini AI Studio:

```powershell
mie serve
# then open http://127.0.0.1:8000/  (API docs at /docs)
```

Run `mie check-local` for a read-only check of the production profile,
installed checkpoint, local API token, inference backend and persistent
stores. It prints statuses without exposing local paths, tokens or
conversation text. For the secured profile use
`mie serve --local-studio --port 8000`. The launcher reserves a process lock
and loopback port before opening the model registry or other stores. If
another process owns this port or data directory, startup fails before
changing its state.

`mie serve --reload` reloads on code changes; `--host` and `--port` override
the configured bind address.

## Dependency profiles

The base package is the API and studio only. Inference backends are extras
that are never pulled in implicitly:

| Extra | Installs | Use when |
|---|---|---|
| *(base)* | fastapi, uvicorn, pydantic, pydantic-settings | API, hardware detection, registry |
| `cpu` | `llama-cpp-python` (CPU) | CPU inference with GGUF models |
| `nvidia` | `llama-cpp-python` (CUDA build) | NVIDIA GPU offload; compile with `CMAKE_ARGS="-DGGML_CUDA=on"` |
| `transformers` | torch, transformers | Optional transformer backend (heavy) |
| `dev` | pytest, httpx, ruff, build, pyinstaller | Development and packaging |

```powershell
pip install -e ".[cpu]"
pip install -e ".[nvidia]"
pip install -e ".[dev]"
```

GPU inference requires a CUDA-enabled llama.cpp build and has not been verified
on this project's test machines; CPU execution is the tested path. After the
runtime installs, `mie doctor` and `/api/v1/runtime/status` report
`backend_available` honestly.

## Configuration

Settings are read, in increasing priority:

1. Built-in defaults
2. `mie.toml` in the working directory (or the file named by `MIE_CONFIG_FILE`)
3. `.env` in the working directory
4. Environment variables prefixed `MIE_`
5. Constructor arguments (tests and embedding)

Every variable is optional. See `.env.example` for the full list. Notes:

- `MIE_DATA_DIR` defaults to `%LOCALAPPDATA%\MIE`; `.env.example` sets `data`
  so development state stays inside the repository (and is git-ignored).
- Lists (`MIE_ALLOWED_HOSTS`, `MIE_CORS_ORIGINS`) accept JSON arrays.
- The host allowlist rejects unknown `Host` headers with HTTP 421. Add the
  hostname you browse with to `MIE_ALLOWED_HOSTS`.
- `MIE_REQUIRE_TOKEN=true` makes the local API require the bearer token stored
  in `<data dir>/secret.key` (created on first start, injected into the studio
  page). Leave it off for single-user localhost use.

Example `mie.toml`:

```toml
environment = "development"
log_level = "DEBUG"
allowed_hosts = ["127.0.0.1", "localhost"]
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `mie` is not recognised | The virtual environment is not activated, or Scripts is not on PATH |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process Bypass` in that shell |
| HTTP 421 `invalid_host` | Add the browse hostname to `MIE_ALLOWED_HOSTS` |
| Hardware shows `gpu.available = false` | No NVIDIA driver / `nvidia-smi` not on PATH; the reason is in the response |
| Port already in use | `mie serve --port 8010` |
