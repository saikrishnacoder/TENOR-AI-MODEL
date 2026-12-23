# Developing MIE

## Layout

```
src/mie/
  __init__.py        version (single source: [tool.hatch.version])
  cli.py             mie serve | doctor | models list | version
  config/            settings (env/.env/TOML) and config-file resolution
  core/              structured logging, exceptions hierarchy, monitoring
  hardware/          CPU/RAM/disk/system probes, nvidia-smi parsing, cache
  models/            schemas, SQLite registry, bundled catalog + licences
  inference/         llama.cpp backend, engine, types (real GGUF inference)
  runtime/           runtime configuration and truthful status reporting
  api/               FastAPI app factory, security middleware, routes
  utils/             path and time helpers
  resources/         packaged defaults (logging.json) and the model catalog
  studio/            Packaged modular Mini AI Studio (HTML/CSS/JS) served at /
    js/views/        dashboard, playground, models, memory, knowledge, tools, tasks, evaluation, training, settings
tests/               pytest suite, one module per package
docs/                installation and development guides
```

Module rules:

- `config`, `core`, `utils` depend on nothing inside `mie` except each other.
- `hardware`, `models`, `inference`, `runtime` may use the base layers only.
- `api` composes everything; nothing imports `api`.
- The studio talks to the app over HTTP only; no server-side coupling.
- Windows paths come from `pathlib.Path`; never build paths by string join.

## Working in the repository

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Tests:

```powershell
python -m pytest                 # whole suite
python -m pytest tests/test_api.py -k health
```

The suite needs no network, GPU or model weights. Hardware probes are covered
with recorded `nvidia-smi` output through monkeypatched runners; the live-probe
tests assert shape, not machine-specific values.

Lint and format:

```powershell
ruff check src tests
ruff format --check src tests
```

Run the service against the working tree:

```powershell
mie serve --reload
```

## Adding a module

1. Create the package under `src/mie/<name>/` with `__init__.py` that exports
   the public names and sets `__all__`.
2. Put pydantic models in `schemas.py` (or a `schemas/` package) and pure logic
   beside them; keep FastAPI wiring in `api/routes/`.
3. Add a test module `tests/test_<name>.py`; fixtures that touch disk use the
   `tmp_path` fixture from `tests/conftest.py`, which keeps scratch directories
   inside the project (sandbox-safe) and removes them at exit.
4. Register routes in `api/app.py`; update this document's layout table.

## Versioning

`src/mie/__init__.py` holds `__version__`; `pyproject.toml` reads it via
`[tool.hatch.version]`. Bump it there only.

## Packaging

`pyinstaller` and `build` are in the `dev` extra. The Python package builds
with `python -m build`; there is no PyInstaller spec, desktop installer or
tested clean-machine install yet.
