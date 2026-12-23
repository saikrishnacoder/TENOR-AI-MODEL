# Model manager

The model manager owns everything that happens to model weights on this
machine. It never downloads anything on its own and never ships weights inside
the package: the installed wheel is a few kilobytes of code and metadata.

## Storage layout

Weights live in the model directory, which resolves to

- `MIE_MODEL_DIR` when set,
- otherwise `%LOCALAPPDATA%\MIE\models` (or `<MIE_DATA_DIR>/models` when
  `MIE_DATA_DIR` points somewhere else, as in development).

Each catalog model gets one sub-directory holding its files plus `.part`
partials while a download is running:

```
<model dir>/
  qwen2.5-1.5b-instruct-q4_k_m/
    qwen2.5-1.5b-instruct-q4_k_m.gguf
```

The SQLite registry (`mie.db`) tracks catalog metadata, installations,
lifecycle state and per-model configuration. Deleting `mie.db` loses only
bookkeeping; files on disk are re-discovered by `POST /api/v1/models/discover`.

## Lifecycle

`not_installed → downloading → installed → loading → ready → unloading →
installed`, with `error` reachable from any active state. Every transition is
validated (`src/mie/models/lifecycle.py`); an illegal move fails with
`model_lifecycle_error` (HTTP 409) instead of silently overwriting state.
States persist in the database, so a process restart marks interrupted
downloads and loads as `error` rather than pretending they finished.

## Downloading

`POST /api/v1/models/{model_id}/download` starts a background download and
returns `202`; poll `GET /api/v1/models/{model_id}/download` for progress,
rate and ETA. `DELETE` on the same path cancels; the `.part` file is kept so
the next attempt resumes from where the transfer stopped.

Integrity: each catalog file carries the size and, where the source publishes
one, the SHA-256. The manager verifies both before renaming a download into
place, and a `verify` recomputes the digest of the installed files at any
time. Entries whose upstream repository publishes no verifiable artefact are
listed as `download_available: false` and refused — they are never guessed.

## Licence and source metadata

Every catalog entry carries `licence_spdx`, `licence_url` and `source_url`,
surfaced through the API and shown in the Studio Models panel.

## Catalog entries

`src/mie/resources/catalog/models.json` is the single source of truth. Each
entry lists its files explicitly; `size_bytes` must equal the sum of the
files. Entries without a `files` list (Qwen3 4B and Phi-3.5 mini today, whose
upstream repositories publish no GGUF conversion) stay inspectable but not
downloadable until a verified file source is added.

## HTTP surface

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/models` | Catalog + lifecycle summary |
| GET | `/api/v1/models/storage` | Disk usage per model, quota, untracked files |
| POST | `/api/v1/models/discover` | Re-scan the model directory |
| GET | `/api/v1/models/{id}` | Detail: files, availability, config, digests |
| POST | `/api/v1/models/{id}/download` | Start background download (202) |
| GET/DELETE | `/api/v1/models/{id}/download` | Progress / cancel |
| POST | `/api/v1/models/{id}/load` | Verify + mark ready |
| POST | `/api/v1/models/{id}/unload` | Release |
| POST | `/api/v1/models/{id}/verify` | Re-hash installed files |
| GET/PUT | `/api/v1/models/{id}/config` | Per-model runtime config |
| DELETE | `/api/v1/models/{id}` | Remove files and bookkeeping |

Loading verifies the model, attaches the inference engine's loader and moves it
to `ready`; the loaded model id and readiness are reported by
`GET /api/v1/runtime/status` (`loaded_model`, `inference_ready`,
`model_state`, `gpu_offload`). Unloading releases the weights and returns the
model to `installed`.
