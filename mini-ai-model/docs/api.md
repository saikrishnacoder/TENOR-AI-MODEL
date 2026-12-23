# MIE REST API usage guide

The MIE REST API exposes the local engine to applications on the same machine.
It is served by FastAPI and is versioned: every capability route lives under
`/api/v1`, and `GET /health` sits at the root for probes.

## Running the server

```bash
cd mini-ai-model
.venv/Scripts/python.exe -m mie serve
```

The server binds to `127.0.0.1:8000` by default (`MIE_HOST`, `MIE_PORT`). Do not
bind to `0.0.0.0` unless you understand the exposure; there is no user login.

- Interactive docs: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- OpenAPI schema: http://127.0.0.1:8000/openapi.json

## Security defaults

- **Localhost only.** `MIE_HOST` defaults to `127.0.0.1`.
- **Host header allowlist.** Requests whose `Host` is not in `MIE_ALLOWED_HOSTS`
  are rejected with `421`.
- **Optional bearer token.** Set `MIE_REQUIRE_TOKEN=true` to require
  `Authorization: Bearer <token>` on `/api/*` routes. The token is read from
  `<data_dir>/secret.key` (`MIE_TOKEN_FILENAME`), created randomly on first use
  with owner-only permissions. `GET /health` stays open for probes. If the token
  file cannot be read, the API rejects requests rather than running open.
- **Request body limit.** Bodies larger than `MIE_MAX_REQUEST_BYTES` are
  rejected with `413` before parsing.
- **CORS off by default.** Only origins listed in `MIE_CORS_ORIGINS` (a JSON
  array) receive CORS headers. `GET`, `POST`, `PUT`, `PATCH` and `DELETE` are
  allowed with `Authorization`, `Content-Type` and `X-Request-ID`; browser
  clients can read the `X-Request-ID` and `X-Generation-ID` response headers.
- **No administrative surface.** Routes cover health, hardware, model install
  status, load/unload of installed models, generation, memory, knowledge and
  task planning. There is no endpoint for arbitrary shell, filesystem browsing
  or deletion of unrelated data.

## Cross-cutting behaviour

Every response carries an `X-Request-ID` header. Send your own
`X-Request-ID` (letters, digits, `.`, `_`, `-`, up to 64 characters) to have it
echoed back; otherwise the server generates one. The same id appears in the
server log line for the request and in error payloads.

Errors use one shape:

```json
{
  "error": {
    "code": "model_not_loaded",
    "message": "Load a model before requesting a task plan.",
    "details": {},
    "request_id": "trace-err-1"
  }
}
```

Common codes: `validation_error` (422, unknown fields and bad types are
rejected), `model_not_found` (404), `model_not_loaded` (409), `task_not_found`
(404), `task_plan_failed` (stored on the task record when the model output is
not a valid plan), `request_timeout` (504), `authentication_required` (401),
`misdirected_request` (421, disallowed `Host`) and `payload_too_large` (413).

Requests under `/api/` have a server-side time limit,
`MIE_REQUEST_TIMEOUT_SECONDS` (default 120). On timeout the client receives
`504` with code `request_timeout`. The limit covers synchronous endpoints; for
streaming, only the time until the stream opens is bounded. A timed-out CPU
generation keeps running until the backend finishes the current token step, so
keep the limit above your expected generation time.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness and readiness, no token required |
| GET | `/api/v1/health` | Same payload under the versioned prefix |
| GET | `/api/v1/system/hardware` | Detected CPU, RAM, GPU and runtime capabilities |
| GET | `/api/v1/runtime/status` | Backend name and availability, loaded model, lifecycle state, inference readiness, device, GPU offload |
| GET | `/api/v1/models` | Installed and catalog models with lifecycle state |
| POST | `/api/v1/models/{model_id}/load` | Load an already-installed model |
| POST | `/api/v1/models/{model_id}/unload` | Release the loaded model |
| GET | `/api/v1/inference/status` | Read backend availability and loaded-model status |
| POST | `/api/v1/inference/complete` | Generate one response without streaming |
| POST | `/api/v1/inference/stream` | Stream generated text as server-sent events |
| DELETE | `/api/v1/inference/stream/{generation_id}` | Stop an active streamed generation |
| POST | `/api/v1/memory` | Store a memory for an owner |
| POST | `/api/v1/knowledge/query` | Retrieve passages and optionally answer from an owner's documents |
| POST | `/api/v1/tasks/plan` | Queue a goal for planning with the loaded model |
| GET | `/api/v1/tasks/{task_id}` | Read a task and its validated step plan |

All bodies are JSON. Unknown fields are rejected with `422`.

### Health and hardware

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/api/v1/system/hardware
```

### Models

`GET /api/v1/models` lists models and their lifecycle state
(`not_installed`, `downloading`, `installed`, `loading`, `ready`, `unloading`,
`error`). Loading uses a model that is already installed; it never downloads.

```bash
curl -s http://127.0.0.1:8000/api/v1/models
curl -s -X POST http://127.0.0.1:8000/api/v1/models/load \
  -H "Content-Type: application/json" \
  -d '{"model_id": "qwen2.5-1.5b-instruct-q4_k_m"}'
curl -s -X POST http://127.0.0.1:8000/api/v1/models/unload \
  -H "Content-Type: application/json" \
  -d '{"model_id": "qwen2.5-1.5b-instruct-q4_k_m"}'
```

### Generate

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/generate \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-1" \
  -d '{"prompt": "Explain artificial intelligence in two sentences.", "max_tokens": 120, "temperature": 0.7, "top_p": 0.9}'
```

Streaming returns `text/event-stream`; each token arrives as a `data:` line and
the stream ends with `data: [DONE]`. The response includes an `X-Generation-ID`
header. Send a `DELETE` request to `/api/v1/inference/stream/{generation_id}`
to stop a stream at the next token boundary. This is supported for both the
`/api/v1/inference/stream` route and the compatibility `/api/v1/generate/stream`
route.

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Count from one to five.", "max_tokens": 64}'
```

### Memory

Every memory call names its owner; another owner's memory id answers `404`.

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/memory \
  -H "Content-Type: application/json" \
  -d '{"owner_id": "alice", "content": "Prefers dark mode", "category": "preference"}'
```

The full memory surface (list, get, update, delete, settings, retrieval) is
available under `/api/v1/memory/*` and documented in `/docs`.

### Knowledge query

Documents are ingested first through the knowledge upload routes
(`/api/v1/knowledge/documents`). A query returns retrieved facts and citations
from the owner's documents only; model conclusions, when requested and a model
is loaded, are returned separately in `model_answer` and `model_generated`.

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/knowledge/query \
  -H "Content-Type: application/json" \
  -d '{"owner_id": "alice", "query": "What is our refund window?", "generate": false}'
```

### Task planning

`POST /api/v1/tasks/plan` persists a queued task and returns `202` with the task
record. A background worker asks the loaded model for a JSON step plan, parses
it, and stores validated steps. Poll `GET /api/v1/tasks/{task_id}?owner_id=...`
for the outcome.

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/tasks/plan \
  -H "Content-Type: application/json" \
  -d '{"owner_id": "alice", "goal": "Prepare a weekly project status report", "max_steps": 5}'

curl -s "http://127.0.0.1:8000/api/v1/tasks/task_0123456789abcdef?owner_id=alice"
```

Task states: `queued` -> `running` -> `succeeded` or `failed`. A succeeded task
has `plan` (steps numbered from 1, each with `title`, `detail`, optional `tool`).
A failed task has `error` with `code` and `message`; no plan is ever invented
when the model errors or returns unparseable output. Tasks interrupted by a
server restart are marked failed (`task_interrupted`). Tasks are stored in
`<data_dir>/tasks.db` (`MIE_TASKS_DB_PATH` overrides). `max_steps` is capped by
`MIE_TASKS_MAX_STEPS` (default 8); one worker runs at a time
(`MIE_TASKS_MAX_CONCURRENT`).

## Configuration reference

| Variable | Default | Meaning |
| --- | --- | --- |
| `MIE_HOST` | `127.0.0.1` | Bind address; keep on loopback |
| `MIE_PORT` | `8000` | Bind port |
| `MIE_ALLOWED_HOSTS` | loopback names | Accepted `Host` headers |
| `MIE_REQUIRE_TOKEN` | `false` | Require bearer token on `/api/*` |
| `MIE_TOKEN_FILENAME` | `secret.key` | Token file inside the data directory |
| `MIE_MAX_REQUEST_BYTES` | `1048576` | Largest accepted request body (1 MiB) |
| `MIE_CORS_ORIGINS` | `[]` | JSON list of allowed browser origins |
| `MIE_REQUEST_TIMEOUT_SECONDS` | `120` | Per-request time limit for `/api/*` |
| `MIE_TASKS_DB_PATH` | `<data_dir>/tasks.db` | Task planner SQLite file |
| `MIE_TASKS_MAX_STEPS` | `8` | Upper bound on planned steps |
| `MIE_TASKS_MAX_CONCURRENT` | `1` | Planning workers allowed at once |
