# Autonomous Intelligence Platform

A self-hosted platform for running autonomous AI agents on open-weight language
models. Django is the control plane; model inference, planning, tool execution and memory run in
plain Python packages that do not import Django, so the same engine runs in a worker, in a test, or
on a GPU box.

Everything works without a paid API: the default backend runs a local Hugging Face checkpoint
(Qwen 2.5 0.5B Instruct by default) on CPU or GPU. Ollama and OpenAI-compatible servers are
optional backends.

```
User ──► Django + DRF ──► RunEngine ──► Planner ──► Agents ──► Tools (sandboxed)
              │                 │                         │
              │                 ├── Memory (short/long/knowledge)
              │                 └── Approvals (human-in-the-loop)
              └── Channels / REST / dashboard
```

## What it actually does

- **Plans** an objective into ordered steps with a local LLM, and falls back to a deterministic
  planner when the model output is not valid JSON.
- **Executes** each step with sandboxed tools: file read/write inside the run workspace, a
  subprocess Python/shell tool with timeout and output caps, SQL against an allow-listed
  connection, HTTP fetch, knowledge search, memory recall and a `finish` tool.
- **Gates risky actions**: every tool has a policy (`auto`, `ask`, `deny`). `ask` persists the exact
  `ToolCall` as an `Approval`; the run pauses and resumes from that step in another process once a
  human approves.
- **Self-corrects**: a failed step is critiqued, retried (bounded), and the failure is written to
  the run timeline.
- **Remembers**: conversation/task state, long-term memory items with recency and importance, and
  a document knowledge base with hybrid (vector + keyword) retrieval.
- **Evaluates**: eval suites with cases, pass/fail results, latency and human feedback, plus token
  accounting per run.
- **Trains**: dataset ingestion and cleaning, tokenisation statistics, from-scratch tiny-LM
  training and LoRA/QLoRA fine-tuning scripts with checkpointing and metrics.

## Quick start (laptop, CPU, SQLite)

```bash
python -m venv .venv && .venv/Scripts/activate     # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python manage.py migrate
python manage.py seed_platform                     # models, 8 agents, eval cases, demo dataset
python manage.py createsuperuser
python manage.py runserver                         # http://127.0.0.1:8000/
```

The server loads `data/models/qwen2.5-0.5b-instruct` when present, otherwise downloads the
checkpoint on first use. Dashboard: `/`. API: `/api/`.

The sign-in page links to `/accounts/create/` for public account creation. Signup sends
a 24-hour email verification link; `/accounts/verify/` can resend it. Password recovery
is available only after the address has been verified. Accounts require a unique username,
email address, and password. Each account sees its own runs,
documents, memories, and training data; model catalogs are shared. Model management and
evaluations are reserved for staff.
Configure SMTP with `EMAIL_HOST`, `EMAIL_PORT`, `EMAIL_HOST_USER`, `EMAIL_HOST_PASSWORD`,
`EMAIL_USE_SSL` or `EMAIL_USE_TLS`, and `DEFAULT_FROM_EMAIL` to enable password recovery.

With PostgreSQL instead of SQLite:

```bash
export DATABASE_URL=postgresql://aiplatform:aiplatform@127.0.0.1:5432/aiplatform
python manage.py migrate && python manage.py seed_platform
```

## Vercel dashboard

The root Vercel project serves the Django dashboard and REST API. The separate
[Mini Studio](mini-ai-model/README.md) runs on the machine that hosts the model.
The Vercel function excludes local model weights and training dependencies.

Follow the [Vercel setup guide](VERCEL_DEPLOYMENT.md) to configure a signing key,
PostgreSQL and a reachable inference service. Until a database is connected,
the dashboard disables sign-in and `/api/health/` reports degraded service.
Students who need a $0 cloud bill can run Mini on an existing computer and
connect it through a named tunnel; see [FREE_STUDENT_DEPLOYMENT.md](FREE_STUDENT_DEPLOYMENT.md).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | unset (SQLite at `data/db.sqlite3`) | PostgreSQL connection string |
| `REDIS_URL` | unset (in-memory channel layer) | Redis for Channels and Celery |
| `AI_DEFAULT_BACKEND` | `transformers` | `transformers`, `ollama`, `openai_compatible`, `fake`, `scripted` |
| `AI_DEFAULT_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | HF repo or local path |
| `AI_MODEL_DIR` | `data/models` | where local checkpoints live |
| `AI_EMBEDDING_BACKEND` | `auto` | `auto`, `sentence-transformers` or `hashing` |
| `AI_MAX_TOKENS` | `1024` | decode budget per model call |
| `AI_ALLOW_SCRIPTED` | `false` | allow the deterministic test backend (never in production) |
| `AI_WORKSPACE_ROOT` | `data/workspaces` | sandbox root for run file tools |
| `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS` | dev defaults | Django settings |

## API sketch

```bash
curl -H "Authorization: Token $TOKEN" -H "Content-Type: application/json" \
  -d '{"objective":"Write fib.py that prints the first 10 Fibonacci numbers and run it",
       "backend":"transformers"}' http://127.0.0.1:8000/api/runs/

# a step needs a human decision:
curl -H "Authorization: Token $TOKEN" http://127.0.0.1:8000/api/approvals/?run=1
curl -X POST -H "Authorization: Token $TOKEN" -H "Content-Type: application/json" \
  -d '{"approve": true, "note": "reviewed the exact tool call"}' \
  http://127.0.0.1:8000/api/approvals/1/decide/
```

Full endpoint list: [docs/API.md](docs/API.md).

## Tests

```bash
python manage.py test apps.agents.tests apps.api apps.knowledge apps.memory \
  apps.training apps.evaluation apps.dashboard --settings=aiplatform.test_settings
```

The suite uses deterministic embeddings, a scripted model backend and eager Celery. Add
`DATABASE_URL` to run the same suite against PostgreSQL.

## Training

```bash
# from-scratch tiny LM on a seeded dataset (CPU, minutes)
python scripts/train_tiny_lm.py --dataset data/datasets/dataset-1/train.jsonl --steps 200

# LoRA / QLoRA fine-tuning of an open-weight checkpoint (needs PEFT + GPU for realistic runs)
python scripts/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset data/datasets/dataset-1/train.jsonl --dry-run
```

The [model registry](apps/registry/catalogue.py) links to publisher terms. The
`requires_license_review` field flags conditional or unknown terms. Check the
licence for the exact checkpoint, including any requirements for hosted use.

## Licensing and release

The [Mini engine and Studio](mini-ai-model/README.md#licence) declare Apache 2.0.
The root Django project has no separate repository-wide licence grant. Confirm
ownership and obtain permission before distributing that code to others.
See [browser asset notices](static/notices/third-party.txt) and the
[release checklist](RELEASE_RIGHTS.md) for the scope of the review.

## Container deployment

```bash
cp .env.example .env        # set DJANGO_SECRET_KEY and POSTGRES_PASSWORD
docker compose up --build   # db + redis + web (daphne) + celery worker + nginx
```

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
