# TENOR AI system architecture

This page is the canonical description of how the two applications fit
together and where their data belongs. Django is the product control plane.
Mini is the model runtime. Mini Studio is a local operator tool, not a second
account dashboard.

## System diagram

```mermaid
flowchart LR
    person[Account holder] --> browser[Web browser]
    browser --> django[Django dashboard and REST API<br/>Vercel]
    django <--> pg[(PostgreSQL<br/>account and product data)]
    django -->|HTTPS, inference-only bearer key<br/>OpenAI-compatible /v1 API| mini[Mini inference service<br/>FastAPI + llama.cpp]
    mini --> weights[(Reviewed GGUF model files<br/>Mini model catalog)]

    operator[Trusted local operator] --> studio[Mini Studio<br/>local workbench]
    studio -->|management token| mini
    mini <--> local[(Mini SQLite stores<br/>local operator state)]
```

The public browser uses Django. Django checks the account, applies account
permissions, stores product records in PostgreSQL, and sends a model request
to Mini when inference is needed. The Django-to-Mini key grants inference
access; Mini's separate management token is kept with the Mini installation.

The diagram describes the intended hosted boundary. Local development can run
both apps on one computer. Mini Studio is available to the trusted operator
on that Mini host and is not part of the public account flow.

## Source of truth

| Data or capability | Authority | Notes |
|---|---|---|
| Accounts, email verification, passwords and staff roles | Django | Mini `owner_id` values are not Django accounts. |
| Account-facing chat, run history, steps, approvals and artifacts | Django | Direct chat keeps recent turns in the signed-in browser session. Agent runs and their records use the application database. |
| Account-facing memory and knowledge documents | Django | Stored and scoped through Django's account-aware APIs. |
| Account-facing datasets and training-job records | Django | Vercel can validate configurations; durable GPU training needs a worker outside Vercel. |
| Account-facing evaluation suites and results | Django | Staff-controlled in the current Django app. |
| Chat sessions created in Mini Studio | Mini local SQLite | Local operator experiments only; they do not appear in Django and are not synced. |
| Mini-local memory, knowledge, training and evaluation lab data | Mini local SQLite/files | Local operator experiments only; they do not replace Django's account records. |
| Model files, integrity digests and model download metadata | Mini bundled model catalog | `mini-ai-model/src/mie/resources/catalog/models.json` is authoritative for Mini's downloadable files. |
| Hosted model IDs allowed by Django | Django policy gate | A restrictive safety check, not a second model catalog. Keep accepted IDs aligned with Mini's reviewed IDs. |
| Loaded model and runtime health | Mini process | Django can request generation; it does not own Mini's loaded-model state. |

There is no automatic synchronization between the Django database and Mini's
SQLite stores. Do not upload one user's account data to Mini's shared local
stores and assume `owner_id` makes that data private to their Django account.
Direct chat sends recent turns from Django to Mini as inference input.
Mini Studio sessions remain local to the model host.

## Request flow

1. A person signs in to Django. Django owns the account and authorizes access
   to that person's product records.
2. The browser calls Django's `/api/` endpoints or uses the Django dashboard.
3. For an inference-backed action, Django calls Mini's OpenAI-compatible
   `/v1/chat/completions` endpoint with the inference-only key.
4. Mini validates the reviewed model ID and runs the loaded GGUF model through
   llama.cpp. It returns the generated response to Django.
5. Django stores its own run history and account data. Mini's stateless
   inference bridge does not create or synchronize Django conversation,
   memory, knowledge, training or evaluation records.

Mini Studio calls Mini's local management and feature APIs directly. That
workbench can save its own sessions and lab records, but these remain local to
the Mini data directory. The Studio management token must never be sent to
Django or placed in the browser-facing Vercel environment.

## Project boundaries

- Django is the only account and user-data boundary.
- Mini is inference infrastructure for the hosted product.
- Mini Studio is for trusted local model management and experiments.
- Do not describe Mini Studio memory, training or evaluations as account
  features unless an authenticated synchronization design is added.
- Keep model metadata in Mini's catalog and Django's allowlist as a narrow
  validation gate, not two editable sources of catalog truth.
- A configured inference URL and key do not prove that Mini or its model is
  currently available; check runtime health and send a real prompt separately.
