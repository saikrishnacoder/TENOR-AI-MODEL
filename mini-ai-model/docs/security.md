# MIE security model

MIE is a **local, single-operator** engine. It is designed to bind loopback
only and to be run by one person on their own machine. This document is the
threat model, the controls that implement it, and the risks that remain.

## Assets

| Asset | Where it lives | Why it matters |
|---|---|---|
| Conversation and memory content | `<data dir>/{mie,memory,context}.db` | Private user text |
| Uploaded documents and chunks | `<data dir>/knowledge/` (SQLite + blob files) | Private documents; cross-owner leakage breaks isolation |
| Model weights and catalog | `<data dir>/models/` | Integrity of executed model files |
| API bearer token | `<data dir>/secret.key` | Grants full local API access when `require_token=true` |
| Tool permissions, approvals and audit log | `<data dir>/tools.db` | Gate file access and record actions |
| Training datasets, adapters, exports | `<data dir>/training/` | User data and costly compute |
| Host filesystem and hardware | Machine | Only explicitly approved directories may be read |

## Trust boundaries

1. **Browser / local caller → FastAPI (loopback HTTP).** All request input is
   untrusted: headers, JSON bodies, multipart uploads, path and query
   parameters.
2. **API → MIE managers/stores.** Callers pick an `owner_id`; every store
   query is scoped by it. `owner_id` is a tenancy partition key, **not** an
   authenticated identity (see remaining risks).
3. **MIE → local filesystem.** Paths from requests, catalogs and datasets are
   untrusted until resolved and checked against a root.
4. **MIE → parsers and model runtime.** PDF/DOCX/CSV/TXT bytes are untrusted;
   DOCX XML must never expand entities. GGUF weights are untrusted once on disk.
5. **MIE → outbound network (model download only).** Only operator-triggered
   catalog downloads; no tool performs network access.
6. **Model output / retrieved documents → tools.** Model output and document
   text are untrusted data; they cannot invoke shell or arbitrary code.

## STRIDE summary by entry point

| Entry point | Spoofing | Tampering | Repudiation | Information disclosure | Denial of service | Elevation of privilege |
|---|---|---|---|---|---|---|
| HTTP middleware | `Host` allowlist (DNS rebinding); `Origin` + `Sec-Fetch-Site` checks stop cross-site browser calls; bearer token is forced in production | Bounded `Content-Length` (1 MiB default); `X-Request-ID` validated against a regex; chat rate limiting | Request ID + structured error shape | Generic error bodies; no-store on API; CSP/nosniff/frame-ancestors | Body limit, execution timeouts, host-wide inference request budget | Non-loopback bind refused unless `allow_non_local_bind` **and** `require_token` |
| Knowledge upload/ingest | Owner-scoped storage names (random IDs) | Size cap checked while reading; extension allowlist; magic/format checks | Audit via server logs (IDs only) | Owner-scoped queries; path joins under data dir | Size cap, DOCX expanded-size cap, XML length cap | Client filenames are sanitised to a base name; parsers never open a client path |
| Document parsing | — | Corrupt input raises typed errors; DTD/ENTITY rejected before XML parse | — | Parser exceptions are wrapped, not echoed | Page/row/byte caps | No `eval`, no macros, no external entities |
| Tool execution | Policy is per `owner_id` | Pydantic input/output validation; approvals bound to argument digest | SQLite audit log, redacted previews, truncated output | Audit previews redact content/data/secret-like keys | Per-tool timeout; output size cap | AST-only calculator; no shell/network tools; files restricted to approved roots |
| Memory / sessions | Owner-scoped queries | Parameterised SQL | — | Another owner/session ID is treated as missing | Context window and pagination limits | Isolation tests per store |
| Model downloads | Catalog-defined source | SHA-256 verified when provided; atomic `.part` rename | Download events | Only `http(s)` URLs accepted (no `file:`, `data:`, `ftp:`) | Resumable transfer, cancellation | No arbitrary scheme fetch |
| Configuration / secrets | Loopback default bind; host allowlist | CORS origins validated (no `*`/`null`, http(s) only) | Config source descriptions exclude values | Token file created `0600` atomically; `.env` git-ignored; nothing logs secret values | — | `allow_non_local_bind` requires token |

## Controls by review area

### 1. API security
- Host allowlist (`settings.allowed_hosts`; wildcards rejected) with `421 invalid_host`.
- Body size cap (`max_request_bytes`, default 1 MiB) enforced before parsing.
- Request ID regex validation; errors use a fixed `{"error": {code, message, details, request_id}}` shape that never echoes tracebacks.
- Security headers on every response (`src/mie/api/security.py`): `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy` (camera/mic/geo off), `Cross-Origin-Resource-Policy: same-origin`, `Cache-Control: no-store` on `/api/` and the studio page, and path-specific CSP (`default-src 'none'` for API; self-only for Studio; CDN allowance only for `/docs` and `/redoc`).
- Bearer token (`require_token`): constant-time compare; token file read failure fails closed. Production mode forces it on.
- OpenAI-compatible `/v1/` requests require the separate inference key. All
  authenticated chat requests share `MIE_INFERENCE_REQUESTS_PER_MINUTE` (default
  60) across workers using the same local data directory. SQLite enforces the
  rolling budget. Forwarded IP headers do not select or change this budget.
  The authenticated model readiness check uses no inference slot.

### 2. Localhost exposure
- Default `host=127.0.0.1`. `Settings` rejects any non-loopback `host` unless `allow_non_local_bind=true`, and that flag itself requires `require_token=true` (`src/mie/config/settings.py`).
- `mie serve --host <addr>` re-checks the effective host and exits with status 2 before starting Uvicorn (`src/mie/cli.py`).
- Host allowlist default is `127.0.0.1`, `localhost`, `::1`.

### 3. CORS
- `cors_origins` is empty by default. Validator rejects `*`, `null`, non-http(s) schemes, credentials, paths, queries and fragments; entries are normalised; `allow_credentials=False`.
- Independent of CORS, `local_access_guard` rejects any request whose `Origin` is neither same-origin nor an explicitly configured CORS origin (403 `invalid_origin`). Non-GET/HEAD/OPTIONS requests with `Sec-Fetch-Site: cross-site` and no `Origin` are also rejected. This closes the drive-by form/fetch path that CORS alone does not block.

### 4. File upload validation
- `UploadFile` is read with a hard byte cap (`MAX_UPLOAD_BYTES + 1`) before parsing.
- Format is determined from the extension allowlist (`.pdf`, `.txt`, `.md`, `.markdown`, `.docx`, `.csv`); unsupported, empty, oversized and corrupt files raise typed errors.
- Filenames are reduced to a safe base name (no separators, control characters, length cap); stored files use random document IDs, never the client filename.

### 5. Path traversal
- `resolve_relative_path` / `safe_join` resolve symlinks and `..` and verify containment under the allowed root.
- Tool file access requires an approved directory (`tools/policy.py`); the filesystem root is rejected as an approved directory; NUL bytes are rejected.
- Training export download validates the filename pattern, run ownership, and resolved parent equality with the exports directory.

### 6. Document parsing
- PDF/TXT/MD/DOCX/CSV extraction works on bytes only and never opens a client path.
- DOCX archive expansion is capped; `word/document.xml` length is capped; **DTD and ENTITY declarations are rejected before `ElementTree` parsing**, preventing entity-expansion ("billion laughs") payloads.
- Parser exceptions are converted to `DocumentCorruptedError` / typed errors without leaking internals.

### 7. Tool execution
- Tools are fixed built-ins behind Pydantic schemas (`extra="forbid"`): calculator (AST allowlist, no `eval`), date/time, file metadata, safe document reader, JSON processor, knowledge search.
- No tool provides shell, subprocess or network access. The only subprocess in MIE is the fixed `nvidia-smi` hardware probe (`hardware/runner.py`).
- Per-tool timeout and output size limits; sensitive actions require recorded approval bound to an argument digest; approval cannot be reused for different arguments.
- Audit previews redact free-form/sensitive argument values (`content`, `data`, `text`, `payload`, `body`, `document`, `passage`, `password`, `secret`, `token`, `api_key`, `authorization`, `credentials`, `private_key`) and truncate to 200 characters; output previews are truncated.

### 8. Memory isolation
- Every memory row carries `owner_id`; all reads, searches, updates, deletes and settings queries filter on it. Another owner's memory ID behaves as missing.
- Relevance retrieval is owner-filtered before scoring; expiration and summarisation operate only on the owner's rows.

### 9. Session isolation
- Sessions store `owner_id`; session fetch, rename, delete, message history, context building and chat require matching `(owner_id, session_id)`.
- Memory entries linked to a session also carry both keys.

### 10. Configuration and secrets
- `.env` is git-ignored; only `.env.example` (names/comments, no values) is committed.
- `Settings` validates log level, hosts, CORS origins, chunk limits and bind address at load time.
- API token file is created with `os.open(..., O_CREAT|O_EXCL, 0o600)` (no world-readable window; concurrent creation is handled) and re-chmodded `0600` on POSIX.
- Studio HTML escapes the injected token for attribute context and is served `no-store`.
- Config-source introspection (`describe_sources`) reports where values came from, never their values.

### 11. Logs and sensitive information
- API request logs contain method, path, status, duration and request ID — not bodies, tokens or query strings' content.
- RAG and retrieval logs contain owner ID, trace ID, counts and timings — not prompts or document text.
- Tool audit stores tool name, argument digest, redacted preview and truncated output; exception text is sanitised.
- Error responses are generic; stack traces stay server-side.

### 12. Dependency vulnerabilities
- Installed dependencies were checked on 2026-12-21 against the PyPI advisory JSON API (`/pypi/<name>/<version>/json`, `vulnerabilities` field): 42 packages checked, 0 advisories, 0 lookup errors.
- `pip-audit`, `semgrep`, `gitleaks` and `trivy` binaries are not installed in this environment; coverage was provided by the PyPI advisory lookup, Ruff's Bandit-equivalent rules (`ruff check --select S`), and a regex secret scan over the repository. Re-run `pip-audit` / `trivy fs .` in CI where those tools are available.

## Security tests

Run the security regression suites:

```bash
pytest -q tests/test_security.py tests/test_tools_security.py tests/test_knowledge_extractors.py
pytest -q   # full suite, includes isolation and permission tests
ruff check --select S src
```

`tests/test_security.py` covers: Host allowlist, body limit, bearer-token
fail-closed behaviour, cross-origin/null-origin/different-port rejection,
same-origin and configured-CORS allowance, `Sec-Fetch-Site` rejection,
security headers, non-loopback bind refusal (settings and CLI), CORS wildcard
rejection, token file permissions (POSIX), audit preview redaction, and
downloader scheme rejection. DOCX DTD rejection is covered in
`tests/test_knowledge_extractors.py`.

## Remaining risks

| # | Risk | Severity | Why it remains | Mitigation |
|---|---|---|---|---|
| 1 | `owner_id` is a caller-supplied partition key, not authentication | Medium | Any local caller can pass any owner string and read/write that owner's data | Run on a single-user machine; enable `require_token=true` on shared hosts; do not expose beyond loopback |
| 2 | Default `require_token=false` | Medium | Loopback convenience; the Studio UI calls the API without a token out of the box | Set `require_token=true` whenever other local users or untrusted local software share the machine |
| 3 | Studio page embeds the bearer token when `require_token=true` | Low | A browser UI on loopback needs the token without a login flow; any process running as the same OS user can read `secret.key` anyway | Frame-ancestor/CSP/no-store headers applied; Host/Origin checks block remote pages from reading it |
| 4 | No rate limiting on expensive endpoints (generation, evaluation, training) | Low | Single-operator assumption; a stuck local client can consume GPU/CPU | Execution timeouts and explicit operator start for training; add a local reverse proxy or auth if multi-user |
| 5 | `/docs` and `/redoc` are reachable without a token | Low | They expose the OpenAPI schema only, not data | Keep `require_token=true`; disable docs at the ASGI app if the schema itself is sensitive |
| 6 | Data at rest is unencrypted (SQLite, uploads, exports) | Medium | Protects against API-level leakage, not someone with OS-level file access | Rely on OS account permissions/disk encryption; protect the data directory |
| 7 | Model download host is not domain-allowlisted | Low | Catalog URLs are operator-controlled; only `http(s)` is enforced | Keep the catalog trusted; supply `expected_sha256` (verified on completion) for every catalog entry |
| 8 | XML parsing still uses stdlib `ElementTree` (flagged by Ruff S314) | Low | DTD/ENTITY are rejected before parsing, which removes entity-expansion risk; stdlib does not load external entities | Optionally add `defusedxml` when a new dependency is acceptable |
| 9 | PDF/CSV parsing CPU cost within the upload cap | Low | Large but allowed files can be slow to parse | Lower `MIE_KNOWLEDGE_MAX_UPLOAD_BYTES` if untrusted large uploads are a concern |
| 10 | Tool approval policy is per `owner_id`; an attacker who controls the owner string inherits its approved directories | Medium | Consequence of risk #1 | Token requirement plus single-user deployment; review approved directories periodically in the Tools panel |

No public deployment, port forwarding, tunnelling or reverse proxy exposure was
performed or is recommended for MIE.
