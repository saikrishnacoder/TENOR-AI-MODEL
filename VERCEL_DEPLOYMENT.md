# Vercel deployment

This configuration deploys the Django web/API layer from the repository root. It uses `requirements-vercel.txt`, which omits the local Transformers, PyTorch, Sentence Transformers, and fine-tuning packages. `.vercelignore` and the function's `excludeFiles` rule keep local environments, model weights, databases, datasets, and test files out of the function bundle.

Vercel's standard Python function limit is 500 MB. Large Functions can raise that to 5 GB on eligible projects, but this repository's reported 7.27 GB bundle is still too large for that option. The local model files and heavyweight ML packages need to stay outside the function.

## Required project settings

- Set the Vercel project Root Directory to the repository root containing `manage.py` and `vercel.json`.
- Use the install command from `vercel.json`: `python -m pip install -r requirements-vercel.txt`.
- Set a persistent, random `DJANGO_SECRET_KEY` separately for each deployed environment. Vercel deployments disable debug pages and use secure cookies. Keep Vercel system environment variables enabled so Django can identify deployment, branch and project URLs.
- Add any other exact domains to `DJANGO_ALLOWED_HOSTS` as comma-separated hostnames. Set `DJANGO_CSRF_TRUSTED_ORIGINS` only for additional trusted origins that need to submit forms.
- Set `DATABASE_URL` to a persistent PostgreSQL runtime login using TLS. The hosted dashboard disables sign-in without a database. Keep production credentials out of previews.
- Keep the production deployment public in Vercel's Deployment Protection settings. Django still protects the dashboard, API and admin with account authentication.
- Dynamic dashboard and API responses are private and use `no-store`. Run timelines poll the account-scoped REST API. The hosted agent tools do not include outbound HTTP fetch.
- Public registration starts at `/accounts/create/` with a username and email address. The inbox owner chooses the password using a signed, 24-hour verification link. Email addresses are unique regardless of case or outer spaces. `/accounts/verify/` sends a replacement link with a generic response. Password recovery only sends reset links to verified addresses. Existing accounts can verify through the resend page before recovery.
- Regular accounts see their own runs, knowledge, memory, and training data. Model catalogs are shared. Model management and evaluations are staff-only.
- Direct chat allows six inference requests per account in a rolling 60-second window across browsers and workers. The application returns HTTP 429 with a retry time when the window is full. Mini also enforces its own service-wide capacity limit.
- Password recovery and email verification use Gmail SMTP. Production uses `EMAIL_HOST=smtp.gmail.com`, port `465` and `EMAIL_USE_SSL=true`. Use the full Gmail address in `EMAIL_HOST_USER` and set `EMAIL_HOST_PASSWORD` as a Vercel Production secret. Generate the App Password in the same Google Account as the sender. For STARTTLS on port `587`, set `EMAIL_USE_TLS=true` and leave `EMAIL_USE_SSL=false`. Reset links expire after one hour and verification links expire after 24 hours. Both routes are rate-limited. [Google App Passwords](https://support.google.com/accounts/answer/185833)
- SMTP `535` means Google rejected the sign-in. Confirm `EMAIL_HOST_USER` matches the account that issued the App Password and `DEFAULT_FROM_EMAIL` uses the same address. If the credential has been revoked, replace `EMAIL_HOST_PASSWORD` and redeploy. With the mail settings loaded in a secure maintenance shell, run `python manage.py check_account_email` for an authentication-only check. Use a real inbox to verify signup and recovery delivery separately. [Gmail SMTP error codes](https://support.google.com/mail/answer/3726730)
- Set `AI_LOCAL_ONLY=1` when Mini is on the operator's computer. Leave `AI_OPENAI_COMPAT_URL` and `AI_OPENAI_COMPAT_KEY` unset. The dashboard reports inference as unavailable and blocks run creation until it can reach Mini. The dashboard links to Studio at `http://127.0.0.1:8000/#/playground`. Open it on the computer running Mini. The browser's loopback address always refers to the computer running that browser.
- Set `AI_EMBEDDING_BACKEND=hashing` unless a separate remote embedding backend is configured. The local Sentence Transformers package is intentionally omitted.

In local-only mode the dashboard supports sign-in, knowledge, memory, dataset review and configuration validation. It blocks agent execution, approval resumes, evaluations and real training before queuing work. Studio has its own local storage. No chats or datasets sync between the two applications.

## Isolated PostgreSQL setup

For an existing database, dedicate a private schema and separate roles to this app. For example, set `DATABASE_SCHEMA=tenor_ai` and give both roles a search path containing only `tenor_ai`. Django checks the effective schema and search path when it connects. Keep this schema out of public data APIs and revoke access for unrelated roles.

1. From a trusted maintenance environment, run `python manage.py migrate --noinput` with a migration role that owns only this application's objects. Public accounts are created at `/accounts/create/`; reserve staff and superuser flags for trusted maintenance operators.
   The account email index requires any pre-existing case-insensitive duplicates to be resolved before migration. Review those accounts with their owners before changing their addresses.
2. Grant the runtime login schema usage, application data access, sequence usage and session access. For the existing `tenor_ai` schema, apply [the public signup grants](scripts/postgres_public_signup.sql) in one transaction as the PostgreSQL project administrator. The script uses the existing table owner's role for the table changes, then restores the role membership. The runtime can create inactive standard accounts. Staff provisioning uses a separate role.
3. With the runtime login and production settings, run `python manage.py check_launch`. This checks migrations, an active account, the model policy and the selected service mode. Run it again after maintenance.

## Always-on RunPod inference

For hosted inference that remains available while the operator's computer is
off, deploy Mini with the persistent GPU Pod configuration in
[RUNPOD_DEPLOYMENT.md](RUNPOD_DEPLOYMENT.md). Keep the Vercel dashboard and
PostgreSQL configuration here; set its remote inference environment only after
the RunPod HTTPS proxy is healthy and the reviewed model is loaded. Use
`AI_LOCAL_ONLY=0`, `AI_DEFAULT_BACKEND=openai_compatible`,
`AI_DEFAULT_MODEL=qwen2.5-1.5b-instruct-q4_k_m`, the exact `/v1` proxy URL in
`AI_OPENAI_COMPAT_URL`, and the same inference-only key in
`AI_OPENAI_COMPAT_KEY`. Run `python manage.py check_launch --probe-inference`
to send a short test prompt. Never expose Studio or its management token to
Vercel or the public internet. Real hosted training needs an external worker
and persistent storage.

After changing Vercel's Root Directory or Install Command in the dashboard, clear any old dashboard override so it does not continue installing `requirements.txt`.

Redeploy after changing environment variables. Check that `/` opens the sign-in page,
that `/api/health/` reports a working database, and that a test account can sign in.
For hosted inference, health authenticates to `/v1/models` and checks that the
configured model is ready. A missing model or unreachable Mini produces HTTP
503. The check sends no prompt. Use **Chat** for a direct reply and **Runs**
for agent work. In local-only mode, chat runs in
[Mini Studio](mini-ai-model/README.md#using-studio).
