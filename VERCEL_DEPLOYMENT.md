# Vercel deployment

This configuration deploys the Django web/API layer from the repository root. It uses `requirements-vercel.txt`, which omits the local Transformers, PyTorch, Sentence Transformers, and fine-tuning packages. `.vercelignore` and the function's `excludeFiles` rule keep local environments, model weights, databases, datasets, and test files out of the function bundle.

Vercel's standard Python function limit is 500 MB. Large Functions can raise that to 5 GB on eligible projects, but this repository's reported 7.27 GB bundle is still too large for that option. The local model files and heavyweight ML packages need to stay outside the function.

## Required project settings

- Set the Vercel project Root Directory to the repository root containing `manage.py` and `vercel.json`.
- Use the install command from `vercel.json`: `python -m pip install -r requirements-vercel.txt`.
- Set a persistent, random `DJANGO_SECRET_KEY` separately for each deployed environment. Vercel deployments disable debug pages and use secure cookies. Keep Vercel system environment variables enabled so Django can identify deployment, branch and project URLs.
- Add any other exact domains to `DJANGO_ALLOWED_HOSTS` as comma-separated hostnames. Set `DJANGO_CSRF_TRUSTED_ORIGINS` only for additional trusted origins that need to submit forms.
- Configure `DATABASE_URL` with a persistent PostgreSQL database. From a trusted environment pointed at that database, run `python manage.py migrate` and `python manage.py createsuperuser`. The hosted dashboard disables sign-in when no database is configured.
- For generation, configure an OpenAI-compatible inference service with `AI_DEFAULT_BACKEND=openai_compatible`, `AI_DEFAULT_MODEL`, `AI_OPENAI_COMPAT_URL`, and `AI_OPENAI_COMPAT_KEY`. Keep the model weights on that inference service, not in the Vercel function.
- Set `AI_EMBEDDING_BACKEND=hashing` unless a separate remote embedding backend is configured. The local Sentence Transformers package is intentionally omitted.

Local model execution and fine-tuning remain available through the full `requirements.txt` on the Mini host. The Vercel deployment is the web/API layer; training jobs and persistent file uploads need external workers and object storage before they can be used reliably in production.

After changing Vercel's Root Directory or Install Command in the dashboard, clear any old dashboard override so it does not continue installing `requirements.txt`.

Redeploy after changing environment variables. Check that `/` opens the sign-in page,
that `/api/health/` reports a working database, and that a test account can sign in.
The health endpoint checks database connectivity only. Verify model responses separately.
