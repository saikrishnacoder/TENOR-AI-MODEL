# Vercel deployment

This configuration deploys the Django web/API layer from the repository root. It uses `requirements-vercel.txt`, which omits the local Transformers, PyTorch, Sentence Transformers, and fine-tuning packages. `.vercelignore` and the function's `excludeFiles` rule keep local environments, model weights, databases, datasets, and test files out of the function bundle.

Vercel's standard Python function limit is 500 MB. Large Functions can raise that to 5 GB on eligible projects, but this repository's reported 7.27 GB bundle is still too large for that option. The local model files and heavyweight ML packages need to stay outside the function.

## Required project settings

- Set the Vercel project Root Directory to the repository root containing `manage.py` and `vercel.json`.
- Use the install command from `vercel.json`: `python -m pip install -r requirements-vercel.txt`.
- Set `DJANGO_DEBUG=0`, a strong `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS` to the deployment hostname, and `CSRF_TRUSTED_ORIGINS` to the HTTPS origin.
- Configure `DATABASE_URL` with a managed PostgreSQL database. The repository's local SQLite file is excluded and Vercel's function filesystem is not persistent.
- For generation, configure an OpenAI-compatible inference service with `AI_DEFAULT_BACKEND=openai_compatible`, `AI_DEFAULT_MODEL`, `AI_OPENAI_COMPAT_URL`, and `AI_OPENAI_COMPAT_KEY`. Keep the model weights on that inference service, not in the Vercel function.
- Set `AI_EMBEDDING_BACKEND=hashing` unless a separate remote embedding backend is configured. The local Sentence Transformers package is intentionally omitted.

Local model execution and fine-tuning remain available through the full `requirements.txt` on the Mini host. The Vercel deployment is the web/API layer; training jobs and persistent file uploads need external workers and object storage before they can be used reliably in production.

After changing Vercel's Root Directory or Install Command in the dashboard, clear any old dashboard override so it does not continue installing `requirements.txt`.
