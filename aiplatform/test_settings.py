"""Settings used by the automated test suite.

Deterministic and fast: hashing embeddings, scripted model backend, eager Celery.
"""
from __future__ import annotations

import atexit
import os
import shutil
from pathlib import Path

from .settings import *  # noqa: F401,F403

DEBUG = False
ALLOWED_HOSTS = ["testserver", "localhost", "127.0.0.1"]
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]

AI_EMBEDDING_BACKEND = "hashing"
AI_ALLOW_SCRIPTED = True
AI_DEFAULT_BACKEND = "scripted"
AI_STEP_MAX_RETRIES = 2
AI_MAX_STEPS = 8
CELERY_TASK_ALWAYS_EAGER = True
CHANNEL_LAYERS = {"default": {"BACKEND": "channels.layers.InMemoryChannelLayer"}}
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
}

_TEST_ROOT = Path(__file__).resolve().parent.parent / "data" / "testtmp"
_TEST_ROOT.mkdir(parents=True, exist_ok=True)

# Test workspaces and media live under data/testtmp and are removed when the
# test process exits, so a run never reads files left behind by the previous one.
AI_WORKSPACE_ROOT = _TEST_ROOT / "workspaces"
MEDIA_ROOT = _TEST_ROOT / "media"
atexit.register(shutil.rmtree, AI_WORKSPACE_ROOT, True)
atexit.register(shutil.rmtree, MEDIA_ROOT, True)
if os.environ.get("DATABASE_URL"):
    # Same Postgres the app uses, on a throwaway test database.
    DATABASES = {
        alias: {**config, "TEST": {"NAME": os.environ.get("TEST_DB_NAME", "test_aiplatform")}}
        for alias, config in DATABASES.items()  # noqa: F405
    }
else:
    DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": _TEST_ROOT / "test.sqlite3"}}

LOGGING["root"]["level"] = "ERROR"  # noqa: F405
