"""Django settings for the autonomous intelligence platform.

Everything that differs between a laptop and a GPU server is read from the
environment, so the same code runs in development, docker-compose and CI.
"""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured

BASE_DIR = Path(__file__).resolve().parent.parent


def env_bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def env_list(name: str, default: str = "") -> list[str]:
    return [part.strip() for part in os.environ.get(name, default).split(",") if part.strip()]


ON_VERCEL = env_bool("VERCEL") or os.environ.get("VERCEL_ENV") in {"preview", "production"}
DEBUG = not ON_VERCEL and env_bool("DJANGO_DEBUG", True)
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "")
ALLOWED_HOSTS = env_list("DJANGO_ALLOWED_HOSTS", "" if ON_VERCEL else "localhost,127.0.0.1,testserver")
if ON_VERCEL:
    if not SECRET_KEY:
        # Vercel probes manage.py without a command before it runs collectstatic.
        # Neither build step signs sessions. Runtime instances must share a key.
        if not (sys.argv and Path(sys.argv[0]).name == "manage.py" and sys.argv[1:2] in ([], ["collectstatic"])):
            raise ImproperlyConfigured("Set DJANGO_SECRET_KEY for this Vercel environment.")
        SECRET_KEY = secrets.token_urlsafe(64)
    for variable in ("VERCEL_PROJECT_PRODUCTION_URL", "VERCEL_BRANCH_URL", "VERCEL_URL"):
        host = os.environ.get(variable, "").strip().lower()
        if host and host not in ALLOWED_HOSTS:
            ALLOWED_HOSTS.append(host)
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SESSION_COOKIE_SECURE = CSRF_COOKIE_SECURE = True
elif not SECRET_KEY:
    SECRET_KEY = "dev-only-insecure-key-change-me"

CSRF_TRUSTED_ORIGINS = env_list("DJANGO_CSRF_TRUSTED_ORIGINS")

INSTALLED_APPS = [
    "daphne",
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "rest_framework.authtoken",
    "channels",
    "apps.core",
    "apps.registry",
    "apps.training",
    "apps.knowledge",
    "apps.memory",
    "apps.agents",
    "apps.evaluation",
    "apps.api",
    "apps.dashboard",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "apps.core.login_limits.LoginLimitMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "aiplatform.urls"
WSGI_APPLICATION = "aiplatform.wsgi.application"
ASGI_APPLICATION = "aiplatform.asgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

# PostgreSQL is the production database. Without DATABASE_URL the project falls
# back to SQLite so a laptop can run the whole platform without a server.
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
DATABASE_SCHEMA = os.environ.get("DATABASE_SCHEMA", "").strip()
if DATABASE_URL:
    import urllib.parse as _urlparse

    parsed = _urlparse.urlparse(DATABASE_URL)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise ImproperlyConfigured("DATABASE_URL must identify a PostgreSQL server.")
    sslmode = _urlparse.parse_qs(parsed.query).get("sslmode", ["require" if ON_VERCEL else "prefer"])[0]
    if ON_VERCEL and sslmode not in {"require", "verify-ca", "verify-full"}:
        raise ImproperlyConfigured("The hosted database requires TLS.")
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": _urlparse.unquote(parsed.path.lstrip("/")) or "aiplatform",
            "USER": _urlparse.unquote(parsed.username or ""),
            "PASSWORD": _urlparse.unquote(parsed.password or ""),
            "HOST": parsed.hostname or "localhost",
            "PORT": str(parsed.port or 5432),
            "CONN_MAX_AGE": 0 if ON_VERCEL else 60,
            "OPTIONS": {"sslmode": sslmode, "connect_timeout": 10},
        }
    }
elif ON_VERCEL:
    # A function's local filesystem cannot store persistent accounts or sessions.
    DATABASES = {"default": {"ENGINE": "django.db.backends.dummy"}}
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "data" / "db.sqlite3",
        }
    }

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
]

# Share password submission limits across every web worker and login form.
LOGIN_WINDOW_SECONDS = 300
LOGIN_ACCOUNT_LIMIT = 10
LOGIN_CLIENT_LIMIT = 50
SIGNUP_ACCOUNT_LIMIT = 5
SIGNUP_CLIENT_LIMIT = 12
PASSWORD_RESET_ACCOUNT_LIMIT = 3
PASSWORD_RESET_CLIENT_LIMIT = 8

EMAIL_BACKEND = os.environ.get(
    "EMAIL_BACKEND",
    "django.core.mail.backends.smtp.EmailBackend" if ON_VERCEL else "django.core.mail.backends.console.EmailBackend",
)
EMAIL_HOST = os.environ.get("EMAIL_HOST", "").strip()
EMAIL_PORT = int(os.environ.get("EMAIL_PORT", "465" if env_bool("EMAIL_USE_SSL", False) else "587"))
EMAIL_HOST_USER = os.environ.get("EMAIL_HOST_USER", "").strip()
EMAIL_HOST_PASSWORD = os.environ.get("EMAIL_HOST_PASSWORD", "")
if EMAIL_HOST.lower() == "smtp.gmail.com":
    EMAIL_HOST_PASSWORD = EMAIL_HOST_PASSWORD.replace(" ", "")
EMAIL_USE_TLS = env_bool("EMAIL_USE_TLS", False)
EMAIL_USE_SSL = env_bool("EMAIL_USE_SSL", False)
EMAIL_TIMEOUT = int(os.environ.get("EMAIL_TIMEOUT", "15"))
DEFAULT_FROM_EMAIL = os.environ.get("DEFAULT_FROM_EMAIL", "TENOR AI <noreply@localhost>").strip()
EMAIL_RECOVERY_ENABLED = bool(
    EMAIL_BACKEND.endswith("smtp.EmailBackend")
    and EMAIL_HOST
    and EMAIL_HOST_USER
    and EMAIL_HOST_PASSWORD
    and DEFAULT_FROM_EMAIL
)
PASSWORD_RESET_TIMEOUT = 60 * 60

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [BASE_DIR / "static"]
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage"},
}
MEDIA_URL = "media/"
MEDIA_ROOT = Path(os.environ.get("AI_MEDIA_ROOT", BASE_DIR / "data" / "media"))
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [
        "rest_framework.authentication.TokenAuthentication",
        "rest_framework.authentication.SessionAuthentication",
    ],
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
    "DEFAULT_PAGINATION_CLASS": "rest_framework.pagination.PageNumberPagination",
    "PAGE_SIZE": 25,
}

REDIS_URL = os.environ.get("REDIS_URL", "")
if REDIS_URL:
    CHANNEL_LAYERS = {
        "default": {
            "BACKEND": "channels_redis.core.RedisChannelLayer",
            "CONFIG": {"hosts": [REDIS_URL]},
        }
    }
else:
    CHANNEL_LAYERS = {"default": {"BACKEND": "channels.layers.InMemoryChannelLayer"}}

CELERY_BROKER_URL = REDIS_URL or "memory://"
CELERY_RESULT_BACKEND = REDIS_URL or "cache+memory://"
CELERY_TASK_ALWAYS_EAGER = env_bool("CELERY_TASK_ALWAYS_EAGER", not bool(REDIS_URL))
CELERY_TASK_EAGER_PROPAGATES = True
CELERY_TASK_SERIALIZER = "json"

# --- Platform settings -------------------------------------------------------
AI_WORKSPACE_ROOT = Path(os.environ.get("AI_WORKSPACE_ROOT", BASE_DIR / "data" / "workspaces"))
AI_HF_CACHE = Path(os.environ.get("AI_HF_CACHE", BASE_DIR / "data" / "hf"))
AI_MODEL_DIR = Path(os.environ.get("AI_MODEL_DIR", BASE_DIR / "data" / "models"))
AI_DEFAULT_BACKEND = os.environ.get("AI_DEFAULT_BACKEND", "openai_compatible" if ON_VERCEL else "transformers")
AI_ENFORCE_MODEL_POLICY = ON_VERCEL or env_bool("AI_ENFORCE_MODEL_POLICY", not DEBUG)
AI_LOCAL_ONLY = env_bool("AI_LOCAL_ONLY")
AI_DEFAULT_MODEL = os.environ.get(
    "AI_DEFAULT_MODEL", "qwen2.5-1.5b-instruct-q4_k_m" if ON_VERCEL else "Qwen/Qwen2.5-0.5B-Instruct"
)
AI_MODEL_REVISION = os.environ.get("AI_MODEL_REVISION", "main")
AI_EMBEDDING_MODEL = os.environ.get("AI_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
AI_OLLAMA_URL = os.environ.get("AI_OLLAMA_URL", "http://127.0.0.1:11434")
AI_OPENAI_COMPAT_URL = os.environ.get("AI_OPENAI_COMPAT_URL", "")  # llama.cpp / vLLM / any OpenAI server
AI_OPENAI_COMPAT_KEY = os.environ.get("AI_OPENAI_COMPAT_KEY", "")
AI_MAX_TOKENS = int(os.environ.get("AI_MAX_TOKENS", "1024"))
AI_HTTP_ALLOWLIST = env_list("AI_HTTP_ALLOWLIST", "pypi.org,huggingface.co,127.0.0.1,localhost")
AI_SHELL_TIMEOUT = int(os.environ.get("AI_SHELL_TIMEOUT", "60"))
AI_STEP_MAX_RETRIES = int(os.environ.get("AI_STEP_MAX_RETRIES", "2"))
AI_MAX_STEPS = int(os.environ.get("AI_MAX_STEPS", "12"))
AI_EMBEDDING_BACKEND = os.environ.get("AI_EMBEDDING_BACKEND", "hashing" if ON_VERCEL else "auto")
AI_ALLOW_SCRIPTED = env_bool("AI_ALLOW_SCRIPTED", DEBUG)
AI_ALLOW_LOCAL_SUBPROCESS_TOOLS = env_bool("AI_ALLOW_LOCAL_SUBPROCESS_TOOLS", False)
AI_TRAINING_TIMEOUT = int(os.environ.get("AI_TRAINING_TIMEOUT", "7200"))

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "root": {"handlers": ["console"], "level": os.environ.get("DJANGO_LOG_LEVEL", "INFO")},
}

CACHES = {"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}}
LOGIN_URL = "/accounts/login/"
LOGIN_REDIRECT_URL = "/"
