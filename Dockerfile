FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DJANGO_SETTINGS_MODULE=aiplatform.settings

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libpq-dev curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU wheels keep the image usable on laptops; GPU hosts pass
# TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 at build time.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install torch==2.9.1 --index-url "${TORCH_INDEX_URL}" \
    && pip install -r requirements.txt

COPY . .

RUN python manage.py collectstatic --noinput

RUN useradd --create-home --uid 10001 platform \
    && mkdir -p /app/data/workspaces /app/data/models /app/data/hf \
    && chown -R platform:platform /app
USER platform

EXPOSE 8000
CMD ["daphne", "-b", "0.0.0.0", "-p", "8000", "aiplatform.asgi:application"]
