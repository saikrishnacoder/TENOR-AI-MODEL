#!/bin/sh
set -eu

if [ -z "${MIE_INFERENCE_API_KEY:-}" ]; then
    echo "MIE_INFERENCE_API_KEY must be set to a private random key (32+ characters)." >&2
    exit 1
fi

if [ -z "${MIE_ALLOWED_HOSTS:-}" ]; then
    echo "MIE_ALLOWED_HOSTS must contain the exact RunPod proxy hostname and localhost." >&2
    exit 1
fi

if [ ! -d /runpod-volume ]; then
    echo "Persistent volume is missing; mount the RunPod network volume at /runpod-volume." >&2
    exit 1
fi

mkdir -p /runpod-volume/mie/models
chown mie:mie /runpod-volume/mie /runpod-volume/mie/models
exec gosu mie mie serve --host 0.0.0.0 --port "${MIE_PORT:-8000}"
