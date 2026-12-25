# Always-on Mini inference on RunPod

This deployment keeps the Django dashboard and PostgreSQL database on Vercel
and runs Mini as a private-key-protected OpenAI-compatible inference service
inside an always-on RunPod Secure Cloud Pod. Mini databases, logs, and GGUF
weights live on a RunPod network volume mounted at `/runpod-volume`; they
survive container replacement while the volume is retained.

The `mini-ai-model/Dockerfile.runpod` image compiles `llama-cpp-python` with
CUDA support. Build it from the repository root and publish it to a private or
public container registry accessible to RunPod:

```sh
docker build -f mini-ai-model/Dockerfile.runpod -t tenor-mini:runpod .
docker tag tenor-mini:runpod YOUR_REGISTRY/tenor-mini:runpod
docker push YOUR_REGISTRY/tenor-mini:runpod
```

## Create the Pod

In RunPod, create a **Secure Cloud Pod** in a data center that supports both
the GPU you choose and network volumes. Attach a network volume and mount it at
`/runpod-volume`. Use the published image, expose TCP port `8000`, and leave
the Pod running. Set the Pod's restart policy to restart the container after a
failure. Do not use a serverless endpoint or an interruptible Community Cloud
Pod for an always-on production service.

Set these container environment variables in RunPod. Use the exact HTTPS proxy
hostname RunPod assigns to port 8000 in `MIE_ALLOWED_HOSTS` after the Pod is
created. The value must be a JSON list, for example
`["YOUR-POD-ID-8000.proxy.runpod.net","localhost","127.0.0.1"]`.

| Variable | Value |
|---|---|
| `MIE_ENVIRONMENT` | `production` |
| `MIE_DATA_DIR` | `/runpod-volume/mie` |
| `MIE_HOST` | `0.0.0.0` |
| `MIE_PORT` | `8000` |
| `MIE_ALLOW_NON_LOCAL_BIND` | `true` |
| `MIE_REQUIRE_TOKEN` | `true` |
| `MIE_ALLOWED_HOSTS` | JSON list with exact proxy hostname, `localhost`, `127.0.0.1` |
| `MIE_CORS_ORIGINS` | `[]` |
| `MIE_INFERENCE_API_KEY` | A private random printable value, at least 32 characters |

Generate the inference key in a trusted terminal (do not put it in Git or
chat):

```sh
python3 -c 'import secrets; print(secrets.token_urlsafe(48))'
```

The service creates a separate Studio management token on the volume. The
dashboard only receives the inference key; never configure the Studio token in
Vercel. The image fails closed if the volume, exact allowed-host list, or
inference key is missing.

## Install and warm the reviewed model

On the first Pod start, Mini launches with the reviewed catalog and leaves
weights unloaded. Use the pod's terminal/exec session to access the service
locally within the container. Read the generated Studio token from
`/runpod-volume/mie/secret.key` in that terminal, then start the catalog
download and load requests with that token:

```sh
TOKEN="$(cat /runpod-volume/mie/secret.key)"
curl -fsS -H "Authorization: Bearer $TOKEN" -X POST \
  http://127.0.0.1:8000/api/v1/models/qwen2.5-1.5b-instruct-q4_k_m/download
```

Poll the corresponding `GET /api/v1/models/qwen2.5-1.5b-instruct-q4_k_m/download`
endpoint with the same bearer token until the download completes, then load
the model:

```sh
curl -fsS -H "Authorization: Bearer $TOKEN" -X POST \
  http://127.0.0.1:8000/api/v1/models/qwen2.5-1.5b-instruct-q4_k_m/load
```

The catalog pins the Qwen2.5 1.5B GGUF file to a SHA-256 digest and lists its
Apache-2.0 license. Mini checks that digest before loading. Keep the token only
in the Pod terminal; it grants Studio management access. The model ID must
match Vercel's reviewed model ID below. Set `MIE_STARTUP_MODEL` in the Pod to
`qwen2.5-1.5b-instruct-q4_k_m` after the first verified load and restart the
container once. Future container starts then load the model from the mounted
volume automatically.

## Connect the Vercel dashboard

After RunPod reports the Pod ready, use its HTTPS proxy base URL ending in
`/v1`, for example `https://YOUR-POD-ID-8000.proxy.runpod.net/v1`. In the
Vercel project's production environment variables set:

```text
AI_LOCAL_ONLY=0
AI_DEFAULT_BACKEND=openai_compatible
AI_DEFAULT_MODEL=qwen2.5-1.5b-instruct-q4_k_m
AI_OPENAI_COMPAT_URL=https://YOUR-POD-ID-8000.proxy.runpod.net/v1
AI_OPENAI_COMPAT_KEY=<the same private MIE_INFERENCE_API_KEY>
AI_ENFORCE_MODEL_POLICY=1
```

Save the key with Vercel's secret environment-variable UI. Do not commit a
real key. Redeploy Vercel, then run `python manage.py check_launch
--probe-inference` from a trusted environment with the same production
settings. A successful check sends a short prompt. Verify `/api/health/`
reports `database=ok`, `local_only=false`, and `inference_configured=true`,
then sign in and send a chat message from the dashboard. From a trusted
checkout with the same production variables, verify with:

```sh
python manage.py check_launch --probe-inference
```

## Operations

Watch Pod uptime, GPU utilization, memory, and logs. Set a RunPod spending
limit/alert and review the current GPU and network-volume pricing before
starting the Pod; an always-on Pod incurs compute charges while idle. Back up
the network volume, including `/runpod-volume/mie`, before upgrades. Updating
the container image should preserve model weights and Mini's SQLite records.
Test a fresh Pod restart and a Vercel chat after each image update.

The existing laptop-local Studio launcher remains separate from this hosted
inference configuration. Do not expose Mini Studio or its management API as a
public web app.
