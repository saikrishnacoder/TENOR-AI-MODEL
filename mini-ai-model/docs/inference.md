# Local inference

The inference engine runs open-weight GGUF models on this machine through
[llama.cpp](https://github.com/ggerganov/llama.cpp) (the `llama-cpp-python`
package). Nothing leaves the machine and no output is ever fabricated: if the
runtime is missing, the model is not loaded, or generation fails, the engine
raises a typed error instead of returning text.

## Installing the runtime

```bash
# CPU build (works on any machine, slower)
pip install "mini-intelligence-engine[cpu]"

# NVIDIA build (CUDA toolkit required at build time)
CMAKE_ARGS="-DGGML_CUDA=on" pip install "mini-intelligence-engine[nvidia]"
```

`llama-cpp-python` has no prebuilt Windows wheel for every Python version, so
the first install compiles llama.cpp and needs a C++ toolchain (Visual Studio
Build Tools and CMake on Windows). The engine reports
`backend_available: false` with the reason at `GET /api/v1/inference/status`
until the package is importable.

## Loading a model

Models are loaded from the managed model directory
(`%LOCALAPPDATA%\MIE\models` by default) after they are installed and verified:

```bash
# start the API, then (in another terminal) install and load the approved model
mie serve
curl -X POST http://127.0.0.1:8000/api/v1/models/qwen2.5-0.5b-instruct-q4_k_m/download
curl -X POST http://127.0.0.1:8000/api/v1/models/qwen2.5-0.5b-instruct-q4_k_m/load
```

The loader picks the largest `.gguf` file in the model directory and honours the
per-model configuration (`device`, `context_length`, `threads`, `gpu_layers`).
Sampling and length come from each request; the table under "Generation" lists
the defaults.

Only **one** large model is loaded at a time. Loading a second model while one
is ready raises `model_busy`; unload first.

## CPU and GPU execution

| Setting | Behaviour |
|---|---|
| `device = "cpu"` | `n_gpu_layers = 0`; all layers and the KV cache stay in system RAM. Works on any CPU. |
| `device = "cuda"` | Requires an NVIDIA GPU, a CUDA-enabled build of llama.cpp and drivers that report CUDA support. `gpu_layers` layers are offloaded; the rest stay on the CPU. |
| `device = "auto"` (default) | GPU when a compatible device is detected **and** the model's weights fit the reported VRAM; otherwise CPU. |

The engine asks the backend `supports_gpu_offload()`, which calls
`llama_supports_gpu_offload()`. A CUDA device that is present but whose build
lacks GPU support is reported, not silently used.

Memory checks happen before loading:

* weights (plus ~15% KV-cache scratch, scaled by context length) are compared
  with **total** system RAM; if they exceed it, loading is refused with
  `insufficient_memory` (HTTP 507) and nothing is allocated.
* an explicit `device = "cuda"` is refused with `insufficient_memory` when the
  model's `min_vram_mb` exceeds the GPU's reported VRAM.

Out-of-memory raised by the runtime during loading or generation (CUDA OOM,
"not enough memory", allocation failures) is translated to
`model_out_of_memory` (HTTP 507) with the original detail attached.

## Generation

```bash
curl -X POST http://127.0.0.1:8000/api/v1/inference/complete \
  -H "content-type: application/json" \
  -d '{"prompt": "Explain GGUF in one sentence.", "max_tokens": 64, "temperature": 0.2, "top_p": 0.9}'
```

| Option | Range | Default |
|---|---|---|
| `max_tokens` | 1–8192 | 256 |
| `temperature` | 0–2 | 0.7 |
| `top_p` | (0, 1] | 0.95 |
| `repetition_penalty` | 0.5–2 | 1.1 |
| `stop` | up to 8 strings | none |
| `seed` | -1 (random) or ≥ 0 | -1 |

Out-of-range values are rejected with HTTP 422 before reaching the runtime.

The response carries the text, the finish reason and `TokenStats`
(`prompt_tokens`, `completion_tokens`, `tokens_per_second`, `duration_ms`,
`usage_source`). Non-streaming calls use llama.cpp's own token usage when the
runtime reports it; streaming calls count with the tokenizer and mark
`usage_source: "tokenizer"` because the runtime only reports usage at the end of
a stream.

## Streaming and cancellation

`POST /api/v1/inference/stream` returns Server-Sent Events:

```
data: {"delta": "GGUF", "done": false}
data: {"delta": " is", "done": false}
data: {"delta": "", "done": true, "stats": {...}}
data: [DONE]
```

Errors mid-stream arrive as a named event:

```
event: error
data: {"error": {"code": "model_out_of_memory", "message": "..."}}
```

The response includes an `X-Generation-ID` header. To stop generation from the
Studio or another client, call
`DELETE /api/v1/inference/stream/{generation_id}` while the stream is active.
The backend stops at the next token boundary and emits a final chunk with
`finish_reason: "cancelled"`. Closing the stream also signals cancellation.
A non-streaming `complete` request cannot be interrupted once the runtime starts.

## Limits worth knowing

* Streaming token counts are tokenizer approximations, not the runtime's usage.
* The GPU path is only as good as the installed build: a CPU-only llama.cpp
  reports no GPU support even when an NVIDIA card is present.
* Loading is synchronous; a large model blocks the request until it is resident.
