# MIE — Current Plan and Status

The original Phase 1 foundation plan in this file has been superseded by the
implementation now in `src/mie`. This file records what is actually built and
what remains open.

## Goal and users

A local, single-user AI engine for a developer workstation: open-weight GGUF
models run through llama.cpp behind a local FastAPI service, SQLite registry
and MIE Studio dashboard. "Working" means the API reports measured hardware and
runtime state, can load an installed model, generate and stream text, and never
fabricates state or output.

## What is implemented (verified against source)

- Hardware detection: CPU, RAM, disk, NVIDIA GPU/VRAM/driver/CUDA, PyTorch.
- Model manager: bundled catalog, SHA-256 integrity verification, background
  downloads, lifecycle states (`not_installed`, `downloading`, `installed`,
  `loading`, `ready`, `unloading`, `error`), one loaded model at a time.
- Inference engine: llama.cpp backend (`llama-cpp-python`), GGUF loading,
  text generation, SSE streaming, typed OOM/availability/empty-prompt errors.
- Runtime status: `/api/v1/runtime/status` reports the real backend name and
  availability, loaded model, inference readiness, lifecycle state, device,
  GPU offload (only when a model is loaded) and last runtime error.
- Knowledge/RAG: PDF/TXT/Markdown/DOCX/CSV ingestion, cleaning, chunking,
  local embeddings, owner-scoped retrieval with citations.
- Memory, tools, task planning (single-step), training laboratory, evaluation
  and benchmarking lab, Python SDK, CLI, security hardening, Studio frontend.

## Architecture

- **FastAPI + uvicorn** local API under `/api/v1` with structured errors.
- **SQLite** for the model registry and feature stores under the configured data directory.
- **pydantic-settings** config: defaults → `mie.toml` → `.env` → `MIE_*`.
- **llama.cpp** is the only real inference backend; `UnimplementedBackend`
  remains only as a base contract for future backends.
- **Runtime config** (`src/mie/runtime/config.py`) owns device selection and
  defaults; `ModelManager` and `InferenceEngine` own actual load state.

## Current limitations / out of scope for now

- CUDA inference remains unverified on this Mini; the live Studio smoke test ran
  the installed Qwen model on CPU.
- No Windows desktop installer (PyInstaller extra only, no spec).
- Agent orchestration beyond single-step planning is not implemented.
- No SQLite migration framework; no package lockfile.
