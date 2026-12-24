# Training and Fine-Tuning Laboratory

The laboratory plans, runs, evaluates and exports LoRA/QLoRA adapter experiments
against a small registry of trainable base models. It never trains a foundation
model from scratch, never starts training on upload or plan, and never modifies
or redistributes original base weights. Every adapter records the base-model
and dataset licences.

## Trainable bases

| Base id | Backend | Techniques | Where it runs |
| --- | --- | --- | --- |
| `mie-tiny-lm-v1` | Pure-Python tiny LoRA | `lora` | CPU, no extra packages |
| `hf-qwen2.5-0.5b-instruct` | Hugging Face + PEFT | `lora`, `qlora` | CUDA GPU + `[training]` extra |
| `hf-qwen2.5-1.5b-instruct` | Hugging Face + PEFT | `lora`, `qlora` | CUDA GPU + `[training]` extra |

The tiny demonstrator is a frozen uniform character-bigram prior with a
trainable low-rank adapter. It is a real gradient-based LoRA loop used to verify
datasets, progress, checkpoints, comparison and export on CPU. It is not a
language model, and its metrics do not measure LLM fine-tuning quality.

The two Qwen entries are real instruction-tuned bases. Starting one downloads
the base weights on first use, freezes them, and trains a PEFT adapter. QLoRA
loads the base in 4-bit NF4 through `bitsandbytes`.

## CPU and GPU execution

CPU:

- Works with the default Python environment: no PyTorch, Transformers or PEFT.
- `base_model_id="mie-tiny-lm-v1"`, `technique="lora"`.
- Requests for `qlora` or Hugging Face bases return `compatible=false` with the
  exact blocking reasons and a safe alternative. They are not started silently.

GPU (optional):

1. Install the optional extras in a CUDA-enabled environment:
   `pip install -e ".[training]"`.
2. Verify `nvidia-smi` and `torch.cuda.is_available()` report the GPU.
3. Check compatibility before planning: `POST /api/v1/training/compatibility`
   with a `TrainingConfig`.
4. Start explicitly: `POST /api/v1/training/runs/{run_id}/start`.

The compatibility check measures total and free VRAM through `nvidia-smi` and
uses a conservative estimate: about 2 GB per billion parameters plus 2 GB
overhead for LoRA, and 0.6 GB per billion parameters plus 2 GB overhead for
QLoRA. If free VRAM is below the estimate, or the packages, CUDA runtime or GPU
are missing, the run reports why and suggests the tiny CPU demonstrator, a
smaller rank/sequence length, QLoRA, freeing GPU memory, or a larger GPU.

The Hugging Face/PEFT code path is not exercised on CPU-only machines. It is
guarded by the compatibility check and kept as an optional runtime.

## Datasets

In production, non-loopback or inference-key mode, record permission for
the intended training use. Supply the source and licence when uploading.
Tick the permission box on upload or use **Confirm permission** in Datasets
after reviewing the file. The API accepts `rights_confirmed=true` on upload.
For an existing dataset, send `PUT /api/v1/training/datasets/{dataset_id}/rights`
with `owner_id`, the current `content_sha256` and a boolean `rights_confirmed`.
Keep the underlying permission and attribution records separately.

Withdrawing confirmation blocks new starts, queued execution, exports and
archive downloads under this policy. It cannot recall a downloaded archive
or stop training that is already in progress. Local owner IDs group data
within a trusted workstation and do not authenticate separate users.

Register with `POST /api/v1/training/datasets` (multipart: `owner_id`, `name`,
`licence`, `source`, optional `description`, and `file`). Supported formats:

- JSONL / JSON array: `messages`, `instruction`+`output` (optional `input`),
  `prompt`+`completion`, `question`+`answer`, or `text`.
- CSV with one of those header sets.
- TXT / Markdown: paragraphs (or lines) as text records.

Validation rejects empty, malformed, oversized, non-UTF-8, unsupported and
single-record files, and warns about duplicates and small datasets. Splits are
deterministic from the seed and keep duplicate content in one split only, so the
same record never appears in both training and validation.

## Lifecycle and artefacts

1. Register and validate a dataset.
2. Create a run (`POST /api/v1/training/runs`): status `planned`, with hardware
   compatibility and licences stored. No training starts.
3. Start explicitly (`POST /runs/{id}/start`). The API queues the run and returns
   `202`; pass `?wait=true` for synchronous local execution.
4. Poll the run for `progress`, `metrics` and `status` (`completed`/`failed`).
5. Inspect checkpoints and logs, compare completed runs, and export a zip with
   `adapter.json` or `adapter/` plus `metadata.json`.

Artefacts live under the configurable training directory
(`MIE_TRAINING_DIR`, default `<data_dir>/training`):

- `datasets/` stored uploads
- `runs/<run_id>/checkpoints/` adapter checkpoints
- `exports/` exported adapter archives

The SQLite store defaults to `<data_dir>/training.db` (`MIE_TRAINING_DB_PATH`).
Only metadata is stored in the database; weights and adapters are files.

## Sharing an adapter

The export keeps the recorded base model and dataset terms, source information
and dataset checksum in `metadata.json`. An Apache-2.0 base also includes
`BASE-MODEL-LICENSE.txt`. The uploader supplies the dataset licence. Confirm
that the rights cover training and the proposed use of the adapter. Include
any required credits, notices and modification history before redistribution.

## Comparison

`POST /api/v1/training/compare` accepts up to 20 run ids. Rows are directly
comparable only when the runs share the dataset checksum, base model, seed,
validation fraction and maximum sequence length. Each run reports base
validation loss (frozen base before training) and adapted validation loss,
perplexity and next-token/character accuracy on the same held-out split; the
best completed run is the one with the lowest adapted validation loss.

## Demonstration

```bash
.venv/Scripts/python.exe examples/training_lab_demo.py
```

The workflow runs entirely in a temporary directory, registers
`examples/training/support_tickets.jsonl`, prints the QLoRA compatibility
explanation, trains two tiny LoRA adapters, compares them, lists checkpoints and
logs, exports the best adapter and re-loads it for scoring.
