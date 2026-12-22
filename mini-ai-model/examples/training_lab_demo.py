"""Small end-to-end demonstration of the MIE Training and Fine-Tuning Laboratory.

Runs entirely on CPU in a temporary MIE data directory: registers the sample
dataset, validates and previews it, shows the GPU/QLoRA compatibility report,
trains two tiny LoRA adapters with different ranks, compares them, inspects
logs and checkpoints, exports an adapter archive and re-loads it for scoring.

Usage:
    .venv/Scripts/python.exe examples/training_lab_demo.py
"""

from __future__ import annotations

import json
import shutil
import sys
import uuid
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mie import MieError  # noqa: E402
from mie.config.settings import Settings  # noqa: E402
from mie.training import (  # noqa: E402
    ComparisonRequest,
    RunCreateRequest,
    TrainingConfig,
    TrainingManager,
)

OWNER = "demo-user"
DATASET = PROJECT_ROOT / "examples" / "training" / "support_tickets.jsonl"


def main() -> int:
    scratch = PROJECT_ROOT / "test_tmp" / f"training-demo-{uuid.uuid4().hex[:8]}"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        return _run_demo(scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _run_demo(scratch: Path) -> int:
    settings = Settings(data_dir=scratch / "data", log_level="WARNING", environment="test")
    manager = TrainingManager(settings)

    print("1. Register the sample dataset")
    dataset = manager.register_dataset(
        OWNER,
        name="Support ticket triage (demo)",
        filename=DATASET.name,
        content=DATASET.read_bytes(),
        licence="MIT",
        source="MIE examples/training/support_tickets.jsonl",
        description="Eight synthetic support-ticket triage examples for the lab demo.",
    )
    print(
        f"   dataset={dataset.dataset_id} records={dataset.record_count} "
        f"train/val estimate={dataset.validation.estimated_train_records}/"
        f"{dataset.validation.estimated_validation_records} status={dataset.status}"
    )

    print("2. Re-validate and preview formatted records")
    validated = manager.validate_dataset(OWNER, dataset.dataset_id)
    preview = manager.preview_dataset(OWNER, dataset.dataset_id, limit=1)
    print(f"   valid={validated.validation.valid}; first example:")
    print("   " + preview.examples[0].text.replace("\n", "\n   "))

    print("3. Check QLoRA compatibility before asking for it")
    qlora_config = TrainingConfig(
        base_model_id="hf-qwen2.5-0.5b-instruct",
        technique="qlora",
        epochs=1,
        max_steps=10,
    )
    assessment = manager.assess(qlora_config)
    print(f"   compatible={assessment.compatible}")
    for reason in assessment.blocking_reasons:
        print(f"   blocking: {reason}")
    print(f"   safe alternative: {assessment.safe_alternative}")

    print("4. Plan and explicitly start two tiny-LoRA runs (CPU)")
    run_ids: list[str] = []
    for rank in (2, 4):
        run = manager.create_run(
            RunCreateRequest(
                owner_id=OWNER,
                name=f"Support triage tiny LoRA r{rank}",
                dataset_id=dataset.dataset_id,
                config=TrainingConfig(
                    base_model_id="mie-tiny-lm-v1",
                    technique="lora",
                    lora_rank=rank,
                    lora_alpha=8.0,
                    learning_rate=0.5,
                    epochs=6,
                    batch_size=8,
                    max_seq_length=128,
                    max_steps=120,
                    checkpoint_every=40,
                    seed=42,
                ),
            )
        )
        print(f"   planned {run.run_id}: status={run.status} (no training yet)")
        finished = manager.start_run(OWNER, run.run_id)
        metrics = finished.metrics
        assert metrics is not None
        print(
            f"   completed {finished.run_id}: status={finished.status} "
            f"base_val_loss={metrics.base_val_loss:.4f} "
            f"val_loss={metrics.val_loss:.4f} ppl={metrics.val_perplexity:.2f} "
            f"improvement={metrics.improvement_vs_base:.4f}"
        )
        run_ids.append(finished.run_id)

    print("5. Compare the two adapters on their identical validation split")
    comparison = manager.compare_runs(ComparisonRequest(owner_id=OWNER, run_ids=run_ids))
    print(f"   comparable={comparison.comparable} best_run_id={comparison.best_run_id}")
    for row in comparison.rows:
        print(
            f"   {row.run_id} rank={row.lora_rank} val_loss={row.val_loss:.4f} "
            f"trainable_params={row.trainable_parameters}"
        )

    print("6. Inspect checkpoints and logs")
    best_run = comparison.best_run_id or run_ids[0]
    checkpoints = manager.list_checkpoints(OWNER, best_run)
    logs = manager.get_logs(OWNER, best_run)
    print(
        f"   checkpoints={len(checkpoints.items)} best_step={checkpoints.best_step}; "
        f"log entries={logs.total}"
    )

    print("7. Export the best adapter archive (base weights are not included)")
    export = manager.export_adapter(OWNER, best_run)
    with zipfile.ZipFile(export.path) as archive:
        names = archive.namelist()
        metadata = json.loads(archive.read("metadata.json"))
    print(
        f"   export={export.filename} size={export.size_bytes} bytes "
        f"entries={names} base_weights_included="
        f"{metadata['base_model']['weights_included']}"
    )

    print("8. Re-load the exported tiny adapter and re-score the validation split")
    reloaded_eval, checkpoint = manager.evaluate_saved_tiny_adapter(OWNER, best_run)
    print(
        f"   step={checkpoint.step} reloaded_val_loss={reloaded_eval.loss:.4f} "
        f"ppl={reloaded_eval.perplexity:.2f}"
    )
    print("Demo finished successfully.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MieError as exc:
        print(f"MIE error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
