"""Dataset preparation and training job orchestration."""
from __future__ import annotations

import json

from django.test import TestCase

from apps.training.models import Dataset, DatasetRecord, TrainingJob
from apps.training.services import build_training_plan, import_jsonl, normalise_record, start_job

ROWS = [
    {"instruction": "Add two numbers", "output": "Use the + operator."},
    {"instruction": "Add two numbers", "output": "Use the + operator."},  # duplicate
    {"prompt": "What is a list?", "completion": "An ordered collection."},
    {"question": "Explain HTTP", "answer": "A request/response protocol."},
    {"messages": [{"role": "user", "content": "Greet the team warmly"}, {"role": "assistant", "content": "Good morning team, welcome aboard."}]},
    {"instruction": "too short", "output": "x"},  # rejected
    {"broken": True},  # rejected
]


class DatasetPrepTests(TestCase):
    def test_normalise_accepts_common_shapes(self) -> None:
        self.assertEqual(normalise_record({"instruction": "Do work now", "output": "Done properly"})["instruction"], "Do work now")
        self.assertEqual(normalise_record({"prompt": "Ask clearly", "completion": "Answer fully"})["output"], "Answer fully")
        messages = normalise_record({
            "messages": [
                {"role": "user", "content": "Hello assistant"},
                {"role": "assistant", "content": "Hello human"},
            ]
        })
        self.assertEqual(messages["instruction"], "Hello assistant")
        self.assertIsNone(normalise_record({"broken": True}))
        self.assertIsNone(normalise_record({"instruction": "short", "output": "x"}))

    def test_import_dedupes_splits_and_exports(self) -> None:
        dataset = Dataset.objects.create(name="unit-dataset")
        raw = "\n".join(json.dumps(row) for row in ROWS)
        report = import_jsonl(dataset, raw, validation_ratio=0.2)

        self.assertEqual(report.accepted, 4)
        self.assertEqual(report.duplicates, 1)
        self.assertEqual(report.rejected, 2)
        self.assertEqual(report.train + report.validation, 4)
        self.assertEqual(DatasetRecord.objects.filter(dataset=dataset).count(), 4)
        dataset.refresh_from_db()
        self.assertEqual(dataset.status, Dataset.Status.READY)
        self.assertTrue(dataset.jsonl_path.endswith("train.jsonl"))

    def test_empty_import_stays_draft(self) -> None:
        dataset = Dataset.objects.create(name="empty-dataset")
        report = import_jsonl(dataset, "not json at all")
        dataset.refresh_from_db()
        self.assertEqual(report.accepted, 0)
        self.assertEqual(dataset.status, Dataset.Status.DRAFT)

    def test_dedupe_compares_complete_instruction_input_and_output(self) -> None:
        dataset = Dataset.objects.create(name="Distinct examples")
        example = {"instruction": "X" * 4100, "output": "First answer"}
        rows = [example, {**example, "output": "Second answer"}, {**example, "input": "Other"}, example]
        report = import_jsonl(dataset, "\n".join(json.dumps(row) for row in rows))
        self.assertEqual((report.accepted, report.duplicates), (3, 1))


class TrainingJobTests(TestCase):
    def make_dataset(self) -> Dataset:
        dataset = Dataset.objects.create(name="train-dataset")
        import_jsonl(dataset, "\n".join(json.dumps(row) for row in ROWS[:5]))
        return dataset

    def test_plan_contains_script_and_parameters(self) -> None:
        job = TrainingJob.objects.create(
            name="lora-plan", dataset=self.make_dataset(), method=TrainingJob.Method.LORA, base_model_name="Qwen/Qwen2.5-0.5B-Instruct"
        )
        plan = build_training_plan(job)
        self.assertIn("train_lora.py", plan["script"])
        self.assertIn("--lora-r", plan["command"])
        self.assertEqual(plan["parameters"]["lora_r"], 8)

    def test_tiny_from_scratch_plan_uses_the_other_script(self) -> None:
        job = TrainingJob.objects.create(name="tiny", dataset=self.make_dataset(), method=TrainingJob.Method.TINY_FROM_SCRATCH)
        plan = build_training_plan(job)
        self.assertIn("train_tiny_lm.py", plan["script"])
        self.assertEqual(plan["parameters"]["n_layer"], 2)

    def test_dry_run_job_validates_dataset(self) -> None:
        dataset = self.make_dataset()
        job = TrainingJob.objects.create(name="dry", dataset=dataset, method=TrainingJob.Method.DRY_RUN)
        start_job(job)
        job.refresh_from_db()
        self.assertEqual(job.status, TrainingJob.Status.SUCCEEDED)
        self.assertGreater(job.metrics.get("validated_records", 0), 0)

    def test_dry_run_fails_on_empty_dataset(self) -> None:
        dataset = Dataset.objects.create(name="no-records")
        job = TrainingJob.objects.create(name="dry-empty", dataset=dataset, method=TrainingJob.Method.DRY_RUN)
        start_job(job)
        job.refresh_from_db()
        self.assertEqual(job.status, TrainingJob.Status.FAILED)
        self.assertIn("no records", job.error)
