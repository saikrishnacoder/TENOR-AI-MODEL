"""Dataset registration, validation, preview, formatting and isolation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from mie.config.settings import Settings
from mie.core.exceptions import TrainingDatasetError, TrainingDatasetNotFoundError
from mie.training import RunCreateRequest, TrainingManager
from mie.training.datasets import parse_and_validate, split_records
from tests.conftest import make_settings

OWNER = "alice"
OTHER = "bob"
SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "training" / "support_tickets.jsonl"


def _manager(settings: Settings, **overrides) -> TrainingManager:
    if overrides:
        settings = make_settings(settings.data_dir.parent, **overrides)
    return TrainingManager(settings)


def _register(manager: TrainingManager, owner: str = OWNER):
    return manager.register_dataset(
        owner,
        name="Support tickets",
        filename=SAMPLE.name,
        content=SAMPLE.read_bytes(),
        licence="MIT",
        source="MIE examples/training/support_tickets.jsonl",
        description="Synthetic demo data",
    )


def test_register_validate_preview_and_format(settings: Settings) -> None:
    manager = _manager(settings)
    record = _register(manager)
    assert record.dataset_id.startswith("ds_")
    assert record.format == "jsonl"
    assert record.record_count == 8
    assert record.status.value == "valid"
    assert record.licence == "MIT"
    assert record.validation.valid is True
    assert record.validation.estimated_train_records == 6
    assert record.validation.estimated_validation_records == 2
    assert record.validation.duplicate_records == 0
    assert record.validation.record_schemas == ["instruction"]
    assert record.validation.total_chars > 0

    stored = list((settings.training_directory / "datasets").glob("ds_*.jsonl"))
    assert len(stored) == 1
    assert manager.validate_dataset(OWNER, record.dataset_id).validation.valid is True

    preview = manager.preview_dataset(OWNER, record.dataset_id, limit=2)
    assert preview.total_examples == 8
    assert len(preview.examples) == 2
    assert preview.examples[0].text.startswith("### Instruction:\n")
    assert "### Response:\n" in preview.examples[0].text
    assert preview.examples[0].chars == len(preview.examples[0].text)

    plain = manager.preview_dataset(OWNER, record.dataset_id, limit=1, style="plain")
    assert "### Instruction:" not in plain.examples[0].text
    assert plain.examples[0].text.startswith("Classify the ticket priority.")

    listed = manager.list_datasets(OWNER)
    assert listed.total == 1
    assert listed.items[0].dataset_id == record.dataset_id


def test_duplicates_are_warned_and_split_without_leakage(settings: Settings) -> None:
    manager = _manager(settings)
    line = '{"instruction": "Say hello", "output": "Hello there"}\n'
    extra = "".join(
        f'{{"instruction": "Say {word}", "output": "Reply {index}"}}\n'
        for index, word in enumerate(["one", "two", "three"], start=2)
    )
    record = manager.register_dataset(
        OWNER,
        name="Duplicates",
        filename="dupes.jsonl",
        content=(line + line + extra).encode(),
        licence="CC0-1.0",
        source="unit test",
    )
    assert record.record_count == 5
    assert record.validation.unique_records == 4
    assert record.validation.duplicate_records == 1
    assert any("duplicate" in warning.lower() for warning in record.validation.warnings)

    parsed = parse_and_validate(
        (line + line + extra).encode(),
        "dupes.jsonl",
        max_bytes=10_000,
        max_records=100,
        max_record_chars=1_000,
    )
    train, validation, removed = split_records(parsed.records, seed=42, validation_fraction=0.25)
    assert removed == 1
    assert len(validation) == 1
    assert len(train) == 3
    train_keys = {" ".join(item["instruction"].lower().split()) for item in train}
    val_keys = {" ".join(item["instruction"].lower().split()) for item in validation}
    assert train_keys.isdisjoint(val_keys)

    same_train, same_val, _ = split_records(parsed.records, seed=42, validation_fraction=0.25)
    assert same_train == train
    assert same_val == validation


def test_csv_markdown_and_json_array_are_supported(settings: Settings) -> None:
    manager = _manager(settings)
    csv_record = manager.register_dataset(
        OWNER,
        name="CSV prompts",
        filename="prompts.csv",
        content=b"prompt,completion\nSay hi,Hello\nSay bye,Goodbye\nSay thanks,Thanks\n",
        licence="CC0-1.0",
        source="unit test",
    )
    assert csv_record.format == "csv"
    assert csv_record.validation.record_schemas == ["prompt_completion"]
    assert csv_record.record_count == 3

    md_record = manager.register_dataset(
        OWNER,
        name="Markdown notes",
        filename="notes.md",
        content=b"# Heading\n\nFirst paragraph about MIE.\n\nSecond paragraph about training.\n",
        licence="CC0-1.0",
        source="unit test",
    )
    assert md_record.format == "md"
    assert md_record.validation.record_schemas == ["text"]
    assert md_record.record_count == 3

    json_record = manager.register_dataset(
        OWNER,
        name="JSON array",
        filename="pairs.json",
        content=(
            b'[{"messages": [{"role": "user", "content": "Hi"}, '
            b'{"role": "assistant", "content": "Hello"}]}, '
            b'{"question": "2+2?", "answer": "4"}]'
        ),
        licence="CC0-1.0",
        source="unit test",
    )
    assert json_record.format == "json"
    assert json_record.validation.record_schemas == ["messages", "question_answer"]


@pytest.mark.parametrize(
    ("filename", "content", "expected"),
    [
        ("empty.jsonl", b"", "empty"),
        ("notes.pdf", b"%PDF-1.4", "Unsupported dataset format"),
        ("bad.jsonl", b"{not json}\n", "invalid JSON"),
        ("missing.jsonl", b'{"instruction": "Only an instruction"}\n', "expected messages"),
        ("single.jsonl", b'{"text": "only one record"}\n', "at least 2 unique records"),
        ("binary.txt", b"\xff\xfe\x00\x01", "UTF-8"),
        (
            "dupes-only.jsonl",
            b'{"text": "same"}\n{"text": "  SAME  "}\n',
            "at least 2 unique records",
        ),
    ],
)
def test_invalid_datasets_are_rejected(
    settings: Settings, filename: str, content: bytes, expected: str
) -> None:
    manager = _manager(settings)
    with pytest.raises(TrainingDatasetError) as excinfo:
        manager.register_dataset(
            OWNER,
            name="Invalid",
            filename=filename,
            content=content,
            licence="MIT",
            source="unit test",
        )
    assert expected.lower() in str(excinfo.value).lower()
    assert manager.list_datasets(OWNER).total == 0


def test_dataset_size_and_record_limits(settings: Settings) -> None:
    manager = _manager(settings, training_max_dataset_bytes=1024, training_max_record_chars=40)
    with pytest.raises(TrainingDatasetError, match="limit is 1024"):
        manager.register_dataset(
            OWNER,
            name="Too big",
            filename="big.txt",
            content=b"a" * 2048,
            licence="MIT",
            source="unit test",
        )
    with pytest.raises(TrainingDatasetError):
        manager.register_dataset(
            OWNER,
            name="Long records",
            filename="long.jsonl",
            content=(b'{"text": "' + b"x" * 80 + b'"}\n{"text": "' + b"y" * 80 + b'"}\n'),
            licence="MIT",
            source="unit test",
        )


def test_dataset_tampering_is_detected(settings: Settings) -> None:
    manager = _manager(settings)
    record = _register(manager)
    stored = settings.training_directory / "datasets" / f"{record.dataset_id}.jsonl"
    stored.write_bytes(SAMPLE.read_bytes() + b'{"text": "injected record"}\n')
    validated = manager.validate_dataset(OWNER, record.dataset_id)
    assert validated.validation.valid is False
    assert validated.status.value == "invalid"
    assert any("checksum" in error for error in validated.validation.errors)
    with pytest.raises(TrainingDatasetError, match="failed validation"):
        manager.create_run(
            RunCreateRequest(owner_id=OWNER, name="Tampered", dataset_id=record.dataset_id)
        )


def test_owner_isolation_for_datasets(settings: Settings) -> None:
    manager = _manager(settings)
    record = _register(manager)
    assert manager.list_datasets(OTHER).total == 0
    with pytest.raises(TrainingDatasetNotFoundError):
        manager.get_dataset(OTHER, record.dataset_id)
    with pytest.raises(TrainingDatasetNotFoundError):
        manager.validate_dataset(OTHER, record.dataset_id)
    with pytest.raises(TrainingDatasetNotFoundError):
        manager.preview_dataset(OTHER, record.dataset_id)
