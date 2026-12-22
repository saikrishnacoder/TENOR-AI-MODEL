"""Dataset parsing, validation, formatting and leakage-free splitting.

Supported uploads are JSONL, JSON arrays, CSV and plain text/Markdown. Every
record is normalised to one of a small set of conversation shapes; validation
rejects empty, malformed, oversized or single-record datasets before a run can
be created.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from mie.core.exceptions import TrainingDatasetError
from mie.training.schemas import DatasetFormat, DatasetValidation

SUPPORTED_FORMATS: dict[str, DatasetFormat] = {
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".json": "json",
    ".csv": "csv",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}
MAX_FILENAME_LENGTH = 255
MAX_ERROR_ITEMS = 20
TINY_VOCAB_CHARS = frozenset(chr(code) for code in range(32, 127)) | {"\n", "\t"}


@dataclass
class ParsedDataset:
    format: DatasetFormat
    records: list[dict[str, Any]] = field(default_factory=list)
    validation: DatasetValidation = field(default_factory=lambda: DatasetValidation(valid=False))


def normalise_filename(filename: str) -> tuple[str, DatasetFormat]:
    raw = filename.strip()
    if not raw:
        raise TrainingDatasetError("Dataset filename must not be empty")
    if "\x00" in raw or any(ord(ch) < 32 for ch in raw):
        raise TrainingDatasetError("Dataset filename must not contain control characters")
    name = raw.replace("\\", "/").split("/")[-1].strip()
    if not name or name in {".", ".."}:
        raise TrainingDatasetError("Dataset filename is invalid")
    if len(name) > MAX_FILENAME_LENGTH:
        raise TrainingDatasetError(
            f"Dataset filename must be at most {MAX_FILENAME_LENGTH} characters"
        )
    suffix = PurePosixPath(name).suffix.lower()
    fmt = SUPPORTED_FORMATS.get(suffix)
    if fmt is None:
        allowed = ", ".join(sorted(SUPPORTED_FORMATS))
        raise TrainingDatasetError(
            f"Unsupported dataset format {suffix or '(none)'}; supported: {allowed}"
        )
    return name, fmt


def _clean_string(value: Any, field_name: str, index: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"record {index}: '{field_name}' must be a string")
    return value.strip()


def _normalise_messages(value: Any, index: int) -> dict[str, Any]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"record {index}: 'messages' must be a non-empty list")
    messages: list[dict[str, str]] = []
    for message_index, message in enumerate(value):
        if not isinstance(message, dict):
            raise ValueError(f"record {index}: messages[{message_index}] must be an object")
        role = _clean_string(message.get("role"), f"messages[{message_index}].role", index)
        content = _clean_string(message.get("content"), f"messages[{message_index}].content", index)
        if not role:
            raise ValueError(f"record {index}: message role must not be empty")
        if not content:
            raise ValueError(f"record {index}: message content must not be empty")
        messages.append({"role": role, "content": content})
    return {"messages": messages}


def normalise_record(raw: Any, index: int) -> tuple[dict[str, Any], str]:
    """Return a normalised record and its schema name, or raise ValueError."""
    if not isinstance(raw, dict):
        raise ValueError(f"record {index}: expected a JSON object")
    if "messages" in raw:
        return _normalise_messages(raw["messages"], index), "messages"

    if "instruction" in raw and "output" in raw:
        instruction = _clean_string(raw.get("instruction"), "instruction", index)
        output = _clean_string(raw.get("output"), "output", index)
        if not instruction:
            raise ValueError(f"record {index}: 'instruction' must not be empty")
        if not output:
            raise ValueError(f"record {index}: 'output' must not be empty")
        record: dict[str, Any] = {"instruction": instruction, "output": output}
        if raw.get("input") is not None:
            input_text = _clean_string(raw.get("input"), "input", index)
            if input_text:
                record["input"] = input_text
        return record, "instruction"

    if "prompt" in raw and "completion" in raw:
        prompt = _clean_string(raw.get("prompt"), "prompt", index)
        completion = _clean_string(raw.get("completion"), "completion", index)
        if not prompt:
            raise ValueError(f"record {index}: 'prompt' must not be empty")
        if not completion:
            raise ValueError(f"record {index}: 'completion' must not be empty")
        return {"prompt": prompt, "completion": completion}, "prompt_completion"

    if "question" in raw and "answer" in raw:
        question = _clean_string(raw.get("question"), "question", index)
        answer = _clean_string(raw.get("answer"), "answer", index)
        if not question:
            raise ValueError(f"record {index}: 'question' must not be empty")
        if not answer:
            raise ValueError(f"record {index}: 'answer' must not be empty")
        return {"question": question, "answer": answer}, "question_answer"

    if "text" in raw:
        text = _clean_string(raw.get("text"), "text", index)
        if not text:
            raise ValueError(f"record {index}: 'text' must not be empty")
        return {"text": text}, "text"

    raise ValueError(
        f"record {index}: expected messages, instruction+output, prompt+completion, "
        "question+answer, or text"
    )


def format_record(record: dict[str, Any], style: str = "chat") -> str:
    """Format one normalised record for a causal-LM training example."""
    if style not in {"chat", "plain"}:
        raise ValueError("style must be 'chat' or 'plain'")
    if "messages" in record:
        if style == "plain":
            return "\n\n".join(message["content"] for message in record["messages"])
        return "\n".join(
            f"<|{message['role']}|>\n{message['content']}" for message in record["messages"]
        )
    if "instruction" in record:
        if style == "plain":
            parts = [record["instruction"]]
            if record.get("input"):
                parts.append(record["input"])
            parts.append(record["output"])
            return "\n\n".join(parts)
        prompt = f"### Instruction:\n{record['instruction']}"
        if record.get("input"):
            prompt += f"\n\n### Input:\n{record['input']}"
        return f"{prompt}\n\n### Response:\n{record['output']}"
    if "prompt" in record:
        if style == "plain":
            return f"{record['prompt']}\n\n{record['completion']}"
        return f"### Prompt:\n{record['prompt']}\n\n### Completion:\n{record['completion']}"
    if "question" in record:
        if style == "plain":
            return f"{record['question']}\n\n{record['answer']}"
        return f"### Question:\n{record['question']}\n\n### Answer:\n{record['answer']}"
    if "text" in record:
        return record["text"]
    raise ValueError("Unsupported normalised record")


def _decode(content: bytes) -> str:
    if not content:
        raise TrainingDatasetError("Dataset file is empty")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TrainingDatasetError("Dataset must be UTF-8 encoded text") from exc
    if not text.strip():
        raise TrainingDatasetError("Dataset file contains no text")
    return text


def _parse_jsonl(text: str, max_records: int, errors: list[str]) -> list[Any]:
    raw_records: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if len(raw_records) >= max_records:
            errors.append(f"dataset exceeds the maximum of {max_records} records")
            break
        try:
            raw_records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid JSON ({exc.msg})")
    return raw_records


def _parse_json(text: str, max_records: int, errors: list[str]) -> list[Any]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        errors.append(f"invalid JSON ({exc.msg} at line {exc.lineno})")
        return []
    if isinstance(payload, dict) and "records" in payload:
        payload = payload["records"]
    if not isinstance(payload, list):
        errors.append("JSON dataset must be an array of records")
        return []
    if len(payload) > max_records:
        errors.append(f"dataset exceeds the maximum of {max_records} records")
        return payload[:max_records]
    return payload


def _parse_csv(text: str, max_records: int, errors: list[str]) -> list[dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    headers = [header.strip() for header in (reader.fieldnames or [])]
    if not headers:
        errors.append("CSV dataset is missing a header row")
        return []
    allowed_shapes = (
        {"instruction", "output"},
        {"prompt", "completion"},
        {"question", "answer"},
        {"text"},
    )
    header_set = set(headers)
    if not any(shape <= header_set for shape in allowed_shapes):
        errors.append(
            "CSV header must contain instruction+output, prompt+completion, "
            "question+answer, or text"
        )
        return []
    reader.fieldnames = headers
    records: list[dict[str, Any]] = []
    try:
        for row_number, row in enumerate(reader, start=2):
            if len(records) >= max_records:
                errors.append(f"dataset exceeds the maximum of {max_records} records")
                break
            if not any(
                (value or "").strip()
                for key, value in row.items()
                if key and isinstance(value, str)
            ):
                continue
            if None in row:
                errors.append(f"row {row_number}: more cells than header columns")
                continue
            cleaned: dict[str, Any] = {}
            for key, value in row.items():
                if key is None:
                    errors.append(f"row {row_number}: more cells than header columns")
                    break
                cleaned[key] = "" if value is None else value
            if set(cleaned) != header_set:
                errors.append(f"row {row_number}: column count does not match header")
                continue
            records.append(cleaned)
    except csv.Error as exc:
        errors.append(f"invalid CSV: {exc}")
    return records


def _parse_plain(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    paragraphs = [part.strip() for part in stripped.split("\n\n") if part.strip()]
    if len(paragraphs) < 2:
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        if len(lines) >= 2:
            paragraphs = lines
    return [{"text": part} for part in paragraphs]


def parse_and_validate(
    content: bytes,
    filename: str,
    *,
    max_bytes: int,
    max_records: int,
    max_record_chars: int,
) -> ParsedDataset:
    """Parse an uploaded dataset and return records plus a validation report."""
    normalise_filename(filename)
    if len(content) > max_bytes:
        raise TrainingDatasetError(
            f"Dataset is {len(content)} bytes; the limit is {max_bytes} bytes"
        )
    text = _decode(content)
    fmt = SUPPORTED_FORMATS[PurePosixPath(filename).suffix.lower()]
    errors: list[str] = []
    warnings: list[str] = []

    if fmt == "jsonl":
        raw_records = _parse_jsonl(text, max_records, errors)
    elif fmt == "json":
        raw_records = _parse_json(text, max_records, errors)
    elif fmt == "csv":
        raw_records = _parse_csv(text, max_records, errors)
    else:
        raw_records = _parse_plain(text)

    records: list[dict[str, Any]] = []
    schemas: set[str] = set()
    record_errors = 0
    for index, raw in enumerate(raw_records, start=1):
        try:
            record, schema = normalise_record(raw, index)
        except ValueError as exc:
            record_errors += 1
            if len(errors) < MAX_ERROR_ITEMS:
                errors.append(str(exc))
            elif len(errors) == MAX_ERROR_ITEMS:
                errors.append("additional record errors omitted")
            continue
        formatted = format_record(record, "chat")
        if len(formatted) > max_record_chars:
            record_errors += 1
            message = (
                f"record {index}: formatted length {len(formatted)} exceeds "
                f"the limit of {max_record_chars} characters"
            )
            if len(errors) < MAX_ERROR_ITEMS:
                errors.append(message)
            elif len(errors) == MAX_ERROR_ITEMS:
                errors.append("additional record errors omitted")
            continue
        records.append(record)
        schemas.add(schema)

    if not records and not errors:
        errors.append("dataset contains no usable records")

    formatted_records = [format_record(record, "chat") for record in records]
    normalised_keys = [" ".join(item.lower().split()) for item in formatted_records]
    unique_count = len(set(normalised_keys))
    duplicate_count = len(normalised_keys) - unique_count
    lengths = [len(item) for item in formatted_records]
    total_chars = sum(lengths)
    min_chars = min(lengths) if lengths else 0
    max_chars = max(lengths) if lengths else 0
    avg_chars = round(total_chars / len(lengths), 2) if lengths else 0.0

    if duplicate_count:
        warnings.append(
            f"{duplicate_count} duplicate record(s) found; duplicates are kept in the "
            "training split only and never cross into validation"
        )
    if unique_count < 2 and records:
        errors.append("at least 2 unique records are required for a train/validation split")
    if 2 <= unique_count < 5:
        warnings.append(
            f"small dataset ({unique_count} unique records): useful for pipeline checks, "
            "not for judging model quality"
        )
    non_vocab = sum(1 for item in formatted_records for ch in item if ch not in TINY_VOCAB_CHARS)
    if non_vocab:
        warnings.append(
            f"{non_vocab} character(s) outside printable ASCII will be replaced with '?' "
            "by the built-in tiny demonstrator"
        )
    if record_errors and len(errors) >= MAX_ERROR_ITEMS:
        warnings.append(f"{record_errors} record(s) failed validation")

    validation_count = 0
    train_count = unique_count
    if unique_count >= 2:
        validation_count = max(1, math.floor(unique_count * 0.2 + 0.5))
        validation_count = min(validation_count, unique_count - 1)
        train_count = unique_count - validation_count

    validation = DatasetValidation(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        record_count=len(records),
        unique_records=unique_count,
        duplicate_records=duplicate_count,
        total_chars=total_chars,
        min_chars=min_chars,
        avg_chars=avg_chars,
        max_chars=max_chars,
        record_schemas=sorted(schemas),
        estimated_train_records=train_count,
        estimated_validation_records=validation_count,
    )
    return ParsedDataset(format=fmt, records=records, validation=validation)


def _leakage_key(record: dict[str, Any]) -> str:
    text = format_record(record, "chat")
    return " ".join(text.lower().split())


def split_records(
    records: list[dict[str, Any]],
    *,
    seed: int,
    validation_fraction: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Deterministically split unique records without leakage across splits.

    Returns ``(train, validation, duplicates_removed)``. Duplicate records are
    represented once, so the same content can never be in both splits.
    """
    unique: dict[str, dict[str, Any]] = {}
    for record in records:
        key = _leakage_key(record)
        if key and key not in unique:
            unique[key] = record
    duplicates_removed = len(records) - len(unique)
    if len(unique) < 2:
        raise TrainingDatasetError(
            "At least 2 unique records are required for a train/validation split"
        )
    ordered = sorted(
        unique.items(),
        key=lambda item: hashlib.sha256(f"{seed}:{item[0]}".encode()).hexdigest(),
    )
    validation_count = max(1, math.floor(len(ordered) * validation_fraction + 0.5))
    validation_count = min(validation_count, len(ordered) - 1)
    validation = [record for _, record in ordered[:validation_count]]
    train = [record for _, record in ordered[validation_count:]]
    return train, validation, duplicates_removed


__all__ = [
    "ParsedDataset",
    "format_record",
    "normalise_filename",
    "normalise_record",
    "parse_and_validate",
    "split_records",
]
