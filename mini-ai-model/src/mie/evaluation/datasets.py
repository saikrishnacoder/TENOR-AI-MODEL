"""Built-in evaluation datasets and corpus resolution.

Datasets are versioned JSON files shipped with MIE; their SHA-256 is computed
over canonical JSON so runs can be tied to exact dataset contents. Custom
datasets are stored per owner in SQLite by the evaluation store.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mie.core.exceptions import EvaluationDatasetError
from mie.evaluation.schemas import (
    CATEGORIES,
    DatasetSummary,
    EvaluationDataset,
)

RESOURCES_DIR = Path(__file__).resolve().parents[1] / "resources" / "evaluation"
BUILTIN_DATASETS_DIR = RESOURCES_DIR / "datasets"
CORPUS_DIR = RESOURCES_DIR / "corpus"


def canonical_dataset_sha256(dataset: EvaluationDataset) -> str:
    payload = {
        "dataset_id": dataset.dataset_id,
        "name": dataset.name,
        "version": dataset.version,
        "description": dataset.description,
        "licence": dataset.licence,
        "source": dataset.source,
        "corpus_files": dataset.corpus_files,
        "items": [item.model_dump(mode="json") for item in dataset.items],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def dataset_summary(dataset: EvaluationDataset) -> DatasetSummary:
    categories: list[str] = []
    for item in dataset.items:
        if item.category not in categories:
            categories.append(item.category)
    return DatasetSummary(
        dataset_id=dataset.dataset_id,
        name=dataset.name,
        version=dataset.version,
        description=dataset.description,
        licence=dataset.licence,
        source=dataset.source,
        category=categories[0] if len(categories) == 1 else "mixed",
        item_count=len(dataset.items),
        categories=categories,
        sha256=dataset.sha256 or canonical_dataset_sha256(dataset),
        builtin=dataset.builtin,
        owner_id=dataset.owner_id,
    )


def load_builtin_datasets() -> dict[str, EvaluationDataset]:
    datasets: dict[str, EvaluationDataset] = {}
    if not BUILTIN_DATASETS_DIR.is_dir():
        return datasets
    for path in sorted(BUILTIN_DATASETS_DIR.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            dataset = EvaluationDataset.model_validate(raw)
        except Exception as exc:  # noqa: BLE001 - shipped data must fail loudly
            raise EvaluationDatasetError(f"Built-in dataset {path.name} is invalid: {exc}") from exc
        dataset.builtin = True
        dataset.owner_id = None
        dataset.sha256 = canonical_dataset_sha256(dataset)
        if dataset.dataset_id in datasets:
            raise EvaluationDatasetError(f"Duplicate built-in dataset id: {dataset.dataset_id}")
        for item in dataset.items:
            if item.category not in CATEGORIES:
                raise EvaluationDatasetError(
                    f"Dataset {dataset.dataset_id} uses unsupported category {item.category}"
                )
        datasets[dataset.dataset_id] = dataset
    return datasets


def resolve_corpus_files(dataset: EvaluationDataset) -> list[Path]:
    """Resolve a built-in dataset's corpus files, rejecting path traversal."""
    paths: list[Path] = []
    for filename in dataset.corpus_files:
        candidate = (CORPUS_DIR / filename).resolve()
        try:
            candidate.relative_to(CORPUS_DIR.resolve())
        except ValueError as exc:
            raise EvaluationDatasetError(
                f"Corpus path escapes corpus directory: {filename}"
            ) from exc
        if not candidate.is_file():
            raise EvaluationDatasetError(f"Evaluation corpus file is missing: {filename}")
        paths.append(candidate)
    return paths
