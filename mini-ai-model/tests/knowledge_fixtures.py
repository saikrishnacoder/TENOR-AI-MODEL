"""Shared helpers for knowledge/RAG tests: sample documents and a real local engine."""

from __future__ import annotations

from pathlib import Path

from mie.knowledge import (
    HashingEmbedder,
    JudgedQuery,
    KnowledgeManager,
    LocalDocumentFileStore,
    SQLiteKnowledgeStore,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "examples" / "knowledge"

SAMPLE_FILES = (
    "backup_policy.txt",
    "mie_overview.md",
    "product_catalog.csv",
    "remote_work_handbook.docx",
    "warranty_policy.pdf",
)

JUDGED_QUERIES: tuple[JudgedQuery, ...] = (
    JudgedQuery(
        query="Where are downloaded model files stored by default?",
        expected_documents=["mie_overview.md"],
    ),
    JudgedQuery(
        query="How often are backups taken?",
        expected_documents=["backup_policy.txt"],
    ),
    JudgedQuery(
        query="What is the price of the Aurora Laptop Dock?",
        expected_documents=["product_catalog.csv"],
    ),
    JudgedQuery(
        query="How many days per week can full-time employees work remotely?",
        expected_documents=["remote_work_handbook.docx"],
    ),
    JudgedQuery(
        query="What is the warranty period for the Industrial Sensor Kit?",
        expected_documents=["warranty_policy.pdf"],
    ),
    JudgedQuery(
        query="What is the population of the planet Mars?",
        expected_documents=[],
    ),
)

EXPECTED_TOP_PASSAGES: dict[str, str] = {
    "Where are downloaded model files stored by default?": "%LOCALAPPDATA%\\MIE\\models",
    "How often are backups taken?": "every six hours",
    "What is the price of the Aurora Laptop Dock?": (
        "product: Aurora Laptop Dock\ncategory: Accessories\nprice_usd: 129"
    ),
    "How many days per week can full-time employees work remotely?": "three days per week",
    "What is the warranty period for the Industrial Sensor Kit?": "36-month warranty",
}


def make_manager(path: Path, *, dimension: int = 384, **overrides) -> KnowledgeManager:
    store = overrides.pop("store", None) or SQLiteKnowledgeStore(path / "knowledge.db")
    embedder = overrides.pop("embedder", None) or HashingEmbedder(dimension)
    files = overrides.pop("files", None) or LocalDocumentFileStore(path / "knowledge_files")
    return KnowledgeManager(store, embedder, files, **overrides)


def ingest_samples(manager: KnowledgeManager, owner_id: str = "alice") -> dict[str, object]:
    results: dict[str, object] = {}
    for filename in SAMPLE_FILES:
        data = (SAMPLES_DIR / filename).read_bytes()
        results[filename] = manager.ingest(owner_id, filename, data)
    return results
