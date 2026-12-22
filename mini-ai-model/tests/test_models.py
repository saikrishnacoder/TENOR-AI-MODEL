"""Model registry, catalog and the download contract (no network in Phase 2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mie.models.catalog import Catalog, CatalogModel, catalogue_records, load_catalog
from mie.models.registry import ModelRegistry


@pytest.fixture()
def registry(tmp_path: Path) -> ModelRegistry:
    store = ModelRegistry(tmp_path / "data" / "mie.db")
    store.initialize()
    return store


class TestLocalFileRegistry:
    def test_scan_registers_model_files(self, registry: ModelRegistry, tmp_path: Path) -> None:
        model_dir = tmp_path / "data" / "models"
        model_dir.mkdir(parents=True)
        (model_dir / "tiny.gguf").write_bytes(b"\x00" * 2048)
        (model_dir / "notes.txt").write_text("not a model")

        seen = registry.sync_from_directory(model_dir)
        assert seen == 1
        records = registry.list_local_files()
        assert records[0].name == "tiny"
        assert records[0].format == "gguf"
        assert records[0].size_bytes == 2048
        assert records[0].status == "discovered"

    def test_vanished_file_marked_missing(self, registry: ModelRegistry, tmp_path: Path) -> None:
        model_dir = tmp_path / "data" / "models"
        model_dir.mkdir(parents=True)
        target = model_dir / "gone.bin"
        target.write_bytes(b"x")
        registry.sync_from_directory(model_dir)
        target.unlink()
        registry.sync_from_directory(model_dir)
        assert registry.list_local_files()[0].status == "missing"

    def test_rescan_keeps_single_row(self, registry: ModelRegistry, tmp_path: Path) -> None:
        model_dir = tmp_path / "data" / "models"
        model_dir.mkdir(parents=True)
        target = model_dir / "same.safetensors"
        target.write_bytes(b"w" * 10)
        registry.sync_from_directory(model_dir)
        target.write_bytes(b"w" * 20)
        registry.sync_from_directory(model_dir)
        records = registry.list_local_files()
        assert len(records) == 1
        assert records[0].size_bytes == 20


class TestCatalogSync:
    def test_catalog_round_trip(self, registry: ModelRegistry) -> None:
        catalog = load_catalog()
        assert registry.sync_catalog(catalogue_records(catalog)) == len(catalog.models)
        rows = registry.catalog()
        assert {row["model_id"] for row in rows} == {model.model_id for model in catalog.models}

    def test_catalog_upsert_updates(self, registry: ModelRegistry) -> None:
        entry = dict(catalogue_records(load_catalog())[0])
        registry.sync_catalog([entry])
        entry["display_name"] = "Renamed"
        registry.sync_catalog([entry])
        rows = registry.catalog()
        assert len(rows) == 1
        assert rows[0]["display_name"] == "Renamed"


class TestInstallations:
    def test_install_lifecycle(self, registry: ModelRegistry, tmp_path: Path) -> None:
        registry.sync_catalog(catalogue_records(load_catalog()))
        model_id = "qwen2.5-1.5b-instruct-q4_k_m"
        weight = tmp_path / "models" / "weights.gguf"
        weight.parent.mkdir()
        weight.write_bytes(b"x" * 1024)

        registry.record_installed(model_id, weight, weight.stat().st_size, verified_at="v1")
        row = registry.installed(model_id)
        assert row is not None
        assert row["status"] == "downloaded"
        assert row["size_bytes"] == 1024

        registry.set_status(model_id, "loading")
        registry.set_status(model_id, "loaded")
        assert registry.installed(model_id)["status"] == "loaded"

        assert registry.remove_installation(model_id) is True
        assert registry.installed(model_id) is None
        assert registry.remove_installation(model_id) is False

    def test_unknown_status_rejected(self, registry: ModelRegistry) -> None:
        registry.sync_catalog(catalogue_records(load_catalog()))
        registry.record_installed("qwen2.5-1.5b-instruct-q4_k_m", Path("x.gguf"), 1)
        with pytest.raises(ValueError, match="unknown installation status"):
            registry.set_status("qwen2.5-1.5b-instruct-q4_k_m", "running")


class TestCatalogModel:
    def test_bundled_catalog_loads(self) -> None:
        catalog = load_catalog()
        assert len(catalog.models) >= 3
        assert catalog.recommended(), "the catalog must nominate a default model"
        for model in catalog.models:
            assert model.licence_spdx
            assert model.licence_url.startswith("https://")
            assert model.source_url.startswith("https://")
            assert model.size_bytes > 0
            assert model.backend in ("llamacpp", "transformers")

    def test_repeated_load_is_cached(self) -> None:
        assert load_catalog() is load_catalog()

    def test_by_id_lookup(self) -> None:
        catalog = load_catalog()
        found = catalog.by_id("qwen2.5-1.5b-instruct-q4_k_m")
        assert found is not None and found.recommended
        assert catalog.by_id("nope") is None

    def test_licence_summary(self) -> None:
        model = load_catalog().models[0]
        assert model.licence_spdx in model.licence_summary()

    def test_invalid_entry_rejected(self) -> None:
        with pytest.raises(ValidationError):
            CatalogModel(
                model_id="bad",
                display_name="Bad",
                family="x",
                params_b=0,
                quantization="Q4_K_M",
                format="gguf",
                size_bytes=1,
                licence_spdx="Apache-2.0",
                licence_url="https://example.com",
                source_url="https://example.com",
                backend="llamacpp",
            )

    def test_custom_catalog_file(self, tmp_path: Path) -> None:
        path = tmp_path / "catalog.json"
        path.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "model_id": "tiny",
                            "display_name": "Tiny",
                            "family": "tiny",
                            "params_b": 0.5,
                            "quantization": "Q4_K_M",
                            "format": "gguf",
                            "size_bytes": 100,
                            "licence_spdx": "MIT",
                            "licence_url": "https://example.com/licence",
                            "source_url": "https://example.com/model",
                            "backend": "llamacpp",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        catalog = load_catalog(path)
        assert catalog.by_id("tiny") is not None
        assert isinstance(catalog, Catalog)
