"""Bundled model catalog with licence, source and file metadata.

The catalog describes models; it never triggers a download and contains no
weights. Each entry lists the exact files a download would fetch, with the size
and SHA-256 published by the model repository where one is available. Entries
without a verified file source (``files`` empty) can be inspected but not
downloaded; the model manager refuses them instead of guessing a URL.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

CATALOG_RESOURCE = Path(__file__).resolve().parents[1] / "resources" / "catalog" / "models.json"

SHA256_PATTERN = r"^[0-9a-f]{64}$"


class CatalogFile(BaseModel):
    """One downloadable file belonging to a catalog model.

    ``url`` is None for entries whose upstream repository publishes no verified
    artefact; such an entry is described but never downloaded.
    """

    name: str = Field(min_length=1)
    url: str | None = None
    size_bytes: int = Field(gt=0)
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


class CatalogModel(BaseModel):
    model_id: str
    display_name: str
    family: str
    params_b: float = Field(gt=0)
    quantization: str
    format: str
    size_bytes: int = Field(gt=0)
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    licence_spdx: str
    licence_url: str
    source_url: str
    min_ram_gb: float = Field(default=0, ge=0)
    min_vram_mb: int = Field(default=0, ge=0)
    backend: str
    context_length: int = Field(default=4096, gt=0)
    recommended: bool = False
    notes: str | None = None
    version: str = Field(default="main", min_length=1)
    files: list[CatalogFile] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_files(self) -> CatalogModel:
        names = [file.name for file in self.files]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.model_id}: duplicate file names in catalog entry")
        if self.files:
            total = sum(file.size_bytes for file in self.files)
            if total != self.size_bytes:
                raise ValueError(
                    f"{self.model_id}: size_bytes {self.size_bytes} does not match "
                    f"the sum of its files ({total})"
                )
            for file in self.files:
                if file.url is not None and not file.url.startswith(("https://", "http://")):
                    raise ValueError(f"{self.model_id}: file URL must be http(s)")
        return self

    def licence_summary(self) -> str:
        return f"{self.licence_spdx} ({self.licence_url})"

    @property
    def download_available(self) -> bool:
        """True when every file has a URL the downloader may fetch."""
        return bool(self.files) and all(file.url for file in self.files)


class Catalog(BaseModel):
    models: list[CatalogModel] = Field(default_factory=list)

    def by_id(self, model_id: str) -> CatalogModel | None:
        return next((model for model in self.models if model.model_id == model_id), None)

    def recommended(self) -> list[CatalogModel]:
        return [model for model in self.models if model.recommended]


@lru_cache
def load_catalog(path: Path | None = None) -> Catalog:
    """Load and validate the bundled catalog (or a custom file)."""
    catalog_path = Path(path) if path is not None else CATALOG_RESOURCE
    raw: dict[str, Any] = json.loads(catalog_path.read_text(encoding="utf-8"))
    return Catalog.model_validate(raw)


def catalogue_records(catalog: Catalog) -> list[dict[str, Any]]:
    """Flatten catalog entries into rows for ``ModelRegistry.sync_catalog``."""
    return [
        {
            "model_id": model.model_id,
            "display_name": model.display_name,
            "family": model.family,
            "params_b": model.params_b,
            "quantization": model.quantization,
            "format": model.format,
            "size_bytes": model.size_bytes,
            "sha256": model.sha256,
            "licence_spdx": model.licence_spdx,
            "licence_url": model.licence_url,
            "source_url": model.source_url,
            "min_ram_gb": model.min_ram_gb,
            "min_vram_mb": model.min_vram_mb,
            "backend": model.backend,
            "context_length": model.context_length,
            "version": model.version,
            "files_json": json.dumps(
                [file.model_dump() for file in model.files], separators=(",", ":")
            ),
        }
        for model in catalog.models
    ]


BackendName = Literal["llamacpp", "transformers"]
