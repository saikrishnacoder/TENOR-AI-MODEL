"""Production checkpoints reviewed for the Mini service, independent of local catalogs."""

from __future__ import annotations

from mie.core.exceptions import LicenceNotAcceptedError
from mie.models.catalog import CatalogModel

# Pin the actual model bytes. A renamed local checkpoint or edited catalog
# must never gain approval solely by claiming the name or licence of a model.
REVIEWED_MODELS = {
    "qwen2.5-1.5b-instruct-q4_k_m": (
        "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    ),
    "qwen2.5-0.5b-instruct-q4_k_m": (
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    ),
}


def require_reviewed_model(entry: CatalogModel) -> None:
    source, digest = REVIEWED_MODELS.get(entry.model_id, ("", ""))
    filename = f"{entry.model_id}.gguf"
    if not (
        source
        and entry.source_url == source
        and entry.licence_spdx == "Apache-2.0"
        and entry.licence_url == f"{source}/blob/main/LICENSE"
        and len(entry.files) == 1
        and entry.files[0].name == filename
        and entry.files[0].url == f"{source}/resolve/main/{filename}"
        and entry.files[0].sha256 == digest
    ):
        raise LicenceNotAcceptedError(
            "This checkpoint is outside the reviewed release catalog.", model_id=entry.model_id
        )
