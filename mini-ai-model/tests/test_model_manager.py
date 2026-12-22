"""Model manager: discovery, availability, downloads, lifecycle and failures."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from mie.config.settings import Settings
from mie.core.exceptions import (
    ModelBusyError,
    ModelDownloadError,
    ModelDownloadUnavailableError,
    ModelIntegrityError,
    ModelLifecycleError,
    ModelNotFoundError,
    ModelStorageError,
)
from mie.models.downloader import Downloader
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelManager
from mie.models.schemas import ModelConfig
from tests.conftest import make_settings
from tests.support import FileServer, catalog_of, fake_hardware, make_model


def _manager(
    tmp_path: Path,
    catalog,
    *,
    vram_mb: int | None = None,
    total_gb: float = 16.0,
    **overrides: object,
) -> ModelManager:
    settings: Settings = make_settings(tmp_path, **overrides)
    return ModelManager(
        settings,
        catalog=catalog,
        downloader=Downloader(timeout=10.0, chunk_bytes=4096),
        hardware_provider=lambda: fake_hardware(total_gb=total_gb, vram_mb=vram_mb),
    )


@pytest.fixture()
def payload() -> bytes:
    return bytes(range(256)) * 48  # 12 KiB


@pytest.fixture()
def tiny_catalog(file_server: FileServer, payload: bytes):
    model, payload = make_model(payload=payload, base_url=file_server.base_url)  # type: ignore[attr-defined]
    file_server.payloads[f"/{model.model_id}.gguf"] = payload
    return catalog_of(model), model


def _serve(file_server: FileServer, model, payload: bytes) -> None:
    file_server.payloads[f"/{model.model_id}.gguf"] = payload


def test_catalog_listing_reports_states_and_licences(
    tmp_path: Path, payload: bytes, tiny_catalog
) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)

    listing = manager.list_models()

    assert listing.count == 1
    summary = listing.models[0]
    assert summary.state == ModelState.NOT_INSTALLED.value
    assert summary.installed is False
    assert summary.licence_spdx == "MIT"
    assert summary.download_available is True
    assert summary.percent == 0.0
    assert listing.loaded_model is None
    assert manager.state(model.model_id) is ModelState.NOT_INSTALLED


def test_download_then_load_unload_verify_uninstall(
    tmp_path: Path, payload: bytes, tiny_catalog
) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)

    progress = manager.download(model.model_id)
    assert progress.state == ModelState.INSTALLED.value
    assert progress.percent == 100.0

    target = manager.model_dir / model.model_id / f"{model.model_id}.gguf"
    assert target.read_bytes() == payload
    installed = manager.registry.installed(model.model_id)
    assert installed["size_bytes"] == len(payload)
    assert installed["version"] == "1.0"
    assert installed["sha256"]

    detail = manager.describe(model.model_id)
    assert detail.state == ModelState.INSTALLED.value
    assert detail.availability.can_run is True
    assert detail.availability.can_download is True
    assert detail.files[0].sha256 == hashlib.sha256(payload).hexdigest()

    verified = manager.verify(model.model_id)
    assert verified.matched is True
    assert verified.state == ModelState.INSTALLED.value
    assert verified.sha256 == installed["sha256"]

    load = manager.load(model.model_id)
    assert load.state == ModelState.READY.value
    assert load.loaded is True
    assert load.weights_in_memory is False
    assert manager.list_models().loaded_model == model.model_id

    reloaded = _manager(tmp_path, catalog)
    assert reloaded.state(model.model_id) is ModelState.READY

    unloaded = manager.unload(model.model_id)
    assert unloaded.state == ModelState.INSTALLED.value
    assert manager.loaded_model is None

    storage = manager.storage()
    assert storage.total_bytes == len(payload)
    assert storage.models[0].size_bytes == len(payload)
    assert storage.quota_gb is None

    discovery = manager.discover()
    assert discovery.found == 1
    assert discovery.tracked == 1
    assert discovery.untracked == 0
    assert discovery.missing == []

    removed = manager.uninstall(model.model_id)
    assert removed.removed_bytes == len(payload)
    assert not target.exists()
    assert manager.state(model.model_id) is ModelState.NOT_INSTALLED
    assert manager.registry.installed(model.model_id) is None


def test_download_without_verified_source_is_refused(tmp_path: Path, payload: bytes) -> None:
    model, _ = make_model(payload=payload, url=None)
    manager = _manager(tmp_path, catalog_of(model))

    assert manager.summary(model.model_id).download_available is False
    availability = manager.availability(model.model_id)
    assert availability.can_download is False
    assert availability.checks[0].name == "source"

    with pytest.raises(ModelDownloadUnavailableError):
        manager.download(model.model_id)
    assert manager.state(model.model_id) is ModelState.NOT_INSTALLED


def test_http_failure_lands_in_error_with_message(
    tmp_path: Path, payload: bytes, file_server: FileServer
) -> None:
    model, _ = make_model(
        payload=payload,
        url=f"{file_server.base_url}/does-not-exist.gguf",  # type: ignore[attr-defined]
    )
    manager = _manager(tmp_path, catalog_of(model))

    with pytest.raises(ModelDownloadError):
        manager.download(model.model_id)

    state = manager.state(model.model_id)
    assert state is ModelState.ERROR
    progress = manager.download_status(model.model_id)
    assert progress.error and "404" in progress.error
    assert "404" in manager.lifecycle.row(model.model_id)["detail"]


def test_checksum_mismatch_marks_error_and_writes_nothing(
    tmp_path: Path, payload: bytes, file_server: FileServer
) -> None:
    model, _ = make_model(payload=payload, sha256="f" * 64, base_url=file_server.base_url)  # type: ignore[attr-defined]
    _serve(file_server, model, payload)
    manager = _manager(tmp_path, catalog_of(model))

    with pytest.raises(ModelIntegrityError):
        manager.download(model.model_id)

    assert manager.state(model.model_id) is ModelState.ERROR
    assert not list((manager.model_dir / model.model_id).glob("*.gguf"))


def test_cancel_download_returns_to_not_installed(tmp_path: Path, file_server: FileServer) -> None:
    payload = bytes(range(256)) * 4096  # 1 MiB
    model, _ = make_model(payload=payload, base_url=file_server.base_url)  # type: ignore[attr-defined]
    _serve(file_server, model, payload)
    manager = _manager(tmp_path, catalog_of(model))
    cancel = threading.Event()
    cancel.set()

    from mie.core.exceptions import ModelDownloadCancelledError

    with pytest.raises(ModelDownloadCancelledError):
        manager.download(model.model_id, cancel=cancel)

    assert manager.state(model.model_id) is ModelState.NOT_INSTALLED
    assert manager.lifecycle.row(model.model_id)["detail"].startswith("download cancelled")


def test_background_download_progress_and_completion(
    tmp_path: Path, payload: bytes, tiny_catalog
) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)

    started = manager.start_download(model.model_id)
    assert started.state in ("downloading", "installed")

    deadline = time.monotonic() + 20
    state = started.state
    while time.monotonic() < deadline:
        progress = manager.download_status(model.model_id)
        state = progress.state
        if state in ("installed", "error"):
            break
        time.sleep(0.05)

    assert state == "installed"
    assert manager.download_status(model.model_id).percent == 100.0


def test_load_rules_and_busy_model(tmp_path: Path, payload: bytes, file_server: FileServer) -> None:
    first, payload = make_model(
        model_id="first",
        payload=payload,
        base_url=file_server.base_url,  # type: ignore[attr-defined]
    )
    second, second_payload = make_model(
        model_id="second",
        payload=b"second-model",
        base_url=file_server.base_url,  # type: ignore[attr-defined]
    )
    _serve(file_server, first, payload)
    _serve(file_server, second, second_payload)
    manager = _manager(tmp_path, catalog_of(first, second))

    with pytest.raises(ModelLifecycleError):
        manager.load(first.model_id)

    manager.download(first.model_id)
    manager.download(second.model_id)
    manager.load(first.model_id)

    with pytest.raises(ModelBusyError):
        manager.load(second.model_id)
    with pytest.raises(ModelLifecycleError):
        manager.unload(second.model_id)
    with pytest.raises(ModelBusyError):
        manager.uninstall(first.model_id)

    manager.unload(first.model_id)
    manager.load(second.model_id)


def test_load_detects_a_missing_file(tmp_path: Path, payload: bytes, tiny_catalog) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)
    manager.download(model.model_id)
    (manager.model_dir / model.model_id / f"{model.model_id}.gguf").unlink()

    with pytest.raises(ModelIntegrityError):
        manager.load(model.model_id)
    assert manager.state(model.model_id) is ModelState.ERROR


def test_verify_detects_corruption(tmp_path: Path, payload: bytes, tiny_catalog) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)
    manager.download(model.model_id)
    target = manager.model_dir / model.model_id / f"{model.model_id}.gguf"
    corrupted = bytearray(target.read_bytes())
    corrupted[0] ^= 0xFF
    target.write_bytes(bytes(corrupted))

    result = manager.verify(model.model_id)

    assert result.matched is False
    assert result.state == ModelState.ERROR.value
    assert manager.state(model.model_id) is ModelState.ERROR

    # A healthy file recovers the error state.
    target.write_bytes(payload)
    recovered = manager.verify(model.model_id)
    assert recovered.matched is True
    assert recovered.state == ModelState.INSTALLED.value


def test_verify_without_upstream_checksum_records_digest(
    tmp_path: Path, payload: bytes, file_server: FileServer
) -> None:
    model, _ = make_model(payload=payload, sha256=None, base_url=file_server.base_url)  # type: ignore[attr-defined]
    _serve(file_server, model, payload)
    manager = _manager(tmp_path, catalog_of(model))
    manager.download(model.model_id)

    result = manager.verify(model.model_id)

    assert result.matched is None
    assert "observed digest" in result.detail
    assert result.sha256 == manager.registry.installed(model.model_id)["sha256"]


def test_config_defaults_validation_and_persistence(
    tmp_path: Path, payload: bytes, tiny_catalog
) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)

    defaults = manager.get_config(model.model_id)
    assert defaults.context_length == 2048
    assert 1 <= defaults.threads <= 8

    saved = manager.set_config(
        model.model_id, ModelConfig(context_length=1024, threads=2, temperature=0.2)
    )
    assert saved.context_length == 1024
    assert manager.get_config(model.model_id).temperature == 0.2

    with pytest.raises(ModelLifecycleError):
        manager.set_config(model.model_id, ModelConfig(context_length=4096))
    with pytest.raises(ValidationError):
        ModelConfig(temperature=3.0)

    assert manager.get_config(model.model_id).threads == 2


def test_unknown_model_is_a_404_style_error(tmp_path: Path, payload: bytes) -> None:
    model, _ = make_model(payload=payload)
    manager = _manager(tmp_path, catalog_of(model))
    with pytest.raises(ModelNotFoundError):
        manager.describe("missing")
    assert manager.describe(model.model_id).state == ModelState.NOT_INSTALLED.value


def test_storage_quota_blocks_downloads(tmp_path: Path, payload: bytes, tiny_catalog) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog, storage_quota_gb=0.000001)

    availability = manager.availability(model.model_id)
    disk = next(check for check in availability.checks if check.name == "disk")
    assert disk.ok is False
    assert "quota" in disk.detail

    with pytest.raises(ModelStorageError):
        manager.download(model.model_id)


def test_ram_and_vram_checks(tmp_path: Path, payload: bytes) -> None:
    model, _ = make_model(payload=payload, min_ram_gb=32.0, min_vram_mb=8192)
    manager = _manager(tmp_path, catalog_of(model), vram_mb=4096, total_gb=16.0)

    availability = manager.availability(model.model_id)
    checks = {check.name: check for check in availability.checks}
    assert checks["ram"].ok is False
    assert checks["vram"].ok is False
    assert availability.can_run is False

    cpu_only = _manager(tmp_path, catalog_of(model), total_gb=64.0)
    checks = {check.name: check for check in cpu_only.availability(model.model_id).checks}
    assert checks["vram"].ok is True
    assert "CPU path" in checks["vram"].detail


def test_interrupted_download_is_reported_after_restart(
    tmp_path: Path, payload: bytes, tiny_catalog
) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)
    manager.lifecycle.transition(
        model.model_id, ModelState.DOWNLOADING, downloaded=100, total=len(payload)
    )

    restarted = _manager(tmp_path, catalog)

    assert restarted.state(model.model_id) is ModelState.ERROR
    assert "interrupted" in restarted.download_status(model.model_id).error


def test_update_available_when_catalog_version_changes(
    tmp_path: Path, payload: bytes, tiny_catalog
) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)
    manager.download(model.model_id)

    upgraded_model, _ = make_model(
        payload=payload, base_url=None, url="https://example.invalid/new.gguf", version="2.0"
    )
    upgraded = _manager(tmp_path, catalog_of(upgraded_model))

    summary = upgraded.summary(model.model_id)
    assert summary.installed_version == "1.0"
    assert summary.version == "2.0"
    assert summary.update_available is True


def test_discovery_lists_untracked_files(tmp_path: Path, payload: bytes, tiny_catalog) -> None:
    catalog, model = tiny_catalog
    manager = _manager(tmp_path, catalog)
    stray_dir = manager.model_dir / "manual-model"
    stray_dir.mkdir(parents=True)
    (stray_dir / "manual.gguf").write_bytes(b"hand-placed")

    report = manager.discover()

    assert report.found == 1
    assert report.untracked == 1
    assert report.files[0].model_id is None
    assert manager.storage().untracked_bytes == len(b"hand-placed")
