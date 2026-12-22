"""Downloader: resume, progress, cancellation, size and checksum integrity."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import pytest

from mie.core.exceptions import (
    ModelDownloadCancelledError,
    ModelDownloadError,
    ModelIntegrityError,
)
from mie.models.downloader import Downloader, part_path, sha256_file
from tests.support import FileServer


def _write_payload(server: FileServer, name: str, size: int) -> bytes:
    payload = bytes(range(256)) * (size // 256) + b"x" * (size % 256)
    server.payloads[f"/{name}"] = payload
    return payload


def test_download_verifies_and_reports_progress(file_server: FileServer, tmp_path: Path) -> None:
    payload = _write_payload(file_server, "tiny.gguf", 65536)
    digest = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "models" / "tiny" / "tiny.gguf"
    seen: list[tuple[int, int]] = []

    result = Downloader(chunk_bytes=8192).download(
        url=f"{file_server.base_url}/tiny.gguf",  # type: ignore[attr-defined]
        target=target,
        expected_size=len(payload),
        expected_sha256=digest,
        progress=lambda done, total: seen.append((done, total)),
    )

    assert target.read_bytes() == payload
    assert result.size_bytes == len(payload)
    assert result.sha256 == digest
    assert not part_path(target).exists()
    assert seen and seen[-1] == (len(payload), len(payload))
    assert [done for done, _ in seen] == sorted(done for done, _ in seen)


def test_checksum_mismatch_removes_the_download(file_server: FileServer, tmp_path: Path) -> None:
    payload = _write_payload(file_server, "tiny.gguf", 4096)
    target = tmp_path / "tiny.gguf"

    with pytest.raises(ModelIntegrityError) as excinfo:
        Downloader(chunk_bytes=1024).download(
            url=f"{file_server.base_url}/tiny.gguf",  # type: ignore[attr-defined]
            target=target,
            expected_size=len(payload),
            expected_sha256="0" * 64,
        )

    assert excinfo.value.code == "model_integrity_error"
    assert not target.exists()
    assert not part_path(target).exists()


def test_short_transfer_is_an_error(file_server: FileServer, tmp_path: Path) -> None:
    _write_payload(file_server, "tiny.gguf", 2048)
    target = tmp_path / "tiny.gguf"

    with pytest.raises(ModelDownloadError) as excinfo:
        Downloader(chunk_bytes=1024).download(
            url=f"{file_server.base_url}/tiny.gguf",  # type: ignore[attr-defined]
            target=target,
            expected_size=4096,
        )

    assert "incomplete download" in excinfo.value.message
    assert not target.exists()


def test_http_error_is_wrapped(file_server: FileServer, tmp_path: Path) -> None:
    with pytest.raises(ModelDownloadError) as excinfo:
        Downloader().download(
            url=f"{file_server.base_url}/missing.gguf",  # type: ignore[attr-defined]
            target=tmp_path / "missing.gguf",
        )
    assert excinfo.value.details["status"] == 404


def test_cancel_keeps_partial_file_then_resume_finishes(
    file_server: FileServer, tmp_path: Path
) -> None:
    payload = _write_payload(file_server, "big.gguf", 262144)
    digest = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "big.gguf"
    cancel = threading.Event()

    def cancel_after_first_chunk(done: int, total: int) -> None:
        if done >= 16384:
            cancel.set()

    with pytest.raises(ModelDownloadCancelledError):
        Downloader(chunk_bytes=4096).download(
            url=f"{file_server.base_url}/big.gguf",  # type: ignore[attr-defined]
            target=target,
            expected_size=len(payload),
            expected_sha256=digest,
            progress=cancel_after_first_chunk,
            cancel=cancel,
        )

    partial = part_path(target)
    assert partial.is_file()
    partial_size = partial.stat().st_size
    assert 0 < partial_size < len(payload)
    assert not target.exists()

    result = Downloader(chunk_bytes=4096).download(
        url=f"{file_server.base_url}/big.gguf",  # type: ignore[attr-defined]
        target=target,
        expected_size=len(payload),
        expected_sha256=digest,
    )

    assert result.resumed_from == partial_size
    assert file_server.ranges, "resume must send a Range header"
    assert target.read_bytes() == payload
    assert sha256_file(target) == digest
