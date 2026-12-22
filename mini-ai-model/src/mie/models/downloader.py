"""Model file downloader: resumable HTTP transfer with integrity verification.

Only files named by the catalog are fetched, and only when an operator asks.
A partial transfer is kept as ``<name>.part`` so a retry resumes instead of
starting over; the file is renamed into place only after its size and (when the
catalog publishes one) its SHA-256 match.
"""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from mie import __version__
from mie.core.exceptions import (
    ModelDownloadCancelledError,
    ModelDownloadError,
    ModelIntegrityError,
)

ProgressCallback = Callable[[int, int], None]

USER_AGENT = f"MIE/{__version__} (+local)"


@dataclass(frozen=True)
class DownloadResult:
    path: Path
    size_bytes: int
    sha256: str
    resumed_from: int
    url: str


def sha256_file(path: Path, *, chunk_bytes: int = 1_048_576) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def part_path(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def validate_download_url(url: str) -> str:
    """Allow only absolute http(s) URLs; reject file://, data: and other schemes."""
    try:
        parsed = urllib.parse.urlsplit(url)
        parsed.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError as exc:
        raise ModelDownloadError("download URL is malformed", url=url) from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ModelDownloadError("download URL must be an absolute http(s) URL", url=url)
    return url


class Downloader:
    """Fetch one model file, resuming a partial ``.part`` when present."""

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        chunk_bytes: int = 1_048_576,
        opener: Callable[..., object] | None = None,
    ) -> None:
        self.timeout = timeout
        self.chunk_bytes = chunk_bytes
        self._opener = opener or urllib.request.urlopen

    def download(
        self,
        *,
        url: str,
        target: Path,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
        resume: bool = True,
    ) -> DownloadResult:
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        safe_url = validate_download_url(url)
        part = part_path(target)
        cancel = cancel or threading.Event()

        start = 0
        if resume and part.is_file():
            start = part.stat().st_size
        if expected_size is not None and start > expected_size:
            start = 0
        if start and expected_size is not None and start == expected_size:
            return self._finish(part, target, url, start, expected_sha256, progress, cancel)

        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        request = urllib.request.Request(safe_url, headers=headers)

        try:
            response = self._opener(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and start:
                # The server says the .part already covers the whole file.
                return self._finish(part, target, url, start, expected_sha256, progress, cancel)
            raise ModelDownloadError(
                f"download failed with HTTP {exc.code}", url=url, status=exc.code
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ModelDownloadError(f"download failed: {exc}", url=url) from exc

        status = getattr(response, "status", 200)
        if status == 416:
            response.close()
            return self._finish(part, target, url, start, expected_sha256, progress, cancel)
        if not 200 <= status < 300:
            response.close()
            raise ModelDownloadError(f"download failed with HTTP {status}", url=url, status=status)
        # 206 means the server honoured the Range request. Any other success
        # status carries the whole entity, so a partial file is replaced.
        if status != 206:
            start = 0

        content_length = response.headers.get("Content-Length")
        total = expected_size
        if total is None and content_length is not None:
            total = start + int(content_length)
        total = total or 0

        written = start
        mode = "ab" if start else "wb"
        try:
            with part.open(mode) as handle:
                while True:
                    if cancel.is_set():
                        raise ModelDownloadCancelledError(
                            "download cancelled", url=url, bytes_downloaded=written
                        )
                    try:
                        chunk = response.read(self.chunk_bytes)
                    except OSError as exc:
                        raise ModelDownloadError(
                            f"download interrupted: {exc}", url=url, bytes_downloaded=written
                        ) from exc
                    if not chunk:
                        break
                    handle.write(chunk)
                    written += len(chunk)
                    if progress is not None:
                        progress(written, total)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            response.close()

        if progress is not None and total:
            progress(written, total)
        return self._finish(part, target, url, start, expected_sha256, progress, cancel, total)

    # -- helpers ---------------------------------------------------------
    def _finish(
        self,
        part: Path,
        target: Path,
        url: str,
        resumed_from: int,
        expected_sha256: str | None,
        progress: ProgressCallback | None,
        cancel: threading.Event,
        expected_size: int | None = None,
    ) -> DownloadResult:
        if cancel.is_set():
            raise ModelDownloadCancelledError("download cancelled", url=url)
        if not part.is_file():
            raise ModelDownloadError("no downloaded file to verify", url=url)
        actual_size = part.stat().st_size
        if expected_size is not None and actual_size < expected_size:
            raise ModelDownloadError(
                f"incomplete download: {actual_size} of {expected_size} bytes",
                url=url,
                expected_bytes=expected_size,
                actual_bytes=actual_size,
            )
        digest = sha256_file(part)
        if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
            part.unlink(missing_ok=True)
            raise ModelIntegrityError(
                "SHA-256 does not match the catalog entry",
                url=url,
                expected_sha256=expected_sha256,
                actual_sha256=digest,
            )
        os.replace(part, target)
        return DownloadResult(
            path=target,
            size_bytes=actual_size,
            sha256=digest,
            resumed_from=resumed_from,
            url=url,
        )
