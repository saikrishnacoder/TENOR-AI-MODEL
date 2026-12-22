"""Path helpers that behave correctly on Windows.

Model files are untrusted input: every path that comes from configuration,
catalogues or requests is resolved and checked against its allowed root before
it is opened.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from mie.core.exceptions import PathSecurityError

HASH_CHUNK_SIZE = 1024 * 1024


def ensure_directory(path: Path) -> Path:
    """Create ``path`` (and parents) if missing and return it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalise(path: Path | str) -> str:
    """Case-normalised absolute path, comparable on Windows and POSIX."""
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
    return os.path.normcase(resolved)


def is_within(path: Path | str, root: Path | str) -> bool:
    """True when ``path`` is ``root`` or lives underneath it.

    Symlinks and ``..`` segments are resolved first, so an escape through a link
    is still rejected.
    """
    candidate = normalise(path)
    boundary = normalise(root)
    return candidate == boundary or candidate.startswith(boundary + os.sep)


def safe_join(root: Path | str, *parts: str) -> Path:
    """Join ``parts`` under ``root``, refusing any escape from it."""
    joined = Path(os.path.abspath(os.path.join(str(root), *parts)))
    if not is_within(joined, root):
        raise PathSecurityError(
            "Path escapes the allowed directory", path=str(joined), root=str(root)
        )
    return joined


def humanize_bytes(size: int | float) -> str:
    """Format a byte count with binary units (``1.0 GB``)."""
    value = float(size)
    if value < 0:
        raise ValueError("size must not be negative")
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def file_sha256(path: Path, chunk_size: int = HASH_CHUNK_SIZE) -> str:
    """Stream a file through SHA-256 and return the lowercase hex digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_to_root(path: Path, root: Path) -> str:
    """Return ``path`` relative to ``root``, or raise when it escapes."""
    if not is_within(path, root):
        raise PathSecurityError(
            "Path escapes the allowed directory", path=str(path), root=str(root)
        )
    return str(Path(os.path.abspath(path)).relative_to(os.path.abspath(root)))
