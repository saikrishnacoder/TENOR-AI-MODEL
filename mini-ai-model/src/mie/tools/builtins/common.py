"""Shared helpers for built-in tools: sandboxed path resolution and text guards."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath

from mie.core.exceptions import ToolValidationError
from mie.tools.registry import ToolContext

MAX_PATH_LENGTH = 1024

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]")
_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def resolve_in_approved_dirs(
    ctx: ToolContext,
    raw_path: str,
    *,
    must_be_file: bool = False,
) -> tuple[Path, Path, str]:
    """Resolve a caller-supplied relative path inside the approved directories.

    Returns ``(root, resolved_path, display_path)`` where ``display_path`` is the
    path relative to its root in POSIX form, so host absolute paths never leak
    into tool output or audit rows. Rejects absolute paths, drive letters, UNC
    paths, NUL bytes, Windows device names, alternate data streams and any
    ``..`` segment. Symlinks are resolved and must still land inside the root.
    """
    if not isinstance(raw_path, str):
        raise ToolValidationError("path must be a string")
    raw = raw_path
    if not raw.strip():
        raise ToolValidationError("path must not be empty")
    if raw != raw.strip():
        raise ToolValidationError("path must not start or end with whitespace")
    if len(raw) > MAX_PATH_LENGTH:
        raise ToolValidationError("path is too long")
    if "\x00" in raw:
        raise ToolValidationError("path must not contain NUL bytes")
    normalised = raw.replace("\\", "/")
    if normalised.startswith("/"):
        raise ToolValidationError("absolute paths are not allowed")
    windows = PureWindowsPath(raw)
    if windows.drive or windows.root or pure_posix_is_absolute(normalised):
        raise ToolValidationError("absolute paths and drive letters are not allowed")
    parts = [part for part in normalised.split("/") if part not in ("", ".")]
    if not parts:
        raise ToolValidationError("path must name a file or directory")
    for part in parts:
        if part == "..":
            raise ToolValidationError("path traversal is not allowed")
        if ":" in part:
            raise ToolValidationError("path must not contain ':'")
        if part.rstrip(". ") != part:
            raise ToolValidationError("path segments must not end with a dot or space")
        if part.split(".", 1)[0].upper() in _RESERVED_NAMES:
            raise ToolValidationError("reserved device names are not allowed")

    roots = list(ctx.allowed_dirs)
    if not roots:
        raise ToolValidationError("no approved directories are configured")
    for root in roots:
        ctx.raise_if_cancelled()
        root_real = root.resolve()
        candidate = root_real.joinpath(*parts)
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ToolValidationError("path is not accessible") from exc
        if not _is_within(resolved, root_real):
            raise ToolValidationError("path escapes the approved directories")
        if must_be_file and resolved.is_dir():
            raise ToolValidationError("path must name a file, not a directory")
        display = resolved.relative_to(root_real).as_posix()
        return root_real, resolved, display
    raise ToolValidationError("path is not inside an approved directory or does not exist")


def pure_posix_is_absolute(path: str) -> bool:
    return PurePosixPath(path).is_absolute()


def _is_within(child: Path, root: Path) -> bool:
    try:
        child.relative_to(root)
    except ValueError:
        return False
    return True


def sanitise_untrusted_text(text: str) -> str:
    """Remove ANSI escape sequences and control characters from untrusted text."""
    without_ansi = _ANSI_ESCAPE.sub("", text)
    return "".join(
        ch
        if ch in "\n\t" or (ord(ch) >= 32 and ord(ch) != 127 and not 128 <= ord(ch) <= 159)
        else " "
        for ch in without_ansi
    )
