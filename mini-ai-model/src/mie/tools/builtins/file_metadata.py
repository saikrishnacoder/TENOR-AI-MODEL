"""File metadata reader, restricted to explicitly approved directories."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from pydantic import Field

from mie.core.exceptions import ToolExecutionError
from mie.tools.builtins.common import resolve_in_approved_dirs
from mie.tools.registry import ToolContext, make_tool
from mie.tools.schemas import ToolInput, ToolOutput

MAX_CHECKSUM_BYTES = 50 * 1024 * 1024
_CHUNK = 64 * 1024


class FileMetadataInput(ToolInput):
    path: str = Field(min_length=1, max_length=1024)
    include_checksum: bool = False


class FileMetadataOutput(ToolOutput):
    path: str
    name: str
    extension: str
    is_dir: bool
    size_bytes: int = Field(ge=0)
    modified_at: str
    created_at: str | None = None
    checksum_sha256: str | None = None
    checksum_note: str | None = None


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def _handle(args: FileMetadataInput, ctx: ToolContext) -> FileMetadataOutput:
    _root, resolved, display = resolve_in_approved_dirs(ctx, args.path)
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise ToolExecutionError("File metadata could not be read") from exc
    checksum: str | None = None
    note: str | None = None
    if args.include_checksum:
        if resolved.is_dir():
            note = "checksum skipped: path is a directory"
        elif stat.st_size > MAX_CHECKSUM_BYTES:
            note = "checksum skipped: file exceeds the checksum size limit"
        else:
            hasher = hashlib.sha256()
            try:
                with resolved.open("rb") as handle:
                    while True:
                        ctx.raise_if_cancelled()
                        chunk = handle.read(_CHUNK)
                        if not chunk:
                            break
                        hasher.update(chunk)
            except OSError as exc:
                raise ToolExecutionError("File checksum could not be computed") from exc
            checksum = hasher.hexdigest()
    return FileMetadataOutput(
        path=display,
        name=resolved.name,
        extension=resolved.suffix.lower(),
        is_dir=resolved.is_dir(),
        size_bytes=int(stat.st_size),
        modified_at=_iso(stat.st_mtime),
        created_at=_iso(stat.st_ctime),
        checksum_sha256=checksum,
        checksum_note=note,
    )


def build_file_metadata_tool():
    return make_tool(
        name="file_metadata",
        title="File metadata reader",
        description=(
            "Read size, type, timestamps and an optional SHA-256 checksum for a file or "
            "directory. The path is relative to an explicitly approved directory; absolute "
            "paths, traversal and symlink escapes are rejected."
        ),
        handler=_handle,
        input_model=FileMetadataInput,
        output_model=FileMetadataOutput,
        scope="local_files",
        timeout_seconds=5.0,
    )
