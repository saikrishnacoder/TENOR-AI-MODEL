"""Small helpers shared by tests."""
from __future__ import annotations

import atexit
import shutil
import uuid
from pathlib import Path

from django.conf import settings

_CREATED: list[Path] = []


def _cleanup() -> None:
    for path in _CREATED:
        shutil.rmtree(path, ignore_errors=True)
    _CREATED.clear()


atexit.register(_cleanup)


def scratch_dir(prefix: str = "scratch") -> Path:
    """A writable directory for tests (mkdtemp dirs are locked down in sandboxes).

    Every directory is removed when the test process exits, so a suite run
    leaves no workspaces behind.
    """
    path = Path(settings.BASE_DIR) / "data" / f"{prefix}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    _CREATED.append(path)
    return path
