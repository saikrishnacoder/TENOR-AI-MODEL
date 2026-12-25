"""Reserve the data directory and listener before opening any writable store."""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from mie.config.settings import Settings


class LaunchError(RuntimeError):
    """An operational failure that can be shown without printing local secrets."""


@contextmanager
def studio_lock(directory: Path) -> Iterator[None]:
    """The OS releases the lock on exit, including after an interrupted process."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handle = (directory.resolve() / ".studio.lock").open("a+b")
    except OSError as exc:
        raise LaunchError("Cannot open the Studio data directory.") from exc
    # Keep this file in place. Removing a locked inode would permit a second owner.
    with handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise LaunchError("Studio data is locked. Check for an existing server.") from exc
        yield


def serve_local(settings: Settings, *, port: int, level: str) -> int:
    """Bind first. Constructing the app can recover interrupted model and task state."""
    import uvicorn

    from mie.api.app import create_app
    from mie.runtime.local_check import token_status

    if not 0 <= port <= 65535:
        raise LaunchError("Choose a valid TCP port.")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            raise LaunchError(f"Cannot use local port {port}. Check for another server.") from exc
        if token_status(settings) not in {"ok", "created_on_start"}:
            raise LaunchError("Check the local Studio token file and its permissions.")
        config = uvicorn.Config(
            create_app(settings),
            host="127.0.0.1",
            port=listener.getsockname()[1],
            log_level=level.lower(),
            proxy_headers=False,
            access_log=False,
        )
        server = uvicorn.Server(config)
        with suppress(KeyboardInterrupt):
            server.run(sockets=[listener])
        return 0 if server.started else 1
