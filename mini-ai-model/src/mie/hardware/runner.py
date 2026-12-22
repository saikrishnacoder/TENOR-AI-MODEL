"""Run external probe commands without opening console windows on Windows."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""


def run_command(command: list[str], timeout: float) -> CommandResult:
    """Execute ``command`` with a timeout and capture its output."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=flags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CommandResult(False, "", str(exc))
    return CommandResult(
        completed.returncode == 0,
        completed.stdout or "",
        completed.stderr or "",
    )
