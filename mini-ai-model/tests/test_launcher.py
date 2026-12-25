"""No launch error may open or recover a running Studio's databases."""

import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from mie.cli import main
from mie.runtime.launcher import LaunchError, studio_lock


def test_lock_is_exclusive_across_processes_and_released_after_exit(tmp_path: Path) -> None:
    child = """
import sys
from pathlib import Path
from mie.runtime.launcher import LaunchError, studio_lock
try:
    with studio_lock(Path(sys.argv[1])):
        pass
except LaunchError:
    sys.exit(4)
"""
    command = [sys.executable, "-c", child, str(tmp_path)]
    with studio_lock(tmp_path):
        assert subprocess.run(command, timeout=30).returncode == 4
    assert subprocess.run(command, timeout=30).returncode == 0
    with studio_lock(tmp_path), pytest.raises(LaunchError), studio_lock(tmp_path):
        pytest.fail("Acquired the same data directory twice")


def test_second_launch_never_opens_stores(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MIE_DATA_DIR", str(tmp_path))
    constructor = Mock()
    monkeypatch.setattr("mie.api.app.create_app", constructor)
    with studio_lock(tmp_path):
        assert main(["serve", "--local-studio", "--port", "0"]) == 1
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = str(occupied.getsockname()[1])
        assert main(["serve", "--local-studio", "--port", port]) == 1
    assert main(["serve", "--local-studio", "--port", "65536"]) == 1
    constructor.assert_not_called()
    assert not list(tmp_path.glob("*.db"))


def test_invalid_studio_token_blocks_startup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MIE_DATA_DIR", str(tmp_path))
    (tmp_path / "secret.key").write_text("invalid", encoding="utf-8")
    constructor = Mock()
    monkeypatch.setattr("mie.api.app.create_app", constructor)
    assert main(["serve", "--local-studio", "--port", "0"]) == 1
    constructor.assert_not_called()
