"""Unit tests for paths, hashing, time helpers, exceptions and monitoring."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from mie.core.exceptions import (
    AuthenticationError,
    MieError,
    ModelNotFoundError,
    PathSecurityError,
)
from mie.core.monitoring import snapshot_resources
from mie.utils.paths import (
    ensure_directory,
    file_sha256,
    humanize_bytes,
    is_within,
    relative_to_root,
    safe_join,
)
from mie.utils.time import elapsed_since, format_duration, parse_timestamp, utc_now, utc_now_iso


class TestPaths:
    def test_is_within_accepts_children(self, tmp_path: Path) -> None:
        child = tmp_path / "models" / "model.gguf"
        child.parent.mkdir()
        child.write_bytes(b"x")
        assert is_within(child, tmp_path)
        assert is_within(tmp_path, tmp_path)

    def test_is_within_rejects_siblings_and_parents(self, tmp_path: Path) -> None:
        sibling = tmp_path.parent / "other-model.gguf"
        assert not is_within(sibling, tmp_path)
        assert not is_within(tmp_path / ".." / "escape", tmp_path)

    def test_safe_join_blocks_traversal(self, tmp_path: Path) -> None:
        assert safe_join(tmp_path, "models", "a.gguf") == tmp_path / "models" / "a.gguf"
        with pytest.raises(PathSecurityError):
            safe_join(tmp_path, "..", "secret.txt")
        with pytest.raises(PathSecurityError):
            safe_join(tmp_path, "C:\\Windows\\System32\\drivers\\etc\\hosts")

    def test_relative_to_root(self, tmp_path: Path) -> None:
        nested = tmp_path / "models" / "m.gguf"
        nested.parent.mkdir()
        nested.write_bytes(b"x")
        assert relative_to_root(nested, tmp_path) == str(Path("models") / "m.gguf")
        with pytest.raises(PathSecurityError):
            relative_to_root(tmp_path.parent / "x.gguf", tmp_path)

    def test_ensure_directory_is_idempotent(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b"
        assert ensure_directory(target) == target
        assert ensure_directory(target).is_dir()

    def test_windows_independence_of_case(self, tmp_path: Path) -> None:
        # On Windows, path checks are case-insensitive; on POSIX they are not.
        child = tmp_path / "Models"
        child.mkdir()
        assert is_within(child, tmp_path)


class TestHashingAndFormatting:
    def test_file_sha256_matches_hashlib(self, tmp_path: Path) -> None:
        target = tmp_path / "weights.bin"
        payload = b"mie-model-bytes" * 1000
        target.write_bytes(payload)
        assert file_sha256(target) == hashlib.sha256(payload).hexdigest()

    @pytest.mark.parametrize(
        ("size", "expected"),
        [(0, "0 B"), (512, "512 B"), (2048, "2.0 KB"), (5 * 1024**3, "5.0 GB")],
    )
    def test_humanize_bytes(self, size: int, expected: str) -> None:
        assert humanize_bytes(size) == expected

    def test_humanize_negative_rejected(self) -> None:
        with pytest.raises(ValueError):
            humanize_bytes(-1)


class TestTimeHelpers:
    def test_utc_now_iso_parses_back(self) -> None:
        parsed = parse_timestamp(utc_now_iso())
        assert parsed.tzinfo is not None

    def test_parse_naive_timestamp_assumes_utc(self) -> None:
        assert parse_timestamp("2026-01-01T00:00:00").tzinfo is not None

    @pytest.mark.parametrize(
        ("seconds", "expected"), [(10, "10s"), (125, "2m 05s"), (7200, "2h 00m")]
    )
    def test_format_duration(self, seconds: int, expected: str) -> None:
        assert format_duration(seconds) == expected

    def test_elapsed_never_negative(self) -> None:
        assert elapsed_since(utc_now(), now=utc_now()) >= 0


class TestExceptions:
    def test_hierarchy_and_payload(self) -> None:
        error = ModelNotFoundError("No such model", model_id="abc")
        assert isinstance(error, MieError)
        assert error.http_status == 404
        assert error.code == "model_not_found"
        assert error.to_dict() == {
            "error": {
                "code": "model_not_found",
                "message": "No such model",
                "details": {"model_id": "abc"},
            }
        }
        assert str(error) == "No such model"

    def test_authentication_error_is_401(self) -> None:
        assert AuthenticationError("nope").http_status == 401

    def test_path_error_is_403(self) -> None:
        assert PathSecurityError("escape").http_status == 403


class TestMonitoring:
    def test_snapshot_reports_real_values(self, tmp_path: Path) -> None:
        snapshot = snapshot_resources(tmp_path)
        assert snapshot.system_ram_total_gb > 0
        assert snapshot.system_ram_available_gb >= 0
        assert snapshot.data_dir_free_gb > 0
        assert snapshot.logical_cores >= 1
        assert snapshot.process_rss_mb is None or snapshot.process_rss_mb > 0
