"""Time helpers shared by logs, API payloads and the registry."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta


def utc_now() -> datetime:
    return datetime.now(UTC)


def utc_now_iso() -> str:
    return utc_now().isoformat(timespec="seconds")


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO timestamp, assuming UTC when no offset is present."""
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def format_duration(seconds: float) -> str:
    """Compact human duration: ``12s``, ``3m 04s``, ``2h 07m``."""
    if seconds < 90:
        return f"{round(seconds)}s"
    if seconds < 3600:
        minutes, remainder = divmod(int(seconds), 60)
        return f"{minutes}m {remainder:02d}s"
    hours, remainder = divmod(int(seconds), 3600)
    return f"{hours}h {remainder // 60:02d}m"


def elapsed_since(moment: datetime, *, now: datetime | None = None) -> float:
    """Seconds elapsed since ``moment`` (never negative)."""
    reference = now or utc_now()
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
    return max(0.0, (reference - aware) / timedelta(seconds=1))
