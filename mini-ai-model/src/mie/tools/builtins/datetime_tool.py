"""Date and time utilities: current time, bounded arithmetic and differences."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, model_validator

from mie.core.exceptions import ToolValidationError
from mie.tools.registry import ToolContext, make_tool
from mie.tools.schemas import ToolInput, ToolOutput

MAX_DURATION_DAYS = 36_500  # 100 years
_TZ_PATTERN = re.compile(r"^[A-Za-z0-9_+\-]+(?:/[A-Za-z0-9_+\-]+)*$")


class DateTimeInput(ToolInput):
    operation: Literal["now", "add", "diff"]
    timezone: str = Field(default="UTC", min_length=1, max_length=100)
    base: str | None = Field(default=None, max_length=64)
    start: str | None = Field(default=None, max_length=64)
    end: str | None = Field(default=None, max_length=64)
    days: int = Field(default=0, ge=-MAX_DURATION_DAYS, le=MAX_DURATION_DAYS)
    hours: int = Field(default=0, ge=-MAX_DURATION_DAYS * 24, le=MAX_DURATION_DAYS * 24)
    minutes: int = Field(default=0, ge=-MAX_DURATION_DAYS * 1440, le=MAX_DURATION_DAYS * 1440)
    seconds: int = Field(default=0, ge=-MAX_DURATION_DAYS * 86_400, le=MAX_DURATION_DAYS * 86_400)
    unit: Literal["seconds", "minutes", "hours", "days"] = "seconds"

    @model_validator(mode="after")
    def _check_operation_fields(self) -> DateTimeInput:
        if self.operation == "add":
            total = timedelta(
                days=self.days,
                hours=self.hours,
                minutes=self.minutes,
                seconds=self.seconds,
            )
            if abs(total) > timedelta(days=MAX_DURATION_DAYS):
                raise ValueError(f"Total duration is limited to {MAX_DURATION_DAYS} days")
        if self.operation == "diff" and (not self.start or not self.end):
            raise ValueError("'start' and 'end' are required for the diff operation")
        return self


class DateTimeOutput(ToolOutput):
    operation: str
    value: str
    timezone: str | None = None
    epoch_seconds: float | None = None
    difference: float | None = None
    unit: str | None = None


def _zone(name: str) -> tzinfo:
    if name in ("UTC", "Etc/UTC"):
        return UTC
    if not _TZ_PATTERN.match(name):
        raise ToolValidationError("timezone must be an IANA name such as UTC or Europe/London")
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ToolValidationError(f"Unknown or unavailable timezone: {name}") from exc


def _parse_aware(value: str, field_name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ToolValidationError(f"{field_name} must be an ISO-8601 datetime") from exc
    if parsed.tzinfo is None:
        raise ToolValidationError(f"{field_name} must include a timezone offset or 'Z'")
    return parsed


def _handle(args: DateTimeInput, ctx: ToolContext) -> DateTimeOutput:
    zone = _zone(args.timezone)
    if args.operation == "now":
        now = datetime.now(zone)
        return DateTimeOutput(
            operation="now",
            value=now.isoformat(),
            timezone=args.timezone,
            epoch_seconds=now.timestamp(),
        )
    if args.operation == "add":
        base = _parse_aware(args.base, "base") if args.base else datetime.now(zone)
        delta = timedelta(
            days=args.days,
            hours=args.hours,
            minutes=args.minutes,
            seconds=args.seconds,
        )
        try:
            result = (base + delta).astimezone(zone)
        except (OverflowError, ValueError) as exc:
            raise ToolValidationError("Resulting datetime is out of range") from exc
        return DateTimeOutput(
            operation="add",
            value=result.isoformat(),
            timezone=args.timezone,
            epoch_seconds=result.timestamp(),
        )
    start = _parse_aware(args.start or "", "start")
    end = _parse_aware(args.end or "", "end")
    delta_seconds = (end - start).total_seconds()
    divisor = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86_400.0}[args.unit]
    return DateTimeOutput(
        operation="diff",
        value=end.isoformat(),
        timezone=args.timezone,
        difference=delta_seconds / divisor,
        unit=args.unit,
    )


def build_datetime_tool():
    return make_tool(
        name="datetime",
        title="Date and time",
        description=(
            "Current date/time in an IANA timezone, adding a bounded duration to an "
            "ISO-8601 timestamp, or computing the difference between two timezone-aware "
            "ISO-8601 timestamps."
        ),
        handler=_handle,
        input_model=DateTimeInput,
        output_model=DateTimeOutput,
        scope="pure",
        timeout_seconds=2.0,
    )
