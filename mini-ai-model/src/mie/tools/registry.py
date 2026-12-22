"""Tool definitions, context and the in-process registry.

A tool is metadata plus two pydantic models (input and output) and a pure
handler. There is no shell tool, no network tool and no dynamic code loading:
the registry only holds the objects MIE itself registers at start-up.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mie.core.exceptions import ToolNotFoundError, ToolTimeoutError
from mie.tools.schemas import ToolInput, ToolOutput, ToolSpecInfo


@dataclass(frozen=True)
class ToolLimits:
    """Per-call resource bounds copied from settings by the executor."""

    timeout_seconds: float
    max_input_bytes: int
    max_output_bytes: int
    max_document_bytes: int
    max_document_chars: int


@dataclass
class ToolContext:
    """Everything a tool may use for one call; nothing else is reachable."""

    owner_id: str
    session_id: str | None
    limits: ToolLimits
    allowed_dirs: list[Path] = field(default_factory=list)
    knowledge: Any = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def raise_if_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise ToolTimeoutError("Tool execution was cancelled after timing out")

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


Handler = Callable[[Any, ToolContext], BaseModel]


@dataclass(frozen=True)
class Tool:
    """One registered tool with its validated schema and handler."""

    name: str
    title: str
    description: str
    handler: Handler
    input_model: type[ToolInput]
    output_model: type[ToolOutput]
    scope: str = "pure"
    version: str = "1.0"
    requires_approval: bool = False
    untrusted_output: bool = True
    timeout_seconds: float | None = None

    def describe(self, default_timeout: float) -> ToolSpecInfo:
        return ToolSpecInfo(
            name=self.name,
            title=self.title,
            description=self.description,
            version=self.version,
            scope=self.scope,
            requires_approval=self.requires_approval,
            untrusted_output=self.untrusted_output,
            timeout_seconds=self.timeout_seconds or default_timeout,
            parameters_schema=self.input_model.model_json_schema(),
            output_schema=self.output_model.model_json_schema(),
        )


class ToolRegistry:
    """Name → tool map. Duplicate registration is rejected."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._lock = threading.RLock()

    def register(self, tool: Tool) -> Tool:
        if not tool.name or not isinstance(tool.name, str):
            raise ValueError("tool name must be a non-empty string")
        if not issubclass(tool.input_model, ToolInput) or not issubclass(
            tool.output_model, ToolOutput
        ):
            raise TypeError("tool models must inherit ToolInput and ToolOutput")
        with self._lock:
            if tool.name in self._tools:
                raise ValueError(f"tool already registered: {tool.name}")
            self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        with self._lock:
            return self._tools.get(name)

    def require(self, name: str) -> Tool:
        tool = self.get(name)
        if tool is None:
            raise ToolNotFoundError(f"Unknown tool: {name}", tool=name)
        return tool

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._tools)

    def list_tools(self) -> list[Tool]:
        with self._lock:
            return [self._tools[name] for name in sorted(self._tools)]

    def describe(self, default_timeout: float) -> list[ToolSpecInfo]:
        return [tool.describe(default_timeout) for tool in self.list_tools()]


def make_tool[InputT: ToolInput, OutputT: ToolOutput](
    *,
    name: str,
    title: str,
    description: str,
    handler: Handler,
    input_model: type[InputT],
    output_model: type[OutputT],
    **kwargs: Any,
) -> Tool:
    """Typed helper so the handler's models are checked at registration."""
    return Tool(
        name=name,
        title=title,
        description=description,
        handler=handler,
        input_model=input_model,
        output_model=output_model,
        **kwargs,
    )
