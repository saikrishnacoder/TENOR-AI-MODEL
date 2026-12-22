"""Structured JSON processor: parse, inspect and read values by JSON Pointer.

Never evaluates expressions. Rejects NaN/Infinity, excessive nesting, cycles
and oversized documents so hostile input cannot exhaust the process.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import Field

from mie.core.exceptions import ToolValidationError
from mie.tools.registry import ToolContext, make_tool
from mie.tools.schemas import ToolInput, ToolOutput

MAX_DEPTH = 64
MAX_NODES = 50_000
MAX_POINTER_LENGTH = 512


class JsonProcessorInput(ToolInput):
    data: Any = Field(description="A JSON document as a string, or an already-parsed JSON value.")
    operation: Literal["parse", "get", "keys", "length"] = "parse"
    pointer: str | None = Field(default=None, max_length=MAX_POINTER_LENGTH)


class JsonProcessorOutput(ToolOutput):
    operation: str
    valid: bool = True
    value: Any = None
    key_count: int | None = None
    length: int | None = None


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _check_structure(value: Any) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    seen: set[int] = set()
    nodes = 0
    while stack:
        current, depth = stack.pop()
        nodes += 1
        if nodes > MAX_NODES:
            raise ToolValidationError(f"JSON document exceeds {MAX_NODES} nodes")
        if depth > MAX_DEPTH:
            raise ToolValidationError(f"JSON nesting exceeds the maximum depth of {MAX_DEPTH}")
        if isinstance(current, dict):
            marker = id(current)
            if marker in seen:
                raise ToolValidationError("Cyclic structures are not allowed")
            seen.add(marker)
            for key, item in current.items():
                if not isinstance(key, str):
                    raise ToolValidationError("JSON object keys must be strings")
                stack.append((item, depth + 1))
        elif isinstance(current, list):
            marker = id(current)
            if marker in seen:
                raise ToolValidationError("Cyclic structures are not allowed")
            seen.add(marker)
            for item in current:
                stack.append((item, depth + 1))


def _parse(data: Any, ctx: ToolContext) -> Any:
    if isinstance(data, str):
        if len(data.encode("utf-8", errors="replace")) > ctx.limits.max_input_bytes:
            raise ToolValidationError("JSON text exceeds the maximum input size")
        try:
            value = json.loads(
                data,
                parse_constant=_reject_constant,
            )
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise ToolValidationError("Invalid JSON document") from exc
    else:
        value = data
        try:
            encoded = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ToolValidationError("Data is not a valid JSON value") from exc
        if len(encoded.encode("utf-8")) > ctx.limits.max_input_bytes:
            raise ToolValidationError("JSON document exceeds the maximum input size")
    _check_structure(value)
    return value


def _decode_token(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _resolve_pointer(document: Any, pointer: str) -> Any:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ToolValidationError("JSON pointer must be empty or start with '/'")
    current = document
    for raw_token in pointer[1:].split("/"):
        token = _decode_token(raw_token)
        if isinstance(current, dict):
            if token not in current:
                raise ToolValidationError(f"JSON pointer not found: {pointer}")
            current = current[token]
        elif isinstance(current, list):
            if not token.isdigit():
                raise ToolValidationError(f"JSON pointer not found: {pointer}")
            index = int(token)
            if index >= len(current):
                raise ToolValidationError(f"JSON pointer not found: {pointer}")
            current = current[index]
        else:
            raise ToolValidationError(f"JSON pointer not found: {pointer}")
    return current


def _handle(args: JsonProcessorInput, ctx: ToolContext) -> JsonProcessorOutput:
    ctx.raise_if_cancelled()
    document = _parse(args.data, ctx)
    if args.operation == "parse":
        result = JsonProcessorOutput(operation="parse", value=document)
    elif args.operation == "get":
        if args.pointer is None:
            raise ToolValidationError("'pointer' is required for the get operation")
        result = JsonProcessorOutput(
            operation="get", value=_resolve_pointer(document, args.pointer)
        )
    elif args.operation == "keys":
        if not isinstance(document, dict):
            raise ToolValidationError("The keys operation requires a JSON object")
        keys = list(document.keys())[:1000]
        result = JsonProcessorOutput(operation="keys", value=keys, key_count=len(keys))
    else:
        if not isinstance(document, (dict, list, str)):
            raise ToolValidationError("The length operation requires an object, array or string")
        result = JsonProcessorOutput(operation="length", length=len(document))

    encoded = json.dumps(result.value, ensure_ascii=False, default=str)
    if len(encoded.encode("utf-8")) > ctx.limits.max_output_bytes:
        raise ToolValidationError("JSON result exceeds the maximum output size")
    return result


def build_json_processor_tool():
    return make_tool(
        name="json_processor",
        title="Structured JSON processor",
        description=(
            "Validate JSON, read a value with an RFC 6901 JSON Pointer, list object keys, "
            "or measure the length of an object, array or string."
        ),
        handler=_handle,
        input_model=JsonProcessorInput,
        output_model=JsonProcessorOutput,
        scope="pure",
        timeout_seconds=2.0,
    )
