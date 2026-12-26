"""Workspace file, SQL, HTTP, knowledge and optional development tools.

Each tool declares a policy tier:

- ``auto``  safe and read-only, executed immediately
- ``ask``   mutates state or leaves the workspace, needs human approval
- ``deny``  never allowed

The security reviewer inspects arguments for destructive patterns before a tool
runs; the orchestrator turns ``ask`` into a persisted Approval row and pauses.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import shlex
import socket
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx
from django.conf import settings

AUTO = "auto"
ASK = "ask"
DENY = "deny"

MAX_OUTPUT = 20_000
WORKSPACE_TOOLS = {"read_file", "write_file", "list_files", "sql_query"}


class ToolError(RuntimeError):
    """Raised for invalid arguments or policy violations."""


@dataclass
class ToolContext:
    run_id: int
    workspace: Path
    timeout: int = 60
    search_knowledge: Callable[[str], list] | None = None
    recall_memory: Callable[[str], list] | None = None
    record_artifact: Callable[[str, Path], None] | None = None
    python_executable: str = sys.executable


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    error: str = ""
    duration_ms: int = 0
    artifacts: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        if self.ok:
            return self.output
        parts = [part for part in (self.output, f"ERROR: {self.error}" if self.error else "") if part]
        return "\n".join(parts) or "ERROR: tool failed"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: dict
    policy: str
    handler: Callable[..., ToolResult]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "arguments": self.args, "policy": self.policy}


# --- safety helpers ----------------------------------------------------------
_DENY_PATTERNS = [
    r"\brm\s+-rf?\s+[/~]",
    r"\brm\s+-rf\s+\*",
    r"\bformat\s+[a-z]:",
    r"\bdel\s+/s\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r":\(\)\s*\{.*\};\s*:",
    r"\bchmod\s+777\s+/",
    r"\bgit\s+push\s+.*--force",
    r"\btaskkill\b",
    r"\bkill\s+-9\s+1\b",
    r">\s*/dev/sd",
    r"\bcurl\b[^|]*\|\s*(ba)?sh",
    r"\bwget\b[^|]*\|\s*(ba)?sh",
]
_SECRET_PATTERNS = [
    r"\.env\b",
    r"\.ssh\b",
    r"id_rsa",
    r"credentials",
    r"secrets?\.(json|ya?ml)",
    r"password",
]


def review_command(command: str) -> tuple[bool, str]:
    """Security agent: returns (allowed, reason)."""
    lowered = command.lower()
    for pattern in _DENY_PATTERNS:
        if re.search(pattern, lowered):
            return False, f"destructive pattern blocked: {pattern}"
    for pattern in _SECRET_PATTERNS:
        if re.search(pattern, lowered):
            return False, f"access to sensitive file blocked: {pattern}"
    return True, ""


def _workspace_path(ctx: ToolContext, relative: str) -> Path:
    if not relative or relative.strip() in {".", ".."}:
        raise ToolError("a file path is required")
    root = ctx.workspace.resolve()
    candidate = (root / relative).resolve()
    if root != candidate and root not in candidate.parents:
        raise ToolError(f"path escapes the run workspace: {relative}")
    return candidate


def _truncate(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _timed(fn: Callable[[], ToolResult]) -> ToolResult:
    started = time.perf_counter()
    result = fn()
    result.duration_ms = int((time.perf_counter() - started) * 1000)
    return result


# --- handlers ----------------------------------------------------------------
def write_file(ctx: ToolContext, path: str, content: str) -> ToolResult:
    def run() -> ToolResult:
        target = _workspace_path(ctx, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        if len(data) > 1_000_000:
            raise ToolError("file too large (1MB limit per write)")
        target.write_bytes(data)
        relative = str(target.relative_to(ctx.workspace.resolve())).replace("\\", "/")
        if ctx.record_artifact:
            ctx.record_artifact(relative, target)
        return ToolResult(
            ok=True,
            output=f"wrote {len(data)} bytes to {relative} (sha256 {hashlib.sha256(data).hexdigest()[:12]})",
            artifacts=[relative],
        )

    return _timed(run)


def read_file(ctx: ToolContext, path: str) -> ToolResult:
    def run() -> ToolResult:
        target = _workspace_path(ctx, path)
        if not target.exists():
            raise ToolError(f"file not found: {path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        return ToolResult(ok=True, output=_truncate(text))

    return _timed(run)


def list_files(ctx: ToolContext, path: str = ".") -> ToolResult:
    def run() -> ToolResult:
        target = _workspace_path(ctx, path)
        if not target.exists():
            raise ToolError(f"path not found: {path}")
        lines = []
        for item in sorted(target.rglob("*")):
            if item.is_file():
                relative = item.relative_to(ctx.workspace.resolve())
                lines.append(f"{item.stat().st_size:>9}  {str(relative).replace(os.sep, '/')}")
        return ToolResult(ok=True, output="\n".join(lines) or "(workspace empty)")

    return _timed(run)


def resolve_shell() -> list[str]:
    """Pick a working POSIX shell, or fall back to the native command processor.

    ``bash`` on PATH on Windows is often the WSL stub, which fails without an
    installed distribution, so every candidate is probed once before use.
    """
    candidates = [os.environ.get("AI_BASH_PATH", ""), r"C:\Program Files\Git\bin\bash.exe", "/bin/bash", "/bin/sh"]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            try:
                probe = subprocess.run(
                    [candidate, "-c", "echo ok"], capture_output=True, text=True, timeout=10,
                    env={"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")},
                )
                if probe.returncode == 0 and "ok" in probe.stdout:
                    return [candidate, "-c"]
            except (OSError, subprocess.SubprocessError):
                continue
    if os.name == "nt":
        return ["cmd", "/c"]
    raise ToolError("no usable shell found; set AI_BASH_PATH to a working bash")


def shell(ctx: ToolContext, command: str) -> ToolResult:
    require_tool_enabled("shell")
    def run() -> ToolResult:
        allowed, reason = review_command(command)
        if not allowed:
            raise ToolError(reason)
        completed = subprocess.run(
            [*resolve_shell(), command],
            cwd=str(ctx.workspace.resolve()),
            capture_output=True,
            text=True,
            timeout=ctx.timeout,
            env={
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(ctx.workspace),
                "PYTHONIOENCODING": "utf-8",
                "LANG": "C.UTF-8",
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
                "SYSTEMDRIVE": os.environ.get("SYSTEMDRIVE", "C:"),
                "TEMP": os.environ.get("TEMP", str(ctx.workspace)),
                "TMP": os.environ.get("TMP", str(ctx.workspace)),
                "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
                "COMSPEC": os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"),
            },
        )
        output = (completed.stdout or "") + (("\n[stderr]\n" + completed.stderr) if completed.stderr else "")
        text = _truncate(output.strip() or f"(exit {completed.returncode}, no output)")
        return ToolResult(ok=completed.returncode == 0, output=text, error="" if completed.returncode == 0 else f"exit {completed.returncode}")

    return _timed(run)


def python_exec(ctx: ToolContext, code: str) -> ToolResult:
    require_tool_enabled("python")
    def run() -> ToolResult:
        workspace = ctx.workspace.resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        script = workspace / "_tool_python_step.py"
        script.write_text(code, encoding="utf-8")
        completed = subprocess.run(
            [ctx.python_executable, str(script.resolve())],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=ctx.timeout,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "HOME": str(ctx.workspace)},
        )
        output = (completed.stdout or "") + (("\n[stderr]\n" + completed.stderr) if completed.stderr else "")
        text = _truncate(output.strip() or f"(exit {completed.returncode}, no output)")
        return ToolResult(ok=completed.returncode == 0, output=text, error="" if completed.returncode == 0 else f"exit {completed.returncode}")

    return _timed(run)


def sql_query(ctx: ToolContext, query: str, database: str = "sandbox.sqlite3") -> ToolResult:
    def run() -> ToolResult:
        statement = query.strip()
        if not statement:
            raise ToolError("empty SQL statement")
        first = statement.split(None, 1)[0].lower()
        if first not in {"select", "pragma", "with", "explain"}:
            raise ToolError("only read-only SELECT queries are allowed")
        db_path = _workspace_path(ctx, database)
        if not db_path.exists():
            raise ToolError(
                f"database not found: {database}. Create datasets first with the python tool."
            )
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cursor = connection.execute(statement)
            columns = [d[0] for d in cursor.description or []]
            rows = cursor.fetchmany(200)
        finally:
            connection.close()
        rendered = [" | ".join(columns)] if columns else []
        rendered += [" | ".join("" if v is None else str(v) for v in row) for row in rows]
        return ToolResult(ok=True, output=_truncate("\n".join(rendered) or "(no rows)"))

    return _timed(run)


def http_fetch(ctx: ToolContext, url: str) -> ToolResult:
    def run() -> ToolResult:
        require_tool_enabled("http_fetch")
        try:
            target = httpx.URL(url)
        except httpx.InvalidURL as exc:
            raise ToolError("invalid fetch URL") from exc
        if target.scheme != "https" or target.userinfo or target.port not in {None, 443}:
            raise ToolError("use an HTTPS URL on the standard port without credentials")
        if target.host not in settings.AI_HTTP_ALLOWLIST:
            raise ToolError("fetch host is not in the allowlist")
        try:
            records = socket.getaddrinfo(target.host, 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ToolError("fetch host could not be resolved") from exc
        addresses = [ipaddress.ip_address(record[4][0]) for record in records]
        if not addresses or any(not address.is_global or address.is_multicast for address in addresses):
            raise ToolError("fetch host must resolve only to public addresses")

        body = bytearray()
        try:
            with httpx.stream(
                "GET", target, follow_redirects=False, trust_env=False, timeout=20,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                if response.is_redirect:
                    raise ToolError("fetch redirects are disabled")
                response.raise_for_status()
                for chunk in response.iter_raw():
                    body.extend(chunk[: MAX_OUTPUT - len(body)])
                    if len(body) >= MAX_OUTPUT:
                        break
        except httpx.HTTPError as exc:
            raise ToolError("fetch request failed") from exc
        return ToolResult(ok=True, output=_truncate(body.decode("utf-8", errors="replace")))

    return _timed(run)


def knowledge_search(ctx: ToolContext, query: str, top_k: int = 5) -> ToolResult:
    def run() -> ToolResult:
        if ctx.search_knowledge is None:
            raise ToolError("knowledge base is not configured")
        results = ctx.search_knowledge(query)[: int(top_k)]
        if not results:
            return ToolResult(ok=True, output="no matching knowledge found")
        lines = [f"[{i + 1}] {r.document_title}#chunk{r.index} (score {r.score})\n{r.content[:700]}" for i, r in enumerate(results)]
        return ToolResult(ok=True, output=_truncate("\n\n".join(lines)))

    return _timed(run)


def memory_recall(ctx: ToolContext, query: str, limit: int = 5) -> ToolResult:
    def run() -> ToolResult:
        if ctx.recall_memory is None:
            raise ToolError("memory is not configured")
        items = ctx.recall_memory(query)[: int(limit)]
        if not items:
            return ToolResult(ok=True, output="no relevant memories")
        return ToolResult(ok=True, output=_truncate("\n".join(f"- ({m.kind}) {m.content[:300]}" for m in items)))

    return _timed(run)


def finish(ctx: ToolContext, summary: str) -> ToolResult:  # noqa: ARG001
    return ToolResult(ok=True, output=summary or "done")


# --- registry ----------------------------------------------------------------
_TOOLS: dict[str, ToolSpec] = {
    "write_file": ToolSpec(
        "write_file",
        "Create or overwrite a text file inside the run workspace.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ASK,
        write_file,
    ),
    "read_file": ToolSpec(
        "read_file",
        "Read a text file from the run workspace.",
        {"path": {"type": "string"}},
        AUTO,
        read_file,
    ),
    "list_files": ToolSpec(
        "list_files",
        "List files in the run workspace with sizes.",
        {"path": {"type": "string", "default": "."}},
        AUTO,
        list_files,
    ),
    "shell": ToolSpec(
        "shell",
        "Run a local development command with the worker account's permissions.",
        {"command": {"type": "string"}},
        ASK,
        shell,
    ),
    "python": ToolSpec(
        "python",
        "Run a local development Python script with the worker account's permissions.",
        {"code": {"type": "string"}},
        ASK,
        python_exec,
    ),
    "sql_query": ToolSpec(
        "sql_query",
        "Run a read-only SQL SELECT against a SQLite database in the workspace.",
        {"query": {"type": "string"}, "database": {"type": "string", "default": "sandbox.sqlite3"}},
        ASK,
        sql_query,
    ),
    "http_fetch": ToolSpec(
        "http_fetch",
        "Fetch an HTTPS URL from an allowlisted public host without following redirects.",
        {"url": {"type": "string"}},
        ASK,
        http_fetch,
    ),
    "knowledge_search": ToolSpec(
        "knowledge_search",
        "Search the RAG knowledge base; returns cited chunks.",
        {"query": {"type": "string"}, "top_k": {"type": "integer", "default": 5}},
        AUTO,
        knowledge_search,
    ),
    "memory_recall": ToolSpec(
        "memory_recall",
        "Recall long-term memories relevant to a query.",
        {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}},
        AUTO,
        memory_recall,
    ),
    "finish": ToolSpec(
        "finish",
        "Declare the objective complete and return the final answer.",
        {"summary": {"type": "string"}},
        AUTO,
        finish,
    ),
}

def tool_enabled(name: str) -> bool:
    if name == "http_fetch":
        return settings.DEBUG and not settings.ON_VERCEL
    if name in {"shell", "python"}:
        return settings.DEBUG and not settings.ON_VERCEL and settings.AI_ALLOW_LOCAL_SUBPROCESS_TOOLS
    if name in WORKSPACE_TOOLS and settings.ON_VERCEL:
        return False
    return name in _TOOLS


def require_tool_enabled(name: str) -> None:
    if not tool_enabled(name):
        if name in _TOOLS:
            raise ToolError(f"{name} is disabled on this service")
        raise ToolError(f"unknown tool: {name}")


def tool_registry() -> dict[str, ToolSpec]:
    return {name: spec for name, spec in _TOOLS.items() if tool_enabled(name)}


def get_tool(name: str) -> ToolSpec:
    require_tool_enabled(name)
    return _TOOLS[name]


def tool_catalogue(names: list[str] | None = None) -> list[dict]:
    specs = tool_registry().values()
    if names is not None:
        specs = [spec for spec in specs if spec.name in names]
    return [spec.schema() for spec in specs]


def execute_tool(name: str, args: dict, ctx: ToolContext) -> ToolResult:
    spec = get_tool(name)
    if not isinstance(args, dict):
        raise ToolError("tool arguments must be an object")
    allowed, reason = review_command(json.dumps(args))
    if not allowed:
        raise ToolError(f"security review: {reason}")
    try:
        return spec.handler(ctx, **args)
    except TypeError as exc:
        raise ToolError(f"bad arguments for {name}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"{name} timed out after {ctx.timeout}s") from exc
    except (OSError, sqlite3.Error) as exc:
        raise ToolError(f"{name} failed: {exc}") from exc


def parse_shell_words(command: str) -> list[str]:
    return shlex.split(command, posix=True)
