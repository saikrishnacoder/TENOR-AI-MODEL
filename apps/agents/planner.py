"""Structured-output helpers and the planner."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from django.conf import settings

from inference.base import Backend, ChatMessage, Generation

from .roles import ROLE_BY_SLUG, role_for
from .tools import tool_catalogue, tool_enabled

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply, tolerating fences/prose."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    candidates = [cleaned]
    match = _JSON_OBJECT.search(cleaned)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return None


def normalise_action(data: dict | None) -> dict:
    """Map the several acceptable reply shapes onto {tool,args,final,thought}."""
    if not data:
        return {}
    action: dict = {"thought": str(data.get("thought", ""))[:2000]}
    if "final" in data and data["final"] not in (None, ""):
        action["final"] = str(data["final"])
    tool = data.get("tool")
    args = data.get("args")
    nested = data.get("action")
    if isinstance(nested, dict):
        tool = nested.get("tool", tool)
        args = nested.get("args", args)
    if isinstance(tool, str) and tool.strip():
        action["tool"] = tool.strip()
        action["args"] = args if isinstance(args, dict) else {}
    return action if "final" in action or "tool" in action else {}


@dataclass
class PlannedStep:
    index: int
    title: str
    agent: str
    tool: str
    input: str
    acceptance: str


@dataclass
class PlanResult:
    steps: list[PlannedStep] = field(default_factory=list)
    source: str = "llm"
    raw: str = ""


PLANNER_PROMPT = """You are the planner of an autonomous AI platform.
Break the objective into at most {max_steps} subtasks. Each subtask must be doable by one agent with one tool.
Available agents: {agents}
Available tools: {tools}
Answer with one JSON object:
{{"steps": [{{"title": "short title", "agent": "agent_slug", "tool": "tool_name", "input": "what to do and with which data", "acceptance": "how to check it worked"}}]}}
Use small steps. Never plan more than {max_steps}. No prose outside the JSON."""


def _agent_list() -> str:
    return ", ".join(sorted(ROLE_BY_SLUG))


def _tool_list() -> str:
    return ", ".join(spec["name"] for spec in tool_catalogue())


def heuristic_plan(objective: str, max_steps: int = 6) -> list[PlannedStep]:
    """Deterministic fallback used when the model cannot produce valid JSON."""
    text = objective.lower()
    steps: list[PlannedStep] = []
    if any(word in text for word in ("research", "find", "summar", "explain", "document", "knowledge")):
        steps.append(
            PlannedStep(
                len(steps) + 1,
                "Gather evidence from the knowledge base",
                "research",
                "knowledge_search",
                objective,
                "at least one cited chunk or an explicit 'no matching knowledge'",
            )
        )
    if any(word in text for word in ("code", "script", "program", "function", "implement", "python")):
        steps.append(
            PlannedStep(
                len(steps) + 1,
                "Write the requested program",
                "coding",
                "write_file",
                objective,
                "file exists in the workspace and contains the solution",
            )
        )
        steps.append(
            PlannedStep(
                len(steps) + 1,
                "Run the program and capture its output",
                "testing",
                "python",
                "run the file created in the previous step",
                "process exits 0 and prints the expected result",
            )
        )
    if any(word in text for word in ("data", "analyse", "analyze", "statistics", "report", "chart")):
        steps.append(
            PlannedStep(
                len(steps) + 1,
                "Analyse the data and produce a report",
                "data",
                "python",
                objective,
                "a report file with computed numbers exists",
            )
        )
    steps = [step for step in steps if tool_enabled(step.tool)]
    if not steps:
        steps.append(
            PlannedStep(1, "Answer the request", "orchestrator", "finish", objective, "final answer given")
        )
    for position, step in enumerate(steps[:max_steps], start=1):
        step.index = position
    return steps[:max_steps]


class Planner:
    def __init__(self, backend: Backend, *, max_steps: int | None = None) -> None:
        self.backend = backend
        self.max_steps = max_steps or getattr(settings, "AI_MAX_STEPS", 12)

    def plan(self, objective: str, *, context: str = "", max_retries: int = 1) -> tuple[PlanResult, Generation | None]:
        prompt = PLANNER_PROMPT.format(max_steps=min(self.max_steps, 8), agents=_agent_list(), tools=_tool_list())
        user = f"Objective:\n{objective}\n"
        if context:
            user += f"\nRelevant context:\n{context}\n"
        last_generation: Generation | None = None
        for _ in range(max_retries + 1):
            generation = self.backend.generate(
                [ChatMessage("system", prompt), ChatMessage("user", user)], max_tokens=700, temperature=0.1
            )
            last_generation = generation
            data = extract_json(generation.text)
            steps = self._parse_steps(data)
            if steps:
                return PlanResult(steps=steps, source="llm", raw=generation.text), last_generation
        fallback = heuristic_plan(objective, self.max_steps)
        return PlanResult(steps=fallback, source="fallback", raw=last_generation.text if last_generation else ""), last_generation

    def _parse_steps(self, data: dict | None) -> list[PlannedStep]:
        if not data:
            return []
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list):
            return []
        steps: list[PlannedStep] = []
        for item in raw_steps[: self.max_steps]:
            if not isinstance(item, dict):
                continue
            agent_slug = str(item.get("agent", "orchestrator")).strip().lower()
            if agent_slug not in ROLE_BY_SLUG:
                agent_slug = "orchestrator"
            title = str(item.get("title") or item.get("task") or "").strip()
            if not title:
                continue
            tool = str(item.get("tool") or "").strip()
            allowed = role_for(agent_slug).tools
            if tool and (tool not in allowed or not tool_enabled(tool)):
                tool = ""
            steps.append(
                PlannedStep(
                    index=len(steps) + 1,
                    title=title[:250],
                    agent=agent_slug,
                    tool=tool,
                    input=str(item.get("input") or item.get("details") or title)[:2000],
                    acceptance=str(item.get("acceptance") or item.get("check") or "")[:500],
                )
            )
        return steps
