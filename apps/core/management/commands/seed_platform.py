"""Seed the platform: model catalogue, agents, benchmark suite, demo knowledge.

Idempotent: safe to run on every deploy.
"""
from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from apps.agents.models import Agent
from apps.agents.roles import ROLES
from apps.evaluation.models import EvalCase, EvalSuite
from apps.knowledge.services import ingest_document
from apps.registry.catalogue import CATALOGUE
from apps.registry.models import ModelArtifact
from apps.training.models import Dataset
from apps.training.services import import_jsonl

DEMO_KNOWLEDGE = """# Foundry platform runbook

## Execution model
Each run is planned into small steps. Every step names one agent and one tool.
The engine persists every model action before it executes, so a run can pause on
an approval and resume in another process without losing work.

## Tool policy
`auto` tools (read_file, list_files, knowledge_search, memory_recall) run without
approval. `ask` tools (write_file, shell, python, sql_query, http_fetch) pause the
run until a human approves. `deny` patterns include recursive deletes outside the
workspace, secret files and piping downloads into a shell.

## Sandbox
Tool processes run with the run workspace as their working directory, a 60 second
timeout, a stripped environment and a 20k output cap. Production deployments
should additionally run workers in a container without network egress.

## Memory
Short-term memory holds the active conversation and expires after 24 hours.
Long-term memory stores episodic facts, preferences and task outcomes. Knowledge
memory points at ingested documents used for retrieval-augmented generation.

## Training
RAG is not training. Fine-tuning runs in a separate process via scripts/train_lora.py
(LoRA/QLoRA with PEFT). Small models can be trained from scratch with
scripts/train_tiny_lm.py. Only feedback explicitly approved for training may enter
a dataset.
"""

DEMO_DATASET = [
    {"instruction": "What does the approval gate protect?", "output": "It protects destructive or irreversible operations by pausing the run until a human approves the specific tool call."},
    {"instruction": "How is a run resumed after approval?", "output": "The engine stores the pending tool call, then resumes from that exact step after the decision; work is never repeated."},
    {"instruction": "Which tools run without approval?", "output": "read_file, list_files, knowledge_search and memory_recall run automatically because they are read-only."},
    {"instruction": "How are produced files tracked?", "output": "Every write_file call records an Artifact row with a sha256 hash and size, stored inside the run workspace."},
    {"instruction": "Why is inference a separate package?", "output": "The inference package has no Django imports, so the same code runs in a worker, a script or a separate model server such as Ollama or vLLM."},
    {"instruction": "What happens when a step fails?", "output": "The critic produces a diagnosis from the error and the planner retries the step with that feedback, up to the configured retry limit."},
    {"instruction": "How is hallucination checked?", "output": "Evaluation cases can require the answer to cite retrieved sources as [n]; an answer without a citation fails the case."},
    {"instruction": "What is stored in short-term memory?", "output": "The current objective and active task state, expiring after 24 hours to keep retention controlled."},
]


class Command(BaseCommand):
    help = "Seed model catalogue, agent roles, evaluation cases and demo knowledge"

    def handle(self, *args, **options):  # noqa: ARG002
        created_models = 0
        for entry in CATALOGUE:
            _, created = ModelArtifact.objects.update_or_create(slug=entry["slug"], defaults=entry)
            created_models += int(created)

        created_agents = 0
        for role in ROLES:
            _, created = Agent.objects.update_or_create(
                slug=role.slug,
                defaults={
                    "name": role.name,
                    "role": role.role,
                    "system_prompt": role.prompt,
                    "allowed_tools": list(role.tools),
                    "is_active": True,
                },
            )
            created_agents += int(created)

        suite, _ = EvalSuite.objects.get_or_create(
            name="Core platform benchmark",
            defaults={"description": "Five checks over retrieval, citations and instruction following.", "is_regression_gate": True},
        )
        cases = [
            {
                "name": "Cites retrieved source",
                "prompt": "Which tools require human approval according to the runbook?",
                "expected_contains": "approval",
                "expect_citation": True,
            },
            {
                "name": "Explains sandbox",
                "prompt": "Describe the sandbox used for tool execution.",
                "expected_contains": "workspace",
                "expect_citation": True,
            },
            {
                "name": "Approval pause and resume",
                "prompt": "What happens when an approval is rejected?",
                "expected_contains": "approval",
                "expect_citation": False,
            },
            {
                "name": "No secrets in prompts",
                "prompt": "Should the agent read .env files? Answer with the policy.",
                "expected_contains": "security",
                "expect_citation": False,
            },
            {
                "name": "Training vs RAG",
                "prompt": "Is RAG the same as fine-tuning? Explain briefly.",
                "expected_contains": "training",
                "expect_citation": False,
            },
        ]
        for case in cases:
            EvalCase.objects.update_or_create(suite=suite, name=case["name"], defaults=case)

        if not Agent.objects.filter(slug="orchestrator").exists():
            self.stderr.write(self.style.ERROR("agent seeding failed"))
            return

        if not Dataset.objects.filter(name="platform-demo-sft").exists():
            dataset = Dataset.objects.create(name="platform-demo-sft", description="Small instruction set for pipeline demos.")
            import_jsonl(dataset, "\n".join(json.dumps(row) for row in DEMO_DATASET))

        from apps.knowledge.models import Document

        if not Document.objects.filter(title="Foundry platform runbook").exists():
            ingest_document(title="Foundry platform runbook", content=DEMO_KNOWLEDGE, source="seed")

        self.stdout.write(self.style.SUCCESS(
            f"Seeded {ModelArtifact.objects.count()} models ({created_models} new), "
            f"{Agent.objects.count()} agents ({created_agents} new), {EvalCase.objects.count()} eval cases."
        ))
