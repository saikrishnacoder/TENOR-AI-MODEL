"""Evaluation suite: expected content, citation guard and metrics."""
from __future__ import annotations

from django.test import TestCase, override_settings

from inference.backends.fake import ScriptedBackend

from apps.evaluation.models import EvalCase, EvalSuite
from apps.evaluation.services import run_suite
from apps.knowledge.services import ingest_document


@override_settings(AI_EMBEDDING_BACKEND="hashing")
class EvaluationTests(TestCase):
    def setUp(self) -> None:
        ingest_document(
            title="Approval policy",
            content="Every write_file, shell, python or sql_query call requires human approval before it executes.",
        )
        self.suite = EvalSuite.objects.create(name="unit-suite", is_regression_gate=True)
        EvalCase.objects.create(
            suite=self.suite,
            name="cites policy",
            prompt="Which tools need approval?",
            expected_contains="approval",
            expect_citation=True,
        )
        EvalCase.objects.create(
            suite=self.suite,
            name="mentions sandbox",
            prompt="Describe the sandbox",
            expected_contains="sandbox",
            expect_citation=False,
        )

    def test_all_passing_cases_mark_run_succeeded(self) -> None:
        backend = ScriptedBackend([
            "[1] write_file and shell need approval before execution.",
            "The sandbox limits the workspace and timeouts.",
        ])
        run = run_suite(self.suite, backend=backend)
        self.assertEqual(run.status, "succeeded")
        self.assertEqual(run.metrics["cases"], 2)
        self.assertEqual(run.metrics["passed"], 2)
        self.assertEqual(run.results.count(), 2)

    def test_missing_citation_fails_the_case(self) -> None:
        backend = ScriptedBackend([
            "write_file needs approval.",  # no [n] citation
            "The sandbox limits the workspace.",
        ])
        run = run_suite(self.suite, backend=backend)
        self.assertEqual(run.status, "failed")
        self.assertEqual(run.metrics["passed"], 1)
        flagged = run.results.get(case__name="cites policy")
        self.assertFalse(flagged.passed)
        self.assertIn("cite", flagged.notes)
        self.assertGreaterEqual(run.metrics["hallucination_flags"], 1)

    def test_latency_budget_is_enforced(self) -> None:
        case = EvalCase.objects.create(
            suite=self.suite,
            name="strict latency",
            prompt="quick",
            expected_contains="",
            expect_citation=False,
            max_latency_ms=1,
        )
        run = run_suite(self.suite, backend=ScriptedBackend(["ok", "ok", "ok"]))
        result = run.results.get(case=case)
        self.assertEqual(result.passed, result.latency_ms <= 1, "with a 1ms budget only sub-millisecond answers may pass")
        if not result.passed and result.latency_ms > 1:
            self.assertIn("latency", result.notes)
