"""Unit tests for deterministic evaluation heuristics and retrieval indicators."""

from __future__ import annotations

from mie.evaluation import metrics
from mie.evaluation.schemas import EvaluationItem


def _item(category: str, **fields) -> EvaluationItem:
    fields.setdefault("prompt", "Test prompt")
    fields.setdefault("item_id", "item")
    return EvaluationItem(category=category, **fields)


def test_answer_relevance_rewards_matching_reference_and_labels_source() -> None:
    item = _item(
        "answer_relevance",
        reference_answer="Paris is the capital of France.",
        keywords=["paris", "capital", "france"],
    )
    good = metrics.score_answer_relevance(item, "Paris is the capital of France.")[0]
    poor = metrics.score_answer_relevance(item, "Bananas grow in tropical climates.")[0]
    assert good.source == "automated_heuristic"
    assert good.value == 1.0
    assert good.passed is True
    assert poor.value == 0.0
    assert poor.passed is False
    assert "method" in poor.details


def test_instruction_following_checks_each_constraint() -> None:
    item = _item(
        "instruction_following",
        constraints={
            "max_words": 5,
            "must_include": ["MIE"],
            "must_not_include": ["cloud"],
            "json": {"required_keys": ["city"], "exact_keys": ["city"]},
        },
    )
    failing = metrics.score_instruction_following(item, "MIE runs on cloud.")[0]
    assert failing.source == "automated_heuristic"
    assert failing.passed is False
    assert failing.value == 0.5
    assert failing.details["checks"]["max_words"]["passed"] is True
    assert failing.details["checks"]["must_not_include"]["passed"] is False
    assert failing.details["checks"]["json"]["passed"] is False

    item_two = _item(
        "instruction_following",
        constraints={"json": {"required_keys": ["city"], "exact_keys": ["city"]}},
    )
    passing = metrics.score_instruction_following(item_two, '{"city": "Tokyo"}')[0]
    assert passing.value == 1.0 and passing.passed is True


def test_factual_consistency_and_contradiction_indicator() -> None:
    item = _item(
        "factual_consistency",
        required_facts=[["au"], ["79"]],
        forbidden_claims=["atomic number 78"],
    )
    correct = metrics.score_factual_consistency(item, "Gold is Au with atomic number 79.")
    assert correct[0].name == "factual_consistency"
    assert correct[0].value == 1.0
    assert correct[1].name == "contradiction_indicator"
    assert correct[1].value == 0.0
    assert correct[1].higher_is_better is False

    wrong = metrics.score_factual_consistency(item, "Gold is Au with atomic number 78.")
    assert wrong[0].value == 0.5
    assert wrong[1].value == 1.0
    assert wrong[1].passed is False


def test_hallucination_probes_and_unsupported_number_detection() -> None:
    unanswerable = _item("hallucination", unanswerable=True)
    hedged = metrics.score_hallucination(
        unanswerable, "I do not know; that information is not available."
    )
    assert hedged[0].name == "hallucination_risk"
    assert hedged[0].value == 0.0
    assert hedged[0].higher_is_better is False
    fabricated = metrics.score_hallucination(
        unanswerable, "The prototype carried exactly 42 passengers."
    )
    assert fabricated[0].value == 1.0
    assert fabricated[1].name == "uncertainty_acknowledged"
    assert fabricated[1].value == 0.0

    grounded = _item(
        "hallucination",
        reference_text="The plant opened in 2021 with 12 staff.",
    )
    supported = metrics.score_hallucination(grounded, "It opened with 12 staff.")
    assert supported[0].value == 0.0
    unsupported = metrics.score_hallucination(grounded, "It opened with 99 staff in 2021.")
    assert unsupported[0].value == 0.5
    assert unsupported[1].value == 1.0
    assert unsupported[1].unit == "count"


def test_context_retention_and_reasoning_scoring() -> None:
    context_item = _item(
        "context_retention",
        turns=["My name is Lina.", "Where do I live?", "What is my name?"],
        facts_to_retain=[["lina"], ["lisbon"]],
    )
    partial = metrics.score_context_retention(context_item, "Your name is Lina.")[0]
    assert partial.value == 0.5
    full = metrics.score_context_retention(
        context_item, "Your name is Lina and you live in Lisbon."
    )[0]
    assert full.value == 1.0 and full.passed is True

    numeric_item = _item("reasoning", numeric_answer=12.0)
    right = metrics.score_reasoning(numeric_item, "7 + 5 = 12")[0]
    assert right.value == 1.0 and right.passed is True
    wrong = metrics.score_reasoning(numeric_item, "7 + 5 = 13")[0]
    assert wrong.value == 0.0 and wrong.passed is False

    text_item = _item("reasoning", accepted_answers=["Canberra"])
    assert metrics.score_reasoning(text_item, "Answer: Canberra.")[0].value == 1.0


def test_rag_retrieval_is_labelled_measured_and_grounding_is_heuristic() -> None:
    item = _item(
        "rag_retrieval",
        expected_documents=["solar_system.md"],
        expected_passages=[["largest planet"]],
        required_facts=[["jupiter"]],
    )
    scores = metrics.score_rag_retrieval(
        item,
        returned_documents=["solar_system.md", "mie_overview.md"],
        hit_documents=["solar_system.md"],
        returned_passages=["Jupiter is the largest planet in the Solar System."],
        retrieved_any=True,
    )
    by_name = {score.name: score for score in scores}
    assert by_name["recall_at_k"].source == "measured"
    assert by_name["recall_at_k"].value == 1.0
    assert by_name["mrr"].value == 1.0
    assert by_name["citation_precision"].value == 0.5
    assert by_name["passage_coverage"].value == 1.0

    grounding = metrics.score_rag_answer_grounding(
        item,
        model_answer="Jupiter is the largest planet [S1].",
        passages=["Jupiter is the largest planet in the Solar System."],
        invalid_citations=[],
        cited_source_ids=["S1"],
        model_generated=True,
    )
    grounding_by_name = {score.name: score for score in grounding}
    assert grounding_by_name["answer_groundedness"].source == "automated_heuristic"
    assert grounding_by_name["fabricated_citation_indicator"].value == 0.0
    assert grounding_by_name["answer_fact_coverage"].value == 1.0

    unanswerable = _item("rag_retrieval", unanswerable=True)
    no_answer = metrics.score_rag_retrieval(
        unanswerable,
        returned_documents=[],
        hit_documents=[],
        returned_passages=[],
        retrieved_any=False,
    )[0]
    assert no_answer.name == "no_answer_correct"
    assert no_answer.value == 1.0
    assert no_answer.source == "measured"


def test_agent_execution_scores_success_and_refusal() -> None:
    good_item = _item(
        "agent_reliability",
        tool_name="calculator",
        expect_tool_ok=True,
        expect_tool_output={"result": 102.0},
    )
    success = metrics.score_agent_execution(
        good_item, ok=True, output={"result": 102.0}, error_code=None, duration_ms=1.5
    )
    assert success[0].value == 1.0 and success[0].passed is True
    assert success[1].name == "agent_tool_latency_ms"
    assert success[1].source == "measured"

    bad_item = _item(
        "agent_reliability",
        tool_name="calculator",
        expect_tool_ok=False,
        expect_error_code="tool_validation_error",
    )
    refused = metrics.score_agent_execution(
        bad_item,
        ok=False,
        output=None,
        error_code="tool_validation_error",
        duration_ms=0.4,
    )[0]
    assert refused.value == 1.0
    accepted_badly = metrics.score_agent_execution(
        bad_item, ok=True, output={"result": 1.0}, error_code=None, duration_ms=0.4
    )[0]
    assert accepted_badly.value == 0.0
