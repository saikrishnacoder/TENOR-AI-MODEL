"""Lifecycle state machine and its persisted transitions."""

from __future__ import annotations

from pathlib import Path

import pytest

from mie.core.exceptions import ModelLifecycleError
from mie.models.lifecycle import (
    ALLOWED_TRANSITIONS,
    ModelLifecycle,
    ModelState,
    can_transition,
    ensure_transition,
)
from mie.models.registry import ModelRegistry


@pytest.fixture()
def lifecycle(tmp_path: Path) -> ModelLifecycle:
    registry = ModelRegistry(tmp_path / "lifecycle.db")
    registry.initialize()
    return ModelLifecycle(registry)


def test_every_state_has_a_transition_entry() -> None:
    assert set(ALLOWED_TRANSITIONS) == set(ModelState)


def test_same_state_is_a_no_op_and_forward_moves_are_allowed() -> None:
    assert can_transition(ModelState.INSTALLED, ModelState.INSTALLED)
    assert can_transition(ModelState.NOT_INSTALLED, ModelState.DOWNLOADING)
    assert can_transition(ModelState.DOWNLOADING, ModelState.INSTALLED)
    assert can_transition(ModelState.INSTALLED, ModelState.LOADING)
    assert can_transition(ModelState.LOADING, ModelState.READY)
    assert can_transition(ModelState.READY, ModelState.UNLOADING)
    assert can_transition(ModelState.UNLOADING, ModelState.INSTALLED)


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (ModelState.NOT_INSTALLED, ModelState.READY),
        (ModelState.NOT_INSTALLED, ModelState.INSTALLED),
        (ModelState.DOWNLOADING, ModelState.READY),
        (ModelState.INSTALLED, ModelState.READY),
        (ModelState.READY, ModelState.LOADING),
        (ModelState.READY, ModelState.DOWNLOADING),
        (ModelState.UNLOADING, ModelState.READY),
    ],
)
def test_illegal_moves_are_rejected(current: ModelState, target: ModelState) -> None:
    with pytest.raises(ModelLifecycleError) as excinfo:
        ensure_transition("tiny", current, target)
    assert excinfo.value.code == "model_lifecycle_error"
    assert excinfo.value.details == {
        "model_id": "tiny",
        "current": current.value,
        "target": target.value,
    }


def test_transitions_and_progress_are_persisted(lifecycle: ModelLifecycle) -> None:
    assert lifecycle.current("tiny") is ModelState.NOT_INSTALLED
    lifecycle.transition("tiny", ModelState.DOWNLOADING, detail="start", downloaded=0, total=100)
    lifecycle.progress("tiny", 40, 100)
    row = lifecycle.row("tiny")
    assert row["state"] == "downloading"
    assert row["bytes_downloaded"] == 40
    lifecycle.transition("tiny", ModelState.INSTALLED, detail="done")
    assert lifecycle.current("tiny") is ModelState.INSTALLED
    # A detail-only update keeps the counters.
    lifecycle.transition("tiny", ModelState.INSTALLED, detail="still done")
    assert lifecycle.row("tiny")["bytes_downloaded"] == 40


def test_reset_returns_a_model_to_not_installed(lifecycle: ModelLifecycle) -> None:
    lifecycle.transition("tiny", ModelState.DOWNLOADING)
    lifecycle.reset("tiny")
    assert lifecycle.current("tiny") is ModelState.NOT_INSTALLED
    assert lifecycle.row("tiny") is None


def test_interrupted_operations_become_errors(lifecycle: ModelLifecycle) -> None:
    for model_id in ("a", "b", "c"):
        lifecycle.transition(model_id, ModelState.DOWNLOADING)
        lifecycle.transition(model_id, ModelState.INSTALLED)
    lifecycle.transition("b", ModelState.LOADING)
    lifecycle.transition("c", ModelState.LOADING)
    lifecycle.transition("c", ModelState.READY)
    lifecycle.transition("c", ModelState.UNLOADING)
    lifecycle.transition("d", ModelState.DOWNLOADING)
    lifecycle.transition("d", ModelState.INSTALLED)

    recovered = lifecycle.recover_interrupted()

    assert sorted(recovered) == ["b", "c"]
    for model_id in recovered:
        assert lifecycle.current(model_id) is ModelState.ERROR
        assert "interrupted" in lifecycle.row(model_id)["detail"]
    assert lifecycle.current("a") is ModelState.INSTALLED
    assert lifecycle.current("d") is ModelState.INSTALLED
