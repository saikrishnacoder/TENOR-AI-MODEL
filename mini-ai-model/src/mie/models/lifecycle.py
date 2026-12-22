"""Model lifecycle: the states a model passes through and the legal moves.

States (as required by the product spec): ``not_installed``, ``downloading``,
``installed``, ``loading``, ``ready``, ``unloading``, ``error``.

Illegal moves raise :class:`ModelLifecycleError` instead of silently
overwriting the state, so a failed download can never leave a model looking
installed. A move to the current state is a no-op and allowed.
"""

from __future__ import annotations

import threading
from enum import StrEnum

from mie.core.exceptions import ModelLifecycleError
from mie.models.registry import ModelRegistry, utc_timestamp


class ModelState(StrEnum):
    NOT_INSTALLED = "not_installed"
    DOWNLOADING = "downloading"
    INSTALLED = "installed"
    LOADING = "loading"
    READY = "ready"
    UNLOADING = "unloading"
    ERROR = "error"


ALLOWED_TRANSITIONS: dict[ModelState, frozenset[ModelState]] = {
    ModelState.NOT_INSTALLED: frozenset({ModelState.DOWNLOADING}),
    ModelState.DOWNLOADING: frozenset(
        {ModelState.INSTALLED, ModelState.NOT_INSTALLED, ModelState.ERROR}
    ),
    ModelState.INSTALLED: frozenset(
        {ModelState.LOADING, ModelState.DOWNLOADING, ModelState.NOT_INSTALLED, ModelState.ERROR}
    ),
    ModelState.LOADING: frozenset({ModelState.READY, ModelState.INSTALLED, ModelState.ERROR}),
    ModelState.READY: frozenset({ModelState.UNLOADING, ModelState.ERROR}),
    ModelState.UNLOADING: frozenset({ModelState.INSTALLED, ModelState.ERROR}),
    ModelState.ERROR: frozenset(
        {ModelState.DOWNLOADING, ModelState.NOT_INSTALLED, ModelState.INSTALLED}
    ),
}

TERMINAL_PROGRESS_STATES = frozenset(
    {ModelState.NOT_INSTALLED, ModelState.INSTALLED, ModelState.READY}
)


def can_transition(current: ModelState, target: ModelState) -> bool:
    if current == target:
        return True
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


def ensure_transition(model_id: str, current: ModelState, target: ModelState) -> None:
    if not can_transition(current, target):
        raise ModelLifecycleError(
            f"cannot move model {model_id!r} from {current.value} to {target.value}",
            model_id=model_id,
            current=current.value,
            target=target.value,
        )


class ModelLifecycle:
    """Thread-safe state store backed by the SQLite registry."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self._lock = threading.RLock()

    def current(self, model_id: str) -> ModelState:
        row = self.registry.state(model_id)
        if row is None:
            return ModelState.NOT_INSTALLED
        return ModelState(row["state"])

    def row(self, model_id: str):
        return self.registry.state(model_id)

    def transition(
        self,
        model_id: str,
        target: ModelState,
        *,
        detail: str | None = None,
        downloaded: int | None = None,
        total: int | None = None,
    ) -> ModelState:
        with self._lock:
            current = self.current(model_id)
            ensure_transition(model_id, current, target)
            self.registry.set_state(
                model_id,
                target.value,
                detail=detail,
                bytes_downloaded=downloaded,
                total_bytes=total,
            )
            return target

    def progress(self, model_id: str, downloaded: int, total: int) -> None:
        """Update download counters while staying in the downloading state."""
        with self._lock:
            self.registry.set_state(
                model_id,
                ModelState.DOWNLOADING.value,
                detail=f"downloading {downloaded} of {total} bytes",
                bytes_downloaded=downloaded,
                total_bytes=total,
            )

    def reset(self, model_id: str) -> None:
        with self._lock:
            self.registry.clear_state(model_id)

    def recover_interrupted(self) -> list[str]:
        """Mark downloads/loads cut off by a crash as errors; returns model ids."""
        recovered: list[str] = []
        rows = self.registry.states_in(
            (ModelState.DOWNLOADING.value, ModelState.LOADING.value, ModelState.UNLOADING.value)
        )
        with self._lock:
            for row in rows:
                model_id = row["model_id"]
                self.registry.set_state(
                    model_id,
                    ModelState.ERROR.value,
                    detail=(
                        f"interrupted during {row['state']} (process restarted at "
                        f"{utc_timestamp()})"
                    ),
                )
                recovered.append(model_id)
        return recovered
