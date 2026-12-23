"""Use installed weights with an isolated registry for live inference tests."""

import os
import sqlite3
from contextlib import closing

import pytest

from mie.config.settings import Settings
from mie.inference.engine import InferenceEngine
from mie.inference.llamacpp import build_backend
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelManager


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    if os.environ.get("MIE_RUN_INTEGRATION") != "1":
        pytest.skip("set MIE_RUN_INTEGRATION=1 to run real-model integration tests")
    backend, reason = build_backend()
    if reason is not None:
        pytest.skip(f"llama.cpp runtime unavailable: {reason}")

    local = Settings()
    if not local.database_path.is_file():
        pytest.skip("no local model registry")
    settings = local.model_copy(
        update={
            "data_dir": tmp_path_factory.mktemp("real-model"),
            "model_dir": local.model_directory,
        }
    )
    # Loading and unloading modify registry rows. Leave the running server untouched.
    with (
        closing(sqlite3.connect(local.database_path.as_uri() + "?mode=ro", uri=True)) as source,
        closing(sqlite3.connect(settings.database_path)) as target,
    ):
        source.backup(target)

    manager = ModelManager(settings)
    manager.reconcile_runtime()
    for model in manager.list_models().models:
        if model.installed and model.state == ModelState.ERROR:
            manager.verify(model.model_id)
    installed = [
        model for model in manager.list_models().models if model.state == ModelState.INSTALLED
    ]
    if not installed:
        pytest.skip(f"no installed model under {settings.model_directory}")
    engine = InferenceEngine(settings, manager, backend)
    manager.loader = engine
    model_id = installed[0].model_id
    manager.load(model_id)
    try:
        yield engine, manager, model_id
    finally:
        manager.unload(model_id)
