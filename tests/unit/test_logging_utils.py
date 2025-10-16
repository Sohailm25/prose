from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from src.utils.logging import WandbSettings, configure_logging, setup_wandb


def test_configure_logging_creates_handlers(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log"
    logger = configure_logging("prose", level=logging.INFO, log_file=log_file)
    logger.info("hello")

    assert log_file.exists()
    handler_types = {type(handler) for handler in logger.handlers}
    assert logging.FileHandler in handler_types
    assert logging.StreamHandler in handler_types

    # Second call should reuse handlers
    logger_again = configure_logging("prose", level=logging.DEBUG, log_file=log_file)
    assert logger_again is logger
    assert logger_again.level == logging.DEBUG


@pytest.mark.parametrize("enabled", [False, True])
def test_setup_wandb_handles_enabled_flag(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    init_called = {"value": False}

    class DummySettings:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class DummyWandb:
        @staticmethod
        def init(**kwargs):
            init_called["value"] = True
            return kwargs

        @staticmethod
        def finish():
            init_called["finished"] = True

        Settings = DummySettings

    monkeypatch.setitem(sys.modules, "wandb", DummyWandb())

    settings = WandbSettings(
        enabled=enabled,
        entity="test",
        project="proj",
        group=None,
        job_type="dev",
        mode="disabled",
        log_artifacts=False,
        tags=("unit",),
    )

    run = setup_wandb(settings=settings, config={"foo": "bar"})
    if enabled:
        assert init_called["value"]
        assert run is not None
    else:
        assert not init_called["value"]
        assert run is None
