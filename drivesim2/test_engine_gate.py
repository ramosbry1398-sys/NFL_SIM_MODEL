"""DriveSim 2 structural and runtime gate tests.

These tests intentionally run with no notebook state and no external model/data.
They verify that the persisted engine is importable, configurable, and executable
before any research assets are injected.
"""
from __future__ import annotations

import importlib.util
import py_compile
import sys
from pathlib import Path

ENGINE = Path(__file__).with_name("drivesim2_engine_original.py")


def load_engine():
    spec = importlib.util.spec_from_file_location("drivesim2_engine_test", ENGINE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_compile():
    py_compile.compile(str(ENGINE), doraise=True)


def test_required_interface():
    m = load_engine()
    for name in ("GameState", "DriveSim2", "RULES", "configure_engine"):
        assert hasattr(m, name), name
    for name in (
        "run", "execute_play", "model_action", "sample_outcome",
        "choose_qb", "choose_rusher", "choose_receiver",
    ):
        assert hasattr(m.DriveSim2, name), name


def test_import_has_no_notebook_dependencies():
    m = load_engine()
    assert m.play_model is None
    assert m.players_df.empty
    assert m.OUTCOME_GROUPS == {}
    assert m.GLOBAL_OUTCOME_GROUPS == {}


def test_configure_and_run_without_assets():
    m = load_engine()
    m.configure_engine()
    sim = m.DriveSim2("HOME", "AWAY", seed=20261117)
    result = sim.run()
    assert result["home_team"] == "HOME"
    assert result["away_team"] == "AWAY"
    assert result["plays"] > 0
    assert result["drives"] > 0
    assert result["home_score"] >= 0
    assert result["away_score"] >= 0


if __name__ == "__main__":
    test_compile()
    test_required_interface()
    test_import_has_no_notebook_dependencies()
    test_configure_and_run_without_assets()
    print("DRIVESIM 2 ENGINE GATE: PASS")
