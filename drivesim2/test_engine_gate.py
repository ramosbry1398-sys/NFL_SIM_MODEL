"""Structural and runtime gate for the current DriveSim 2 connected core.

This gate intentionally does not import, compile, or execute the recovered
legacy engine. It verifies that the independent empirical game path is
importable and that its strict scrimmage adapter resolves a supported event.
"""
from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORE_MODULES = (
    "drivesim2_empirical",
    "empirical_game_factory",
    "empirical_phase_resolver",
    "empirical_scrimmage_resolver",
    "event_transitions",
    "game_loop",
    "game_model_context",
    "game_state",
    "scrimmage_outcome_adapter",
)


def test_connected_core_imports():
    modules = {name: importlib.import_module(name) for name in CORE_MODULES}
    assert hasattr(modules["empirical_game_factory"], "build_empirical_game_bundle_from_tables")
    assert hasattr(modules["game_loop"], "EmpiricalGameLoop")
    assert hasattr(modules["empirical_scrimmage_resolver"], "EmpiricalScrimmageResolver")
    assert hasattr(modules["empirical_phase_resolver"], "EmpiricalPhaseResolver")


def test_connected_core_does_not_import_legacy_engine():
    forbidden = {"drivesim2_engine", "engine_artifact"}
    for name in CORE_MODULES:
        tree = ast.parse((ROOT / f"{name}.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden), f"{name} imports legacy modules: {imported & forbidden}"


def test_supported_scrimmage_transition_smoke():
    from game_state import GameState
    from scrimmage_outcome_adapter import resolve_scrimmage_outcome

    state = GameState(
        home_team="HOME",
        away_team="AWAY",
        possession="HOME",
        down=1,
        distance=10,
        yardline_100=75,
    )
    row = {
        "yards_gained": 5,
        "rush_attempt": 1,
        "rusher_player_id": "RB1",
        "rush_touchdown": 0,
        "pass_touchdown": 0,
        "touchdown": 0,
        "interception": 0,
        "fumble_lost": 0,
        "safety": 0,
    }
    result = resolve_scrimmage_outcome(state, row, "run", 7)
    assert result.event_type == "scrimmage"
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 70
    assert result.next_down == 2
    assert result.next_distance == 5
    assert result.elapsed_seconds == 7


if __name__ == "__main__":
    test_connected_core_imports()
    test_connected_core_does_not_import_legacy_engine()
    test_supported_scrimmage_transition_smoke()
    print("DRIVESIM 2 CONNECTED CORE GATE: PASS")
