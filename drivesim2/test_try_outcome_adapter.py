import pytest

from game_state import GameState
from try_outcome_adapter import TryOutcomeError, resolve_try_outcome


def _state(**changes):
    values = {
        "home_team": "HOME", "away_team": "AWAY",
        "possession": "HOME", "seconds_remaining": 0,
        "yardline_100": 85, "down": 1, "distance": 10,
    }
    values.update(changes)
    return GameState(**values)


@pytest.mark.parametrize("value,points", [
    ("good", 1), ("made", 1), ("missed", 0), ("blocked", 0),
])
def test_extra_point_result_maps_to_one_or_zero_points(value, points):
    result = resolve_try_outcome(_state(), {"extra_point_result": value}, "extra_point")
    assert result.points_awarded == points
    assert result.scoring_team == ("HOME" if points else None)
    assert result.elapsed_seconds == 0
    assert result.next_phase == "kickoff"


@pytest.mark.parametrize("value,points", [
    ("success", 2), ("successful", 2), ("failure", 0), ("failed", 0),
])
def test_two_point_result_maps_to_two_or_zero_points(value, points):
    result = resolve_try_outcome(
        _state(), {"two_point_conv_result": value}, "two_point"
    )
    assert result.points_awarded == points
    assert result.scoring_team == ("HOME" if points else None)
    assert result.elapsed_seconds == 0


@pytest.mark.parametrize("value", ["unknown", "", None, 3])
def test_try_adapter_rejects_unknown_result_labels(value):
    with pytest.raises(TryOutcomeError, match="unsupported|missing"):
        resolve_try_outcome(_state(), {"extra_point_result": value}, "extra_point")


def test_overtime_try_completes_current_offense_opportunity():
    result = resolve_try_outcome(
        _state(period=5, overtime_first_possession="HOME"),
        {"extra_point_result": "good"}, "extra_point",
    )
    assert result.overtime_opportunity_completed_by == "HOME"


def test_try_adapter_rejects_wrong_phase_type_and_missing_column():
    with pytest.raises(TryOutcomeError, match="try_type"):
        resolve_try_outcome(_state(), {"extra_point_result": "good"}, "kickoff")
    with pytest.raises(TryOutcomeError, match="missing extra_point_result"):
        resolve_try_outcome(_state(), {}, "extra_point")
