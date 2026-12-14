import pytest

from game_state import GameState
from play_executor import PlayExecutor


def make_state(**changes):
    values = {"home_team": "HOME", "away_team": "AWAY", "possession": "HOME"}
    values.update(changes)
    return GameState(**values)


def test_run_resolves_one_play_and_returns_updated_state():
    state = make_state()
    result = PlayExecutor(seed=7).resolve(state, "run", elapsed_seconds=6)
    assert result.action == "run"
    assert result.outcome in {"run", "fumble"}
    assert result.state.seconds_remaining == 894
    assert result.state.plays_in_drive in {0, 1}
    assert state.seconds_remaining == 900


def test_pass_resolves_one_play():
    result = PlayExecutor(seed=11).resolve(
        make_state(), "pass", elapsed_seconds=8
    )
    assert result.outcome in {"complete", "incomplete", "sack", "interception"}
    assert result.state.seconds_remaining == 892


def test_fourth_down_failure_changes_possession():
    state = make_state(down=4, distance=8, yardline_100=50)
    result = PlayExecutor(seed=3).resolve(state, "run", elapsed_seconds=5)
    if result.yards_gained < 8 or result.outcome == "fumble":
        assert result.state.possession == "AWAY"


def test_invalid_action_is_rejected():
    with pytest.raises(ValueError, match="run.*pass"):
        PlayExecutor().resolve(make_state(), "punt")


def test_elapsed_time_cannot_cross_period_boundary():
    state = make_state(seconds_remaining=2)
    with pytest.raises(ValueError, match="period boundary"):
        PlayExecutor().resolve(state, "run", elapsed_seconds=3)
