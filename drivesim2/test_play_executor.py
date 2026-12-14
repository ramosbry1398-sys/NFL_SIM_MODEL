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


def test_positive_gain_near_goal_line_keeps_intermediate_state_valid():
    state = make_state(yardline_100=5, distance=5)
    result = PlayExecutor(seed=0).resolve(state, "run", elapsed_seconds=4)

    assert result.yards_gained == 4
    assert result.state.yardline_100 == 1
    assert result.state.distance == 1


def test_invalid_action_is_rejected():
    with pytest.raises(ValueError, match="run.*pass"):
        PlayExecutor().resolve(make_state(), "punt")


def test_play_clock_stops_at_period_expiry():
    state = make_state(seconds_remaining=2)
    result = PlayExecutor().resolve(state, "run", elapsed_seconds=3)
    assert result.state.seconds_remaining == 0
