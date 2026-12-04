import pytest

from game_state import GameState
from field_goal_outcome_adapter import FieldGoalOutcomeError, resolve_field_goal_outcome


def _state(**changes):
    values = {
        "home_team": "HOME", "away_team": "AWAY",
        "possession": "HOME", "yardline_100": 30,
        "down": 4, "distance": 5, "seconds_remaining": 120,
    }
    values.update(changes)
    return GameState(**values)


def test_made_field_goal_awards_three_and_enters_kickoff_phase():
    result = resolve_field_goal_outcome(
        _state(), {"field_goal_result": "good"}, elapsed_seconds=8
    )
    assert result.event_type == "field_goal"
    assert result.points_awarded == 3
    assert result.scoring_team == "HOME"
    assert result.next_possession == "HOME"
    assert result.next_phase == "kickoff"


@pytest.mark.parametrize("label", ["missed", "no_good"])
def test_missed_field_goal_requires_explicit_opponent_spot(label):
    with pytest.raises(FieldGoalOutcomeError, match="requires explicit opponent"):
        resolve_field_goal_outcome(
            _state(), {"field_goal_result": label}, elapsed_seconds=8
        )
    result = resolve_field_goal_outcome(
        _state(), {"field_goal_result": label}, elapsed_seconds=8,
        next_possession="AWAY", next_yardline_100=70,
    )
    assert result.points_awarded == 0
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 70
    assert result.next_phase == "scrimmage"


def test_blocked_field_goal_requires_explicit_return_resolution():
    with pytest.raises(FieldGoalOutcomeError, match="requires explicit opponent"):
        resolve_field_goal_outcome(
            _state(), {"field_goal_result": "blocked"}, elapsed_seconds=5
        )


def test_missed_field_goal_at_period_expiry_transitions_to_period_end():
    result = resolve_field_goal_outcome(
        _state(seconds_remaining=3),
        {"field_goal_result": "missed"},
        elapsed_seconds=10,
        next_possession="AWAY",
        next_yardline_100=70,
    )
    assert result.elapsed_seconds == 3
    assert result.next_phase == "period_end"


def test_made_field_goal_at_period_expiry_keeps_kickoff_pending():
    result = resolve_field_goal_outcome(
        _state(seconds_remaining=3),
        {"field_goal_result": "made"},
        elapsed_seconds=10,
    )
    assert result.elapsed_seconds == 3
    assert result.next_phase == "kickoff"


def test_overtime_field_goal_completes_current_offense_opportunity():
    made = resolve_field_goal_outcome(
        _state(period=5, overtime_first_possession="HOME"),
        {"field_goal_result": "good"}, elapsed_seconds=5,
    )
    missed = resolve_field_goal_outcome(
        _state(period=5, overtime_first_possession="HOME"),
        {"field_goal_result": "missed"}, elapsed_seconds=5,
        next_possession="AWAY", next_yardline_100=70,
    )
    assert made.overtime_opportunity_completed_by == "HOME"
    assert missed.overtime_opportunity_completed_by == "HOME"


def test_field_goal_adapter_rejects_unknown_result_and_invalid_spot():
    with pytest.raises(FieldGoalOutcomeError, match="unsupported"):
        resolve_field_goal_outcome(
            _state(), {"field_goal_result": "maybe"}, elapsed_seconds=5
        )
    with pytest.raises(FieldGoalOutcomeError, match="next_yardline_100"):
        resolve_field_goal_outcome(
            _state(), {"field_goal_result": "missed"}, elapsed_seconds=5,
            next_possession="AWAY", next_yardline_100=0,
        )



def test_field_goal_return_touchdown_requires_explicit_scoring_resolution():
    with pytest.raises(FieldGoalOutcomeError, match="return touchdown"):
        resolve_field_goal_outcome(
            _state(),
            {"field_goal_result": "blocked", "return_touchdown": 1},
            elapsed_seconds=5,
            next_possession="AWAY",
            next_yardline_100=70,
        )
