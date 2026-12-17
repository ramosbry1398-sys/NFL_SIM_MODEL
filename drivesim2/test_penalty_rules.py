import pytest

from game_state import GameState
from penalty_rules import PenaltyResolutionError, resolve_penalty


def state(**changes):
    values = dict(home_team="HOME", away_team="AWAY", possession="HOME",
                  yardline_100=80, down=2, distance=7)
    values.update(changes)
    return GameState(**values)


def row(**changes):
    values = dict(penalty_team="HOME", penalty_type="Holding",
                  penalty_yards=10, penalty_declined=0, penalty_offsetting=0,
                  penalty_no_play=1, penalty_first_down=0)
    values.update(changes)
    return values


def test_offensive_penalty_moves_back_and_replays_down():
    result = resolve_penalty(state(), row(), 5)
    assert (result.next_yardline_100, result.next_down, result.next_distance) == (90, 2, 7)
    assert result.event_type == "penalty"


def test_defensive_penalty_moves_forward_and_can_award_first_down():
    result = resolve_penalty(state(yardline_100=20), row(penalty_team="AWAY",
                            penalty_first_down=1), 4)
    assert (result.next_yardline_100, result.next_down, result.next_distance) == (10, 1, 10)


@pytest.mark.parametrize("flags", [
    {"penalty_declined": 1},
    {"penalty_offsetting": 1},
])
def test_declined_or_offsetting_penalty_replays_down_without_enforcement(flags):
    result = resolve_penalty(state(), row(**flags), 3)
    assert (result.next_yardline_100, result.next_down, result.next_distance) == (80, 2, 7)


def test_no_play_flag_does_not_suppress_accepted_penalty_enforcement():
    result = resolve_penalty(state(), row(penalty_no_play=1), 3)
    assert result.next_yardline_100 == 90


def test_half_distance_is_capped_near_goal_line():
    result = resolve_penalty(state(yardline_100=2, distance=2), row(penalty_team="AWAY",
                            penalty_yards=15), 2)
    assert result.next_yardline_100 == 1


def test_missing_penalty_team_or_yards_fails_closed():
    with pytest.raises(PenaltyResolutionError, match="penalty_team"):
        resolve_penalty(state(), row(penalty_team=None), 2)
    with pytest.raises(PenaltyResolutionError, match="penalty_yards"):
        resolve_penalty(state(), row(penalty_yards=None), 2)


def test_conflicting_flags_fail_closed():
    with pytest.raises(PenaltyResolutionError, match="both declined and offsetting"):
        resolve_penalty(state(), row(penalty_declined=1, penalty_offsetting=1), 2)


def test_offensive_penalty_at_own_goal_line_fails_closed():
    with pytest.raises(PenaltyResolutionError, match="safety"):
        resolve_penalty(state(yardline_100=100, distance=1), row(), 2)


def test_offensive_penalty_that_reaches_own_goal_line_fails_closed():
    with pytest.raises(PenaltyResolutionError, match="safety"):
        resolve_penalty(state(yardline_100=99, distance=1), row(), 2)


def test_defensive_penalty_at_opponent_goal_line_fails_closed():
    with pytest.raises(PenaltyResolutionError, match="fractional-yard"):
        resolve_penalty(state(yardline_100=1, distance=1), row(penalty_team="AWAY"), 2)
