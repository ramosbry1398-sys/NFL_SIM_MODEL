import pytest

from game_state import (
    GameState, GameStateError, advance_ball, advance_clock, advance_period,
    award_points, consume_play_clock, finish_game, opponent_of, record_scrimmage_play,
    start_new_drive,
)


def _state(**changes):
    values = dict(home_team="HOME", away_team="AWAY", possession="HOME")
    values.update(changes)
    return GameState(**values)


def test_initial_state_and_team_opponent_are_explicit():
    state = _state()
    assert (state.period, state.seconds_remaining, state.down, state.distance) == (1, 900, 1, 10)
    assert opponent_of(state, "HOME") == "AWAY"
    assert opponent_of(state, "AWAY") == "HOME"
    with pytest.raises(GameStateError, match="not part"):
        opponent_of(state, "OTHER")


def test_clock_consumption_is_pure_and_cannot_cross_period():
    state = _state(seconds_remaining=37)
    updated = advance_clock(state, 12)
    assert updated.seconds_remaining == 25
    assert state.seconds_remaining == 37
    assert advance_clock(state, 37).seconds_remaining == 0
    with pytest.raises(GameStateError, match="cross a period"):
        advance_clock(state, 38)


def test_ball_coordinate_and_signed_yardage():
    state = _state(yardline_100=42)
    assert advance_ball(state, 7).yardline_100 == 35
    assert advance_ball(state, -4).yardline_100 == 46
    with pytest.raises(GameStateError, match="goal line"):
        advance_ball(state, 42)


def test_first_down_resets_down_and_distance_and_counts_play():
    state = _state(down=2, distance=6, yardline_100=40, plays_in_drive=3)
    updated = record_scrimmage_play(state, 8, 6)
    assert (updated.yardline_100, updated.down, updated.distance) == (32, 1, 10)
    assert updated.plays_in_drive == 4
    assert updated.seconds_remaining == 894


def test_short_gain_advances_down_and_reduces_distance():
    state = _state(down=2, distance=7, yardline_100=50)
    updated = record_scrimmage_play(state, 3, 5)
    assert (updated.yardline_100, updated.down, updated.distance) == (47, 3, 4)


def test_failed_fourth_down_flips_possession_and_mirrors_spot():
    state = _state(down=4, distance=3, yardline_100=40, drive_id=8, plays_in_drive=5)
    updated = record_scrimmage_play(state, 1, 4)
    assert updated.possession == "AWAY"
    assert updated.yardline_100 == 61
    assert (updated.down, updated.distance, updated.drive_id, updated.plays_in_drive) == (1, 10, 9, 0)


def test_exact_line_to_gain_on_fourth_down_converts():
    state = _state(down=4, distance=3, yardline_100=40)
    updated = record_scrimmage_play(state, 3, 4)
    assert updated.possession == "HOME"
    assert (updated.down, updated.distance, updated.yardline_100) == (1, 10, 37)


def test_new_drive_requires_explicit_valid_possession_and_spot():
    state = _state(plays_in_drive=6)
    updated = start_new_drive(state, "AWAY", 75)
    assert updated.possession == "AWAY"
    assert (updated.down, updated.distance, updated.drive_id, updated.plays_in_drive) == (1, 10, 2, 0)
    with pytest.raises(GameStateError):
        start_new_drive(state, "OTHER", 75)
    with pytest.raises(GameStateError, match="yardline_100"):
        start_new_drive(state, "AWAY", 0)


def test_scoring_updates_only_the_score_and_does_not_assume_kickoff():
    state = _state()
    updated = award_points(state, "AWAY", 6)
    assert (updated.home_score, updated.away_score) == (0, 6)
    assert updated.possession == state.possession
    assert updated.yardline_100 == state.yardline_100
    with pytest.raises(GameStateError, match="one scoring event"):
        award_points(state, "HOME", 7)


def test_period_advances_only_at_zero_and_regulation_end_is_explicit():
    state = _state(period=2, seconds_remaining=0)
    updated = advance_period(state)
    assert (updated.period, updated.seconds_remaining) == (3, 900)
    final_period = advance_period(_state(
        period=4, seconds_remaining=0, home_score=10, away_score=7
    ))
    assert final_period.game_over is True
    overtime = advance_period(_state(period=4, seconds_remaining=0, home_score=10, away_score=10))
    assert (overtime.period, overtime.seconds_remaining) == (5, 600)
    assert overtime.overtime_first_possession == "HOME"
    assert not overtime.game_over
    with pytest.raises(GameStateError, match="while time remains"):
        advance_period(_state(period=1, seconds_remaining=1))


def test_finish_game_is_explicit_and_terminal():
    finished = finish_game(_state())
    assert finished.game_over
    with pytest.raises(GameStateError, match="after game_over"):
        advance_clock(finished, 1)


@pytest.mark.parametrize("kwargs", [
    {"period": 0}, {"period": 6}, {"seconds_remaining": 901},
    {"down": 0}, {"down": 5}, {"distance": 0},
    {"yardline_100": 101}, {"yardline_100": 0}, {"distance": 11, "yardline_100": 10},
    {"possession": "OTHER"},
    {"home_score": -1}, {"drive_id": 0}, {"plays_in_drive": -1},
])
def test_invalid_game_states_fail_closed(kwargs):
    with pytest.raises(GameStateError):
        _state(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"period": 1.5}, {"seconds_remaining": True}, {"home_score": 3.0},
    {"down": 2.0}, {"distance": False}, {"yardline_100": 50.5},
    {"drive_id": True}, {"plays_in_drive": 1.2}, {"game_over": 1},
])
def test_non_integer_or_non_boolean_state_fields_fail_closed(kwargs):
    with pytest.raises(GameStateError):
        _state(**kwargs)


def test_boolean_points_are_not_accepted_as_integer_scores():
    with pytest.raises(GameStateError, match="one scoring event"):
        award_points(_state(), "HOME", True)



def test_play_clock_saturates_at_period_expiry_and_reports_expiration():
    state = _state(seconds_remaining=2)
    updated, expired = consume_play_clock(state, 5)
    assert updated.seconds_remaining == 0
    assert expired is True
    assert state.seconds_remaining == 2


def test_play_clock_reports_exact_expiration():
    updated, expired = consume_play_clock(_state(seconds_remaining=5), 5)
    assert updated.seconds_remaining == 0
    assert expired is True


def test_play_clock_preserves_remaining_time_before_expiration():
    updated, expired = consume_play_clock(_state(seconds_remaining=5), 3)
    assert updated.seconds_remaining == 2
    assert expired is False


@pytest.mark.parametrize("seconds", [-1, 1.5, True])
def test_play_clock_rejects_invalid_elapsed_seconds(seconds):
    with pytest.raises(GameStateError):
        consume_play_clock(_state(seconds_remaining=5), seconds)


def test_play_clock_cannot_start_after_period_expiry():
    with pytest.raises(GameStateError, match="after the period clock"):
        consume_play_clock(_state(seconds_remaining=0), 1)

def test_overtime_clock_has_ten_minute_limit_and_tie_at_expiry_ends_game():
    overtime = advance_period(_state(period=4, seconds_remaining=0, home_score=7, away_score=7))
    assert overtime.period == 5 and overtime.seconds_remaining == 600
    expired = advance_clock(overtime, 600)
    final = advance_period(expired)
    assert final.game_over
    assert final.home_score == final.away_score == 7


def test_overtime_possession_completion_requires_explicit_teams_in_order():
    from game_state import complete_overtime_possession
    from dataclasses import replace
    overtime = advance_period(_state(period=4, seconds_remaining=0, home_score=7, away_score=7))
    with pytest.raises(GameStateError, match="opening receiving team"):
        complete_overtime_possession(overtime, "AWAY")
    with pytest.raises(GameStateError, match="belong to this game"):
        complete_overtime_possession(overtime, "OTHER")
    first_done = complete_overtime_possession(overtime, "HOME")
    assert first_done.overtime_first_possession_complete
    with pytest.raises(GameStateError, match="other team"):
        complete_overtime_possession(first_done, "HOME")
    second_turn = replace(first_done, possession="AWAY")
    both_done = complete_overtime_possession(second_turn, "AWAY")
    assert both_done.overtime_second_possession_complete
    with pytest.raises(GameStateError, match="already complete"):
        complete_overtime_possession(both_done, "AWAY")


def test_overtime_metadata_and_clock_validation():
    with pytest.raises(GameStateError, match="600"):
        _state(period=5, seconds_remaining=601)
    with pytest.raises(GameStateError, match="only valid"):
        _state(period=4, overtime_first_possession="HOME")
    with pytest.raises(GameStateError, match="before the first"):
        _state(period=5, seconds_remaining=600, overtime_second_possession_complete=True)
    with pytest.raises(GameStateError, match="require an opening possession"):
        _state(period=5, seconds_remaining=600, overtime_first_possession_complete=True)
