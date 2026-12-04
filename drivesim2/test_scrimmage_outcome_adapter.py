import pytest

from game_state import GameState
from scrimmage_outcome_adapter import ScrimmageOutcomeError, resolve_scrimmage_outcome


def _state(**changes):
    values = {
        "home_team": "HOME", "away_team": "AWAY",
        "possession": "HOME", "down": 1, "distance": 10,
        "yardline_100": 75,
    }
    values.update(changes)
    return GameState(**values)


def _row(**changes):
    row = {
        "yards_gained": 5,
        "pass_attempt": 1, "sack": 0, "complete_pass": 0,
        "interception": 0, "fumble_lost": 0,
        "pass_touchdown": 0, "rush_touchdown": 0, "touchdown": 0,
        "rush_attempt": 1, "rusher_player_id": "RB1",
    }
    row.update(changes)
    return row


def test_pass_play_resolves_short_gain_and_next_down():
    result = resolve_scrimmage_outcome(_state(), _row(), "pass", 6)
    assert result.event_type == "scrimmage"
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 70
    assert result.next_down == 2
    assert result.next_distance == 5
    assert result.elapsed_seconds == 6
    assert result.next_phase == "scrimmage"


def test_first_down_inside_red_zone_preserves_goal_to_go_distance():
    result = resolve_scrimmage_outcome(
        _state(down=3, distance=4, yardline_100=7),
        _row(yards_gained=5), "run", 4,
    )
    assert result.next_yardline_100 == 2
    assert result.next_down == 1
    assert result.next_distance == 2


def test_failed_fourth_down_transfers_possession_at_mirrored_spot():
    result = resolve_scrimmage_outcome(
        _state(down=4, distance=8, yardline_100=45),
        _row(yards_gained=3), "run", 7,
    )
    assert result.event_type == "turnover_on_downs"
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 58
    assert result.next_phase == "scrimmage"


def test_offensive_touchdown_moves_to_try_phase_and_awards_six():
    result = resolve_scrimmage_outcome(
        _state(yardline_100=12, distance=3),
        _row(
            pass_attempt=1, complete_pass=1,
            pass_touchdown=1, yards_gained=12,
        ),
        "pass", 9,
    )
    assert result.event_type == "touchdown"
    assert result.points_awarded == 6
    assert result.scoring_team == "HOME"
    assert result.next_yardline_100 == 85
    assert result.next_phase == "try"


def test_touchdown_on_last_play_still_requires_try():
    result = resolve_scrimmage_outcome(
        _state(seconds_remaining=3, yardline_100=3, distance=2),
        _row(rush_touchdown=1, yards_gained=3),
        "run", 12,
    )
    assert result.elapsed_seconds == 3
    assert result.next_phase == "try"


def test_ordinary_play_clips_clock_and_ends_period():
    result = resolve_scrimmage_outcome(
        _state(seconds_remaining=3),
        _row(yards_gained=2), "run", 12,
    )
    assert result.elapsed_seconds == 3
    assert result.next_phase == "period_end"


@pytest.mark.parametrize("flags,message", [
    ({"interception": 1}, "interception return spot"),
    ({"fumble_lost": 1}, "fumble recovery team"),
    ({"safety": 1}, "safety spot"),
    ({"touchdown": 1}, "generic touchdown flag"),
])
def test_unresolved_terminal_events_fail_closed(flags, message):
    with pytest.raises(ScrimmageOutcomeError, match=message):
        resolve_scrimmage_outcome(_state(), _row(**flags), "pass", 5)


def test_compound_interception_fumble_fails_closed():
    with pytest.raises(ScrimmageOutcomeError, match="compound interception/fumble"):
        resolve_scrimmage_outcome(
            _state(), _row(interception=1, fumble_lost=1), "pass", 5
        )


@pytest.mark.parametrize("changes", [
    {"rush_attempt": 0, "rusher_player_id": "RB1"},
    {"rush_attempt": 1, "rusher_player_id": None},
])
def test_run_without_explicit_attempt_and_rusher_fails_closed(changes):
    with pytest.raises(ScrimmageOutcomeError, match="explicitly credited"):
        resolve_scrimmage_outcome(_state(), _row(**changes), "run", 5)


def test_scrimmage_adapter_rejects_noninteger_yardage():
    with pytest.raises(ScrimmageOutcomeError, match="finite integer"):
        resolve_scrimmage_outcome(_state(), _row(yards_gained=2.5), "run", 5)


def test_goal_line_error_includes_sample_identity_and_state_diagnostics():
    row = _row(yards_gained=12, game_id="G1", play_id=44)
    with pytest.raises(ScrimmageOutcomeError) as exc:
        resolve_scrimmage_outcome(
            _state(yardline_100=10), row, "run", 5
        )
    message = str(exc.value)
    assert "game_id': 'G1'" in message
    assert "play_id': 44" in message
    assert "yardline_100=10" in message
    assert "yards_gained=12" in message
    assert "computed_next_spot=-2" in message



def test_overtime_turnover_on_downs_completes_current_offense_opportunity():
    result = resolve_scrimmage_outcome(
        _state(period=5, seconds_remaining=500, overtime_first_possession="HOME", down=4, distance=8),
        _row(yards_gained=3), "run", 5,
    )
    assert result.event_type == "turnover_on_downs"
    assert result.overtime_possession_completed_by == "HOME"


def test_offensive_touchdown_flag_must_match_play_type():
    with pytest.raises(ScrimmageOutcomeError, match="rushing play cannot carry"):
        resolve_scrimmage_outcome(
            _state(), _row(pass_touchdown=1), "run", 5
        )
    with pytest.raises(ScrimmageOutcomeError, match="passing play cannot carry"):
        resolve_scrimmage_outcome(
            _state(), _row(rush_touchdown=1), "pass", 5
        )



def test_pass_attempt_and_sack_are_mutually_exclusive():
    with pytest.raises(ScrimmageOutcomeError, match="both an attempt and a sack"):
        resolve_scrimmage_outcome(
            _state(), _row(pass_attempt=1, sack=1), "pass", 5
        )
