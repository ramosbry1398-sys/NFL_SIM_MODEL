import pytest

from event_transitions import (
    EventResolution,
    EventTransitionError,
    apply_event_resolution,
    require_opponent_possession,
)
from game_state import GameState, GameStateError


def _state(**changes):
    values = dict(home_team="HOME", away_team="AWAY", possession="HOME")
    values.update(changes)
    return GameState(**values)


def _resolution(**changes):
    values = dict(
        event_type="punt",
        event_team="HOME",
        next_possession="AWAY",
        next_yardline_100=62,
        elapsed_seconds=5,
        next_phase="scrimmage",
    )
    values.update(changes)
    return EventResolution(**values)


def test_punt_requires_explicit_next_possession_and_receiving_spot():
    state = _state(yardline_100=38, down=4, distance=8)
    result = apply_event_resolution(state, _resolution())
    assert result.possession_changed
    assert result.state.possession == "AWAY"
    assert result.state.yardline_100 == 62
    assert (result.state.down, result.state.distance) == (1, 10)
    assert result.state.drive_id == state.drive_id + 1
    assert result.next_phase == "scrimmage"


def test_blocked_punt_or_same_team_recovery_can_retain_possession_when_resolved():
    state = _state(yardline_100=38, down=4, distance=8)
    result = apply_event_resolution(state, _resolution(
        next_possession="HOME",
        next_yardline_100=31,
        next_phase="scrimmage",
        next_down=1,
        next_distance=10,
    ))
    assert not result.possession_changed
    assert result.state.possession == "HOME"
    assert result.state.yardline_100 == 31
    assert result.state.down == 1


def test_field_goal_score_and_kickoff_are_separate_transitions():
    state = _state(yardline_100=22, down=4, distance=5)
    fg = apply_event_resolution(state, _resolution(
        event_type="field_goal",
        next_possession="HOME",
        next_yardline_100=22,
        elapsed_seconds=4,
        next_phase="kickoff",
        points_awarded=3,
        scoring_team="HOME",
    ))
    assert fg.state.home_score == 3
    assert fg.state.possession == "HOME"
    assert fg.next_phase == "kickoff"

    kickoff = apply_event_resolution(fg.state, _resolution(
        event_type="kickoff",
        event_team="HOME",
        next_possession="AWAY",
        next_yardline_100=75,
        elapsed_seconds=5,
        next_phase="scrimmage",
    ))
    assert kickoff.state.possession == "AWAY"
    assert kickoff.state.away_score == 0
    assert kickoff.state.drive_id == state.drive_id + 1


@pytest.mark.parametrize(
    "event_type,points",
    [
        ("extra_point", 1),
        ("two_point", 2),
        ("interception", 0),
        ("fumble_lost", 0),
        ("kickoff", 6),
        ("punt", 6),
    ],
)
def test_supported_event_types_accept_only_explicit_resolved_results(event_type, points):
    next_possession = "AWAY" if event_type in {"interception", "fumble_lost", "kickoff", "punt"} else "HOME"
    result = apply_event_resolution(_state(), _resolution(
        event_type=event_type,
        event_team="HOME",
        next_possession=next_possession,
        next_yardline_100=70,
        next_phase=("try" if points == 6 else ("scrimmage" if next_possession == "AWAY" else "kickoff")),
        points_awarded=points,
        scoring_team=("AWAY" if points == 6 else ("HOME" if points else None)),
    ))
    assert result.state.home_score == (points if points and event_type not in {"kickoff", "punt"} else 0)
    assert result.state.away_score == (points if event_type in {"kickoff", "punt"} else 0)
    assert result.state.possession == next_possession


def test_interception_return_touchdown_can_credit_defense_and_change_possession():
    result = apply_event_resolution(_state(yardline_100=45), _resolution(
        event_type="interception",
        next_possession="AWAY",
        next_yardline_100=1,
        elapsed_seconds=8,
        next_phase="try",
        points_awarded=6,
        scoring_team="AWAY",
    ))
    assert result.state.away_score == 6
    assert result.state.possession == "AWAY"
    assert result.next_phase == "try"


def test_fumble_recovered_by_offense_does_not_force_turnover():
    result = apply_event_resolution(_state(), _resolution(
        event_type="fumble_lost",
        next_possession="HOME",
        next_yardline_100=47,
        next_phase="scrimmage",
        next_down=2,
        next_distance=4,
    ))
    assert not result.possession_changed
    assert result.state.possession == "HOME"
    assert (result.state.down, result.state.distance) == (2, 4)


def test_penalty_requires_explicit_enforcement_and_down_distance():
    state = _state(yardline_100=50, down=2, distance=7)
    with pytest.raises(EventTransitionError, match="explicitly enforced"):
        apply_event_resolution(state, _resolution(
            event_type="penalty", event_team="AWAY",
            next_possession="HOME", next_yardline_100=60,
        ))
    result = apply_event_resolution(state, _resolution(
        event_type="penalty", event_team="AWAY",
        next_possession="HOME", next_yardline_100=60,
        next_down=1, next_distance=10,
    ))
    assert result.state.down == 1
    assert result.state.distance == 10


def test_event_clock_is_applied_and_cannot_cross_period():
    with pytest.raises(GameStateError):
        apply_event_resolution(
            _state(seconds_remaining=3),
            _resolution(elapsed_seconds=4),
        )


def test_invalid_or_incomplete_resolutions_fail_closed():
    state = _state()
    bad = [
        _resolution(next_possession="OTHER"),
        _resolution(next_yardline_100=0),
        _resolution(points_awarded=7, scoring_team="HOME"),
        _resolution(points_awarded=3),
        _resolution(points_awarded=0, scoring_team="HOME"),
        _resolution(elapsed_seconds=-1),
        _resolution(event_team="OTHER"),
        _resolution(next_phase="mystery"),
    ]
    for resolution in bad:
        with pytest.raises(EventTransitionError):
            apply_event_resolution(state, resolution)


def test_non_penalty_event_team_must_match_current_possession():
    with pytest.raises(EventTransitionError, match="current possession"):
        apply_event_resolution(
            _state(),
            _resolution(event_type="interception", event_team="AWAY"),
        )


def test_possession_change_cannot_override_first_down_series():
    with pytest.raises(EventTransitionError, match="starts a new first-down"):
        apply_event_resolution(
            _state(),
            _resolution(next_down=2, next_distance=5),
        )


def test_game_over_phase_is_terminal():
    result = apply_event_resolution(_state(), _resolution(
        event_type="field_goal",
        next_possession="HOME",
        next_yardline_100=30,
        next_phase="game_over",
    ))
    assert result.state.game_over


def test_opponent_helper_is_explicit():
    assert require_opponent_possession(_state(), "HOME") == "AWAY"



def test_offensive_touchdown_awards_points_and_moves_to_try_phase():
    result = apply_event_resolution(_state(yardline_100=1, distance=1), _resolution(
        event_type="touchdown",
        next_possession="HOME",
        next_yardline_100=98,
        next_phase="try",
        points_awarded=6,
        scoring_team="HOME",
    ))
    assert result.state.home_score == 6
    assert result.state.possession == "HOME"
    assert result.next_phase == "try"


def test_safety_awards_opponent_and_moves_to_free_kick_phase():
    result = apply_event_resolution(_state(yardline_100=98), _resolution(
        event_type="safety",
        next_possession="HOME",
        next_yardline_100=25,
        next_phase="free_kick",
        points_awarded=2,
        scoring_team="AWAY",
    ))
    assert result.state.away_score == 2
    assert result.state.possession == "HOME"
    assert result.next_phase == "free_kick"


def test_turnover_on_downs_requires_opponent_possession():
    result = apply_event_resolution(_state(down=4, distance=2), _resolution(
        event_type="turnover_on_downs",
        next_possession="AWAY",
        next_yardline_100=40,
        next_phase="scrimmage",
    ))
    assert result.state.possession == "AWAY"
    assert result.state.down == 1


@pytest.mark.parametrize("changes", [
    {"next_phase": "scrimmage"},
    {"next_possession": "AWAY"},
    {"scoring_team": "AWAY"},
])
def test_touchdown_rejects_contradictory_transition(changes):
    base = {
        "event_type": "touchdown", "next_possession": "HOME",
        "next_yardline_100": 98, "next_phase": "try",
        "points_awarded": 6, "scoring_team": "HOME",
    }
    base.update(changes)
    with pytest.raises(EventTransitionError):
        apply_event_resolution(_state(), _resolution(**base))


def test_safety_rejects_wrong_scoring_team_or_phase():
    with pytest.raises(EventTransitionError, match="safety must award"):
        apply_event_resolution(_state(), _resolution(
            event_type="safety", next_possession="AWAY",
            next_yardline_100=75, next_phase="free_kick",
            points_awarded=2, scoring_team="HOME",
        ))



def test_free_kick_after_safety_transfers_to_scoring_team():
    safety = apply_event_resolution(_state(), _resolution(
        event_type="safety", next_possession="HOME", next_yardline_100=25,
        next_phase="free_kick", points_awarded=2, scoring_team="AWAY",
    ))
    result = apply_event_resolution(safety.state, _resolution(
        event_type="free_kick",
        next_possession="AWAY",
        next_yardline_100=75,
        next_phase="scrimmage",
    ))
    assert result.state.possession == "AWAY"
    assert result.state.down == 1


def test_free_kick_return_touchdown_moves_to_try_phase():
    safety = apply_event_resolution(_state(), _resolution(
        event_type="safety", next_possession="HOME", next_yardline_100=25,
        next_phase="free_kick", points_awarded=2, scoring_team="AWAY",
    ))
    result = apply_event_resolution(safety.state, _resolution(
        event_type="free_kick",
        next_possession="AWAY",
        next_yardline_100=98,
        next_phase="try",
        points_awarded=6,
        scoring_team="AWAY",
    ))
    assert result.state.away_score == 8
    assert result.state.possession == "AWAY"
    assert result.next_phase == "try"



def test_ordinary_scrimmage_transition_updates_down_field_and_drive_count():
    result = apply_event_resolution(_state(), _resolution(
        event_type="scrimmage",
        next_possession="HOME",
        next_yardline_100=70,
        next_down=2,
        next_distance=5,
        next_phase="scrimmage",
    ))
    assert result.state.yardline_100 == 70
    assert result.state.down == 2
    assert result.state.distance == 5
    assert result.state.plays_in_drive == 1


def test_ordinary_scrimmage_transition_requires_explicit_down_distance():
    with pytest.raises(EventTransitionError, match="requires explicit next down"):
        apply_event_resolution(_state(), _resolution(
            event_type="scrimmage",
            next_possession="HOME",
            next_yardline_100=70,
            next_phase="scrimmage",
        ))


def test_ordinary_scrimmage_transition_cannot_change_possession():
    with pytest.raises(EventTransitionError, match="must retain possession"):
        apply_event_resolution(_state(), _resolution(
            event_type="scrimmage",
            next_possession="AWAY",
            next_yardline_100=70,
            next_down=1,
            next_distance=10,
            next_phase="scrimmage",
        ))


def test_free_kick_cannot_be_injected_without_a_prior_safety():
    with pytest.raises(EventTransitionError, match="pending safety free kick"):
        apply_event_resolution(_state(), _resolution(
            event_type="free_kick", next_possession="AWAY",
            next_yardline_100=75, next_phase="scrimmage",
        ))


@pytest.mark.parametrize("event_type", ["interception", "fumble_lost", "punt", "kickoff", "free_kick"])
def test_return_touchdown_requires_scoring_team_to_gain_possession_and_try(event_type):
    state = _state(pending_free_kick=(event_type == "free_kick"))
    result = apply_event_resolution(state, _resolution(
        event_type=event_type, next_possession="AWAY", next_yardline_100=98,
        next_phase="try", points_awarded=6, scoring_team="AWAY",
    ))
    assert result.state.away_score == 6
    assert result.state.possession == "AWAY"
    assert result.next_phase == "try"
    if event_type == "free_kick":
        assert result.state.pending_free_kick is False


@pytest.mark.parametrize("changes", [
    {"next_possession": "HOME", "scoring_team": "AWAY"},
    {"next_possession": "AWAY", "scoring_team": "HOME"},
    {"next_possession": "AWAY", "scoring_team": "AWAY", "next_phase": "scrimmage"},
])
def test_return_touchdown_rejects_inconsistent_scorer_possession_or_phase(changes):
    base = {
        "event_type": "kickoff", "next_possession": "AWAY",
        "next_yardline_100": 98, "next_phase": "try",
        "points_awarded": 6, "scoring_team": "AWAY",
    }
    base.update(changes)
    with pytest.raises(EventTransitionError):
        apply_event_resolution(_state(), _resolution(**base))


def test_safety_sets_pending_free_kick_and_only_free_kick_clears_it():
    safety = apply_event_resolution(_state(), _resolution(
        event_type="safety", next_possession="HOME", next_yardline_100=25,
        next_phase="free_kick", points_awarded=2, scoring_team="AWAY",
    ))
    assert safety.state.pending_free_kick
    free_kick = apply_event_resolution(safety.state, _resolution(
        event_type="free_kick", next_possession="AWAY",
        next_yardline_100=75, next_phase="scrimmage",
    ))
    assert not free_kick.state.pending_free_kick



def test_overtime_possession_ending_event_requires_explicit_opportunity_owner():
    state = _state(
        period=5, seconds_remaining=500,
        overtime_first_possession="HOME",
    )
    with pytest.raises(EventTransitionError, match="requires explicit possession completion"):
        apply_event_resolution(state, _resolution(
            event_type="punt", next_possession="AWAY",
            next_yardline_100=60, next_phase="scrimmage",
        ))
    result = apply_event_resolution(state, _resolution(
        event_type="punt", next_possession="AWAY",
        next_yardline_100=60, next_phase="scrimmage",
        overtime_possession_completed_by="HOME",
    ))
    assert result.state.possession == "AWAY"


def test_overtime_opportunity_completion_rejects_wrong_period_or_team():
    state = _state(period=5, seconds_remaining=500, overtime_first_possession="HOME")
    with pytest.raises(EventTransitionError, match="whose initial possession ended"):
        apply_event_resolution(state, _resolution(
            event_type="punt", next_possession="AWAY",
            next_yardline_100=60, next_phase="scrimmage",
            overtime_possession_completed_by="AWAY",
        ))
    with pytest.raises(EventTransitionError, match="only valid in period 5"):
        apply_event_resolution(_state(), _resolution(
            event_type="punt", next_possession="AWAY",
            next_yardline_100=60, next_phase="scrimmage",
            overtime_possession_completed_by="HOME",
        ))



def test_overtime_opening_possession_safety_by_kicking_team_ends_game_without_free_kick():
    state = _state(
        period=5, seconds_remaining=450,
        overtime_first_possession="HOME",
    )
    result = apply_event_resolution(state, _resolution(
        event_type="safety", event_team="HOME",
        next_possession="HOME", next_yardline_100=25,
        next_phase="game_over", points_awarded=2, scoring_team="AWAY",
    ))
    assert result.state.game_over
    assert result.state.away_score == 2
    assert result.state.pending_free_kick is False


def test_overtime_safety_on_second_initial_possession_ends_game():
    state = _state(
        period=5, seconds_remaining=450, possession="AWAY",
        overtime_first_possession="HOME",
        overtime_first_possession_complete=True,
    )
    result = apply_event_resolution(state, _resolution(
        event_type="safety", event_team="AWAY",
        next_possession="AWAY", next_yardline_100=25,
        next_phase="game_over", points_awarded=2, scoring_team="HOME",
    ))
    assert result.state.game_over
    assert result.state.home_score == 2
    assert result.state.pending_free_kick is False


def test_safety_sets_pending_free_kick_and_free_kick_clears_it():
    safety = apply_event_resolution(
        _state(yardline_100=2, down=1, distance=2),
        _resolution(
            event_type="safety",
            event_team="HOME",
            next_possession="HOME",
            next_yardline_100=2,
            elapsed_seconds=4,
            next_phase="free_kick",
            points_awarded=2,
            scoring_team="AWAY",
        ),
    )
    assert safety.state.pending_free_kick is True
    assert safety.state.away_score == 2

    restart = apply_event_resolution(
        safety.state,
        _resolution(
            event_type="free_kick",
            event_team="HOME",
            next_possession="AWAY",
            next_yardline_100=75,
            elapsed_seconds=6,
            next_phase="scrimmage",
        ),
    )
    assert restart.state.pending_free_kick is False
    assert restart.state.possession == "AWAY"
    assert restart.state.drive_id == safety.state.drive_id + 1
