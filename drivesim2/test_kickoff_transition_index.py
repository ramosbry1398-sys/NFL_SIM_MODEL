import pandas as pd
import pytest

from game_state import GameState
from kickoff_transition_index import (
    EmpiricalKickoffTransitionIndex, KickoffTransitionError,
)


def _raw():
    return pd.DataFrame([
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 10, "play_type": "kickoff", "posteam": "HOME", "defteam": "AWAY",
         "kickoff_attempt": 1, "own_kickoff_recovery": 0, "return_touchdown": 0,
         "yardline_100": 35, "qtr": 1, "game_seconds_remaining": 800},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 11, "play_type": "run", "posteam": "HOME", "rush_attempt": 1,
         "return_touchdown": 0, "yardline_100": 75, "qtr": 1,
         "game_seconds_remaining": 790},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G2",
         "play_id": 10, "play_type": "kickoff", "posteam": "HOME", "defteam": "AWAY",
         "kickoff_attempt": 1, "own_kickoff_recovery": 0, "return_touchdown": 1,
         "yardline_100": 35, "qtr": 2, "game_seconds_remaining": 0},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G2",
         "play_id": 11, "play_type": "pass", "posteam": "HOME", "pass_attempt": 1,
         "return_touchdown": 0, "yardline_100": 75, "qtr": 2,
         "game_seconds_remaining": 900},
        {"season": 2025, "season_type": "POST", "week": 1, "game_id": "G3",
         "play_id": 10, "play_type": "kickoff", "posteam": "HOME", "defteam": "AWAY",
         "kickoff_attempt": 1, "return_touchdown": 0,
         "yardline_100": 35, "qtr": 1, "game_seconds_remaining": 800},
        {"season": 2025, "season_type": "POST", "week": 1, "game_id": "G3",
         "play_id": 11, "play_type": "run", "posteam": "HOME", "rush_attempt": 1,
         "return_touchdown": 0, "yardline_100": 75, "qtr": 1,
         "game_seconds_remaining": 790},
    ])


def _state(**changes):
    values = {
        "home_team": "HOME", "away_team": "AWAY", "possession": "AWAY",
        "seconds_remaining": 500, "yardline_100": 15, "down": 1, "distance": 10,
    }
    values.update(changes)
    return GameState(**values)


def test_kickoff_pairs_to_next_live_scrimmage_without_using_kickoff_team_labels():
    index = EmpiricalKickoffTransitionIndex(_raw(), 2025, 2)
    assert index.audit["paired"] == 1
    assert index.audit["return_touchdowns_blocked"] == 0
    assert index.audit["return_touchdowns_supported"] == 1
    assert index.supports(_raw().iloc[0])
    assert index.supports(_raw().iloc[2])
    result = index.resolve(_state(), _raw().iloc[0])
    assert result.event_type == "kickoff"
    assert result.event_team == "AWAY"
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 75
    assert result.elapsed_seconds == 10
    assert result.next_phase == "scrimmage"


def test_kickoff_return_touchdown_is_resolved_and_receiver_role_is_mapped():
    raw = _raw()
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    touchdown = index.resolve(
        _state(home_team="PHI", away_team="DET", possession="PHI"),
        raw.iloc[2],
    )
    assert touchdown.scoring_team == "DET"
    assert touchdown.next_possession == "DET"
    assert touchdown.points_awarded == 6
    assert touchdown.next_phase == "try"
    # The source-game labels are not copied into the simulated game.
    mapped = index.resolve(_state(possession="HOME"), raw.iloc[0])
    assert mapped.next_possession == "AWAY"


def test_kickoff_maps_historical_receiver_role_to_simulated_opponent():
    index = EmpiricalKickoffTransitionIndex(_raw(), 2025, 2)
    state = _state(home_team="PHI", away_team="DET", possession="PHI")
    result = index.resolve(state, _raw().iloc[0])
    assert result.next_possession == "DET"
    assert result.next_possession not in {"HOME", "AWAY"}


def test_missing_kickoff_posteam_is_not_misclassified_as_onside_recovery():
    raw = _raw().iloc[:2].copy()
    raw.loc[0, "posteam"] = None
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.audit["kickoff_posteam_missing"] == 1
    assert index.audit["unexpected_next_possession"] == 0
    assert index.supports(raw.iloc[0])
    result = index.resolve(_state(), raw.iloc[0])
    assert result.next_possession == "HOME"


def test_kickoff_same_team_recovery_is_marked_unsupported():
    raw = _raw().iloc[:2].copy()
    raw.loc[1, "posteam"] = "AWAY"
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.audit["unexpected_next_possession"] == 1
    assert not index.supports(raw.iloc[0])
    with pytest.raises(KickoffTransitionError, match="unsupported_same_team_recovery"):
        index.resolve(_state(), raw.iloc[0])


def test_kickoff_period_boundary_consumes_remaining_clock_and_defers_scrimmage():
    raw = _raw().iloc[:2].copy()
    raw.loc[0, "qtr"] = 1
    raw.loc[0, "game_seconds_remaining"] = 0
    raw.loc[1, "qtr"] = 2
    raw.loc[1, "game_seconds_remaining"] = 900
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    result = index.resolve(_state(seconds_remaining=0), raw.iloc[0])
    assert result.elapsed_seconds == 0
    assert result.next_phase == "scrimmage"



def test_structured_own_kickoff_recovery_is_blocked_even_without_kickoff_posteam():
    raw = _raw().iloc[:2].copy()
    raw.loc[0, "posteam"] = None
    raw.loc[0, "own_kickoff_recovery"] = 1
    raw.loc[1, "posteam"] = "AWAY"
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.audit["own_kickoff_recoveries_blocked"] == 1
    assert not index.supports(raw.iloc[0])
    with pytest.raises(KickoffTransitionError, match="unsupported_own_kickoff_recovery"):
        index.resolve(_state(), raw.iloc[0])


def test_kickoff_index_requires_structured_own_recovery_flag():
    raw = _raw().iloc[:2].drop(columns=["own_kickoff_recovery"])
    with pytest.raises(KickoffTransitionError, match="own_kickoff_recovery"):
        EmpiricalKickoffTransitionIndex(raw, 2025, 2)


def test_missing_recovery_flag_is_inferred_only_from_explicit_receiving_team_continuation():
    raw = _raw().iloc[:2].copy()
    raw.loc[0, "own_kickoff_recovery"] = None
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.audit["own_kickoff_recovery_flag_missing"] == 1
    assert index.audit["own_kickoff_recovery_inferred_from_next_possession"] == 1
    assert index.audit["own_kickoff_recovery_missing_unresolved"] == 0
    assert index.supports(raw.iloc[0])
    result = index.resolve(_state(), raw.iloc[0])
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 75


def test_missing_recovery_flag_without_explicit_team_roles_fails_closed():
    raw = _raw().iloc[:2].copy()
    raw.loc[0, "own_kickoff_recovery"] = None
    raw.loc[0, "posteam"] = None
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.audit["own_kickoff_recovery_flag_missing"] == 1
    assert index.audit["own_kickoff_recovery_inferred_from_next_possession"] == 0
    assert index.audit["own_kickoff_recovery_missing_unresolved"] == 1
    assert not index.supports(raw.iloc[0])
    with pytest.raises(KickoffTransitionError, match="unsupported_missing_own_kickoff_recovery_flag"):
        index.resolve(_state(), raw.iloc[0])


def test_kickoff_index_excludes_target_week_and_postseason():
    raw = _raw()
    later = raw.iloc[:2].copy()
    later["week"] = 2
    index = EmpiricalKickoffTransitionIndex(
        pd.concat([raw, later], ignore_index=True), 2025, 2,
    )
    assert index.audit["kickoff_rows"] == 2


def test_safety_restart_kickoff_is_separately_supported_and_resolves_as_free_kick():
    raw = pd.DataFrame([
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 5, "play_type": "no_play", "posteam": "AWAY", "defteam": "HOME",
         "safety": 1, "return_touchdown": 0, "own_kickoff_recovery": 0,
         "yardline_100": 98, "qtr": 1, "game_seconds_remaining": 790},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 10, "play_type": "kickoff", "posteam": "HOME", "defteam": "AWAY",
         "kickoff_attempt": 1, "safety": 0, "own_kickoff_recovery": 0,
         "return_touchdown": 0, "yardline_100": 35, "qtr": 1,
         "game_seconds_remaining": 780},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 11, "play_type": "run", "posteam": "HOME", "rush_attempt": 1,
         "return_touchdown": 0, "yardline_100": 75, "qtr": 1,
         "game_seconds_remaining": 770},
    ])
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.free_kick_pair_audit["safety_rows"] == 1
    assert index.free_kick_pair_audit["paired"] == 1
    kickoff = raw.iloc[1]
    assert index.supports(kickoff)
    assert index.supports_free_kick(kickoff)
    result = index.resolve(_state(), kickoff, event_type="free_kick")
    assert result.event_type == "free_kick"
    assert result.next_possession == "HOME"


def test_kickoff_return_touchdown_scores_for_receiving_team_and_enters_try_phase():
    raw = _raw()
    row = raw.loc[raw["game_id"].eq("G2")].iloc[0]
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.audit["return_touchdowns_supported"] == 1
    assert index.supports(row)
    result = index.resolve(
        _state(home_team="PHI", away_team="DET", possession="PHI"),
        row,
    )
    assert result.event_type == "kickoff"
    assert result.event_team == "PHI"
    assert result.next_possession == "DET"
    assert result.scoring_team == "DET"
    assert result.points_awarded == 6
    assert result.next_phase == "try"
    assert result.next_yardline_100 == 85


def test_kickoff_return_touchdown_requires_explicit_receiving_and_kicking_roles():
    raw = _raw()
    raw.loc[raw["game_id"].eq("G2"), "posteam"] = None
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    row = raw.loc[raw["game_id"].eq("G2")].iloc[0]
    assert index.audit["return_touchdowns_blocked"] == 1
    assert not index.supports(row)
    with pytest.raises(KickoffTransitionError, match="unsupported_return_touchdown_roles"):
        index.resolve(_state(), row)


def test_kickoff_return_touchdown_maps_safety_free_kick_scoring_role():
    raw = _raw()
    safety = {
        "season": 2025, "season_type": "REG", "week": 1, "game_id": "G2",
        "play_id": 9, "play_type": "no_play", "posteam": "AWAY", "defteam": "HOME",
        "safety": 1, "return_touchdown": 0, "own_kickoff_recovery": 0,
        "yardline_100": 98, "qtr": 2, "game_seconds_remaining": 5,
    }
    raw = pd.concat([raw, pd.DataFrame([safety])], ignore_index=True)
    raw.loc[raw["game_id"].eq("G2"), "return_touchdown"] = 1
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    row = raw.loc[raw["game_id"].eq("G2") & raw["play_type"].eq("kickoff")].iloc[0]
    assert index.supports_free_kick(row)
    result = index.resolve(_state(possession="AWAY"), row, event_type="free_kick")
    assert result.event_type == "free_kick"
    assert result.scoring_team == "HOME"
    assert result.points_awarded == 6
    assert result.next_phase == "try"


def test_overtime_kickoff_return_touchdown_leaves_opportunity_completion_to_game_loop():
    raw = _raw()
    row = raw.loc[raw["game_id"].eq("G2")].iloc[0]
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    result = index.resolve(
        _state(period=5, overtime_first_possession="HOME", possession="AWAY"),
        row,
    )
    assert result.scoring_team == "HOME"
    assert result.next_possession == "HOME"
    assert result.overtime_possession_completed_by is None

def test_missing_return_yards_do_not_invalidate_kickoff_state_transition():
    raw = _raw()
    kickoff = raw.iloc[0].copy()
    kickoff["kickoff_returner_player_id"] = "RET1"
    kickoff["kickoff_return_yards"] = None
    kickoff["return_yards"] = None
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)

    # Continuation support is a state-transition property, not a player-stat
    # attribution requirement. Missing yardage must not fabricate return stats.
    assert index.supports(kickoff)
    result = index.resolve(_state(), kickoff)
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 75

def test_missing_recovery_flag_with_kicking_team_next_possession_is_blocked():
    raw = _raw().iloc[:2].copy()
    raw.loc[0, "own_kickoff_recovery"] = None
    raw.loc[1, "posteam"] = "AWAY"
    index = EmpiricalKickoffTransitionIndex(raw, 2025, 2)
    assert index.audit["own_kickoff_recovery_flag_missing"] == 1
    assert index.audit["own_kickoff_recovery_inferred_from_next_possession"] == 0
    assert index.audit["own_kickoff_recovery_missing_unresolved"] == 1
    assert not index.supports(raw.iloc[0])
    with pytest.raises(KickoffTransitionError, match="unsupported_same_team_recovery"):
        index.resolve(_state(), raw.iloc[0])
