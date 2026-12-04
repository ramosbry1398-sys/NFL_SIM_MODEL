import numpy as np
import pandas as pd
import pytest

from game_state import GameState
from turnover_transition_index import (
    EmpiricalTurnoverTransitionIndex, TurnoverTransitionError,
)


def _raw():
    rows = [
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 10, "posteam": "HOME", "defteam": "AWAY",
         "play_type": "pass", "pass_attempt": 1, "interception": 1,
         "fumble_lost": 0, "return_touchdown": 0, "yardline_100": 55},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 11, "posteam": "HOME", "defteam": "AWAY",
         "play_type": "no_play", "no_play": 1, "interception": 0,
         "fumble_lost": 0, "return_touchdown": 0, "yardline_100": 55},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G1",
         "play_id": 12, "posteam": "AWAY", "defteam": "HOME",
         "play_type": "run", "rush_attempt": 1, "interception": 0,
         "fumble_lost": 0, "return_touchdown": 0, "yardline_100": 70},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G2",
         "play_id": 10, "posteam": "HOME", "defteam": "AWAY",
         "play_type": "run", "rush_attempt": 1, "interception": 0,
         "fumble_lost": 1, "return_touchdown": 0, "yardline_100": 45},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G2",
         "play_id": 11, "posteam": "AWAY", "defteam": "HOME",
         "play_type": "pass", "pass_attempt": 1, "interception": 0,
         "fumble_lost": 0, "return_touchdown": 0, "yardline_100": 80},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G3",
         "play_id": 10, "posteam": "HOME", "defteam": "AWAY",
         "play_type": "pass", "pass_attempt": 1, "interception": 1,
         "fumble_lost": 0, "return_touchdown": 1, "yardline_100": 5},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "G3",
         "play_id": 11, "posteam": "AWAY", "defteam": "HOME",
         "play_type": "run", "rush_attempt": 1, "interception": 0,
         "fumble_lost": 0, "return_touchdown": 0, "yardline_100": 75},
        {"season": 2025, "season_type": "POST", "week": 1, "game_id": "POST",
         "play_id": 10, "posteam": "HOME", "defteam": "AWAY",
         "play_type": "pass", "pass_attempt": 1, "interception": 1,
         "fumble_lost": 0, "return_touchdown": 0, "yardline_100": 40},
        {"season": 2025, "season_type": "POST", "week": 1, "game_id": "POST",
         "play_id": 11, "posteam": "AWAY", "defteam": "HOME",
         "play_type": "run", "rush_attempt": 1, "interception": 0,
         "fumble_lost": 0, "return_touchdown": 0, "yardline_100": 65},
    ]
    return pd.DataFrame(rows)


def _state(**changes):
    values = {
        "home_team": "HOME", "away_team": "AWAY", "possession": "HOME",
        "seconds_remaining": 500, "yardline_100": 55, "down": 2, "distance": 8,
    }
    values.update(changes)
    return GameState(**values)


def test_index_pairs_turnovers_with_next_live_scrimmage_and_observed_spot():
    index = EmpiricalTurnoverTransitionIndex(_raw(), 2025, 2)
    assert index.audit["paired"] == 2
    assert index.audit["return_touchdowns_blocked"] == 1
    row = _raw().iloc[0]
    result = index.resolve(_state(), row, "interception", 9)
    assert result.event_type == "interception"
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 70
    assert result.elapsed_seconds == 9
    assert result.next_phase == "scrimmage"


def test_index_resolves_lost_fumble_using_observed_next_offense_and_spot():
    index = EmpiricalTurnoverTransitionIndex(_raw(), 2025, 2)
    row = _raw().iloc[3]
    result = index.resolve(_state(), row, "fumble_lost", 4)
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 80


def test_index_fails_closed_for_return_touchdown_and_wrong_matchup():
    index = EmpiricalTurnoverTransitionIndex(_raw(), 2025, 2)
    with pytest.raises(TurnoverTransitionError, match="return_touchdown"):
        index.resolve(_state(), _raw().iloc[5], "interception", 4)
    mapped = index.resolve(
        _state(home_team="PHI", away_team="DET", possession="PHI"),
        _raw().iloc[0], "interception", 4,
    )
    assert mapped.next_possession == "DET"


def test_index_excludes_target_week_and_postseason():
    raw = _raw()
    later = raw.iloc[[0, 2]].copy()
    later["week"] = 2
    index = EmpiricalTurnoverTransitionIndex(
        pd.concat([raw, later], ignore_index=True), 2025, 2,
    )
    assert index.audit["turnover_rows"] == 3


def test_index_requires_observed_continuation_and_valid_event_type():
    raw = _raw().copy()
    raw.loc[raw["game_id"].eq("G1") & raw["play_id"].eq(12), "posteam"] = "HOME"
    index = EmpiricalTurnoverTransitionIndex(raw, 2025, 2)
    with pytest.raises(TurnoverTransitionError, match="unexpected_next_possession"):
        index.resolve(_state(), raw.iloc[0], "interception", 2)
    with pytest.raises(TurnoverTransitionError, match="event_type"):
        index.resolve(_state(), raw.iloc[0], "punt", 2)



def test_index_rejects_non_integer_elapsed_seconds():
    index = EmpiricalTurnoverTransitionIndex(_raw(), 2025, 2)
    with pytest.raises(TurnoverTransitionError, match="non-negative integer"):
        index.resolve(_state(), _raw().iloc[0], "interception", 2.5)



def test_compound_interception_and_fumble_row_isolated_not_global_build_failure():
    raw = _raw()
    compound = raw.iloc[[0]].copy()
    compound["game_id"] = "G4"
    compound["fumble_lost"] = 1
    continuation = raw.loc[raw["game_id"].eq("G1") & raw["play_id"].eq(12)].copy()
    continuation["game_id"] = "G4"
    continuation["play_id"] = 11
    raw = pd.concat([raw, compound, continuation], ignore_index=True)
    index = EmpiricalTurnoverTransitionIndex(raw, 2025, 2)
    assert index.audit["compound_turnover_rows"] == 1
    # The original INT remains independently pairable; the compound event is blocked.
    assert index.audit["paired"] == 2
    original_int = _raw().iloc[0]
    assert index.resolve(_state(), original_int, "interception", 3).next_possession == "AWAY"
    compound_row = compound.iloc[0]
    with pytest.raises(TurnoverTransitionError, match="compound_turnover_unsupported"):
        index.resolve(_state(), compound_row, "interception", 3)
    with pytest.raises(TurnoverTransitionError, match="compound_turnover_unsupported"):
        index.resolve(_state(), compound_row, "fumble_lost", 3)



def test_supports_requires_identifiers_and_paired_role_consistent_transition():
    raw = _raw()
    index = EmpiricalTurnoverTransitionIndex(raw, 2025, 2)
    assert index.supports(raw.iloc[0], "interception")
    assert index.supports(raw.iloc[3], "fumble_lost")
    assert not index.supports(raw.iloc[5], "interception")
    missing_id = raw.iloc[0].copy()
    missing_id["play_id"] = np.nan
    assert not index.supports(missing_id, "interception")


def test_overtime_turnover_completes_current_offense_opportunity():
    index = EmpiricalTurnoverTransitionIndex(_raw(), 2025, 2)
    state = _state(period=5, overtime_first_possession="HOME")
    result = index.resolve(state, _raw().iloc[0], "interception", 5)
    assert result.overtime_opportunity_completed_by == "HOME"


def test_turnover_maps_historical_offense_defense_roles_not_source_abbreviations():
    index = EmpiricalTurnoverTransitionIndex(_raw(), 2025, 2)
    row = _raw().iloc[0]
    result = index.resolve(
        _state(home_team="PHI", away_team="DET", possession="PHI"),
        row, "interception", 6,
    )
    assert result.event_team == "PHI"
    assert result.next_possession == "DET"
