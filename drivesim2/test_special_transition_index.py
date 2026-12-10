import pandas as pd
import pytest

from game_state import GameState
from special_transition_index import (
    EmpiricalSpecialTransitionIndex, SpecialTransitionError,
)


def _raw():
    rows = [
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "PUNT",
         "play_id": 10, "play_type": "punt", "punt_attempt": 1,
         "punt_blocked": 0, "posteam": "HOME", "defteam": "AWAY",
         "return_touchdown": 0, "field_goal_result": None,
         "yardline_100": 45, "qtr": 1, "game_seconds_remaining": 700},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "PUNT",
         "play_id": 11, "play_type": "run", "rush_attempt": 1,
         "posteam": "AWAY", "defteam": "HOME", "return_touchdown": 0,
         "field_goal_result": None, "yardline_100": 80, "down": 1, "ydstogo": 10,
         "qtr": 1, "game_seconds_remaining": 680},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "FG_MADE",
         "play_id": 10, "play_type": "field_goal", "field_goal_attempt": 1,
         "posteam": "HOME", "defteam": "AWAY", "return_touchdown": 0,
         "field_goal_result": "good", "yardline_100": 25,
         "qtr": 2, "game_seconds_remaining": 400},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "FG_MISS",
         "play_id": 10, "play_type": "field_goal", "field_goal_attempt": 1,
         "posteam": "HOME", "defteam": "AWAY", "return_touchdown": 0,
         "field_goal_result": "missed", "yardline_100": 25,
         "qtr": 2, "game_seconds_remaining": 300},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "FG_MISS",
         "play_id": 11, "play_type": "run", "rush_attempt": 1,
         "posteam": "AWAY", "defteam": "HOME", "return_touchdown": 0,
         "field_goal_result": None, "yardline_100": 75, "down": 1, "ydstogo": 10,
         "qtr": 2, "game_seconds_remaining": 290},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "FG_BLOCK",
         "play_id": 10, "play_type": "field_goal", "field_goal_attempt": 1,
         "posteam": "HOME", "defteam": "AWAY", "return_touchdown": 0,
         "field_goal_result": "blocked", "yardline_100": 25,
         "qtr": 3, "game_seconds_remaining": 200},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "FG_BLOCK",
         "play_id": 11, "play_type": "run", "rush_attempt": 1,
         "posteam": "HOME", "defteam": "AWAY", "return_touchdown": 0,
         "field_goal_result": None, "yardline_100": 20, "down": 4, "ydstogo": 10,
         "qtr": 3, "game_seconds_remaining": 190},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "PUNT_BLOCK",
         "play_id": 10, "play_type": "punt", "punt_attempt": 1,
         "punt_blocked": 1, "posteam": "HOME", "defteam": "AWAY",
         "return_touchdown": 0, "field_goal_result": None,
         "yardline_100": 45, "qtr": 3, "game_seconds_remaining": 100},
        {"season": 2025, "season_type": "REG", "week": 1, "game_id": "PUNT_BLOCK",
         "play_id": 11, "play_type": "run", "rush_attempt": 1,
         "posteam": "HOME", "defteam": "AWAY", "return_touchdown": 0,
         "field_goal_result": None, "yardline_100": 40, "down": 4, "ydstogo": 15,
         "qtr": 3, "game_seconds_remaining": 90},
    ]
    return pd.DataFrame(rows)


def _state(**changes):
    values = {
        "home_team": "HOME", "away_team": "AWAY", "possession": "HOME",
        "seconds_remaining": 500, "yardline_100": 45, "down": 4, "distance": 5,
    }
    values.update(changes)
    return GameState(**values)


def test_punt_uses_observed_next_offense_and_spot():
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    result = index.resolve(_state(), _raw().iloc[0], "punt", 8)
    assert result.event_type == "punt"
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 80
    assert result.elapsed_seconds == 8


def test_made_field_goal_scores_and_enters_kickoff_phase():
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    result = index.resolve(_state(), _raw().iloc[2], "field_goal", 6)
    assert result.points_awarded == 3
    assert result.scoring_team == "HOME"
    assert result.next_possession == "HOME"
    assert result.next_phase == "kickoff"


def test_missed_field_goal_uses_observed_next_possession_and_spot():
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    result = index.resolve(_state(), _raw().iloc[3], "field_goal", 7)
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 75
    assert result.points_awarded == 0


def test_blocked_punt_recovered_by_kicking_team_uses_observed_down_distance():
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    punt_block = _raw()
    punt_block = punt_block.loc[punt_block["game_id"].eq("PUNT_BLOCK")].iloc[0]
    result = index.resolve(_state(), punt_block, "punt", 4)
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 40
    assert result.next_down == 4
    assert result.next_distance == 15


def test_return_touchdown_fails_closed_and_historical_team_labels_are_mapped():
    raw = _raw()
    raw.loc[0, "return_touchdown"] = 1
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    with pytest.raises(SpecialTransitionError, match="return_touchdown"):
        index.resolve(_state(), raw.iloc[0], "punt", 5)
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    result = index.resolve(
        _state(home_team="PHI", away_team="DET", possession="PHI"),
        _raw().iloc[0], "punt", 5,
    )
    assert result.event_team == "PHI"
    assert result.next_possession == "DET"


def test_made_field_goal_maps_historical_offense_to_simulated_possession():
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    result = index.resolve(
        _state(home_team="PHI", away_team="DET", possession="PHI"),
        _raw().iloc[2], "field_goal", 3,
    )
    assert result.scoring_team == "PHI"
    assert result.next_possession == "PHI"


def test_special_index_supports_only_resolvable_event_rows():
    raw = _raw()
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    assert index.supports(raw.iloc[0], "punt")
    assert index.supports(raw.iloc[2], "field_goal")
    raw.loc[raw["game_id"].eq("FG_MISS"), "return_touchdown"] = 1
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    assert not index.supports(raw.loc[raw["game_id"].eq("FG_MISS")].iloc[0], "field_goal")



def test_blocked_field_goal_recovered_by_kicking_team_uses_observed_down_distance():
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    result = index.resolve(_state(), _raw().loc[_raw()["game_id"].eq("FG_BLOCK")].iloc[0], "field_goal", 5)
    assert result.event_type == "field_goal"
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 20
    assert result.next_down == 4
    assert result.next_distance == 10



def test_overtime_special_events_complete_only_when_possession_ends():
    index = EmpiricalSpecialTransitionIndex(_raw(), 2025, 2)
    state = _state(period=5, overtime_first_possession="HOME")
    punt = index.resolve(state, _raw().iloc[0], "punt", 5)
    made_fg = index.resolve(state, _raw().iloc[2], "field_goal", 5)
    assert punt.overtime_possession_completed_by == "HOME"
    assert made_fg.overtime_possession_completed_by == "HOME"
    with pytest.raises(SpecialTransitionError, match="kicking-play opportunity tracking"):
        index.resolve(
            _state(period=5, overtime_first_possession="HOME"),
            _raw().loc[_raw()["game_id"].eq("PUNT_BLOCK")].iloc[0], "punt", 5,
        )
    with pytest.raises(SpecialTransitionError, match="kicking-play opportunity tracking"):
        index.resolve(
            _state(period=5, overtime_first_possession="HOME"),
            _raw().loc[_raw()["game_id"].eq("FG_BLOCK")].iloc[0], "field_goal", 5,
        )


def test_unknown_field_goal_result_isolated_to_that_sample():
    raw = _raw()
    raw.loc[raw["game_id"].eq("FG_MADE"), "field_goal_result"] = "unrecognized"
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    row = raw.loc[raw["game_id"].eq("FG_MADE")].iloc[0]
    with pytest.raises(SpecialTransitionError, match="unsupported_field_goal_result"):
        index.resolve(_state(), row, "field_goal", 4)


def test_punt_same_team_recovery_remains_fail_closed_without_recovery_team_evidence():
    raw = _raw()
    event = raw.loc[raw["game_id"].eq("PUNT")].iloc[0].to_dict()
    event.update({
        "game_id": "PUNT_MUFF_KICKING_RECOVERY",
        "punt_blocked": 0,
    })
    next_play = raw.loc[raw["game_id"].eq("PUNT")].iloc[1].to_dict()
    next_play.update({
        "game_id": "PUNT_MUFF_KICKING_RECOVERY",
        "posteam": "HOME",
        "defteam": "AWAY",
        "yardline_100": 55,
    })
    fixture = pd.concat([raw, pd.DataFrame([event, next_play])], ignore_index=True)
    index = EmpiricalSpecialTransitionIndex(fixture, 2025, 2)
    sampled = fixture.loc[
        fixture["game_id"].eq("PUNT_MUFF_KICKING_RECOVERY")
        & fixture["play_type"].eq("punt")
    ].iloc[0]
    assert not index.supports(sampled, "punt")
    with pytest.raises(SpecialTransitionError, match="unexpected_next_possession"):
        index.resolve(_state(), sampled, "punt", 5)


def test_blocked_field_goal_return_touchdown_remains_fail_closed():
    raw = _raw()
    raw.loc[raw["game_id"].eq("FG_BLOCK"), "return_touchdown"] = 1
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    sampled = raw.loc[raw["game_id"].eq("FG_BLOCK")].iloc[0]
    assert not index.supports(sampled, "field_goal")
    with pytest.raises(SpecialTransitionError, match="return_touchdown"):
        index.resolve(_state(), sampled, "field_goal", 5)


def test_special_event_without_next_live_play_remains_unsupported():
    raw = _raw()
    raw = raw.loc[~raw["game_id"].eq("PUNT")].copy()
    raw = pd.concat([raw, _raw().loc[_raw()["game_id"].eq("PUNT")].iloc[[0]]],
                    ignore_index=True)
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    sampled = raw.loc[raw["game_id"].eq("PUNT")].iloc[0]
    assert not index.supports(sampled, "punt")
    with pytest.raises(SpecialTransitionError, match="missing_next_live_play"):
        index.resolve(_state(), sampled, "punt", 5)



def test_punt_same_team_recovery_uses_structured_recovery_team_and_observed_spot():
    raw = _raw()
    event = raw.loc[raw["game_id"].eq("PUNT")].iloc[0].to_dict()
    event.update({
        "game_id": "PUNT_RECOVERED_BY_KICKING_TEAM",
        "punt_blocked": 0,
        "fumble_recovery_1_team": "HOME",
    })
    next_play = raw.loc[raw["game_id"].eq("PUNT")].iloc[1].to_dict()
    next_play.update({
        "game_id": "PUNT_RECOVERED_BY_KICKING_TEAM",
        "posteam": "HOME",
        "defteam": "AWAY",
        "yardline_100": 55,
        "down": 1,
        "ydstogo": 10,
    })
    fixture = pd.concat([raw, pd.DataFrame([event, next_play])], ignore_index=True)
    index = EmpiricalSpecialTransitionIndex(fixture, 2025, 2)
    sampled = fixture.loc[
        fixture["game_id"].eq("PUNT_RECOVERED_BY_KICKING_TEAM")
        & fixture["play_type"].eq("punt")
    ].iloc[0]
    assert index.supports(sampled, "punt")
    result = index.resolve(_state(), sampled, "punt", 6)
    assert result.next_possession == "HOME"
    assert result.next_yardline_100 == 55
    assert result.next_down == 1
    assert result.next_distance == 10
    assert index.audit["same_team_punt_recoveries"] == 1


def test_punt_same_team_recovery_requires_recovery_team_to_match_next_offense():
    raw = _raw()
    event = raw.loc[raw["game_id"].eq("PUNT")].iloc[0].to_dict()
    event.update({
        "game_id": "PUNT_RECOVERY_TEAM_MISMATCH",
        "punt_blocked": 0,
        "fumble_recovery_1_team": "AWAY",
    })
    next_play = raw.loc[raw["game_id"].eq("PUNT")].iloc[1].to_dict()
    next_play.update({
        "game_id": "PUNT_RECOVERY_TEAM_MISMATCH",
        "posteam": "HOME",
        "defteam": "AWAY",
        "yardline_100": 55,
        "down": 1,
        "ydstogo": 10,
    })
    fixture = pd.concat([raw, pd.DataFrame([event, next_play])], ignore_index=True)
    index = EmpiricalSpecialTransitionIndex(fixture, 2025, 2)
    sampled = fixture.loc[
        fixture["game_id"].eq("PUNT_RECOVERY_TEAM_MISMATCH")
        & fixture["play_type"].eq("punt")
    ].iloc[0]
    assert not index.supports(sampled, "punt")
    with pytest.raises(SpecialTransitionError, match="unexpected_next_possession"):
        index.resolve(_state(), sampled, "punt", 6)



def test_same_team_punt_recovery_is_blocked_in_overtime_until_opportunity_tracking():
    raw = _raw()
    event = raw.loc[raw["game_id"].eq("PUNT")].iloc[0].to_dict()
    event.update({
        "game_id": "PUNT_RECOVERED_BY_KICKING_TEAM_OT",
        "punt_blocked": 0,
        "fumble_recovery_1_team": "HOME",
    })
    next_play = raw.loc[raw["game_id"].eq("PUNT")].iloc[1].to_dict()
    next_play.update({
        "game_id": "PUNT_RECOVERED_BY_KICKING_TEAM_OT",
        "posteam": "HOME",
        "defteam": "AWAY",
        "yardline_100": 55,
        "down": 1,
        "ydstogo": 10,
    })
    fixture = pd.concat([raw, pd.DataFrame([event, next_play])], ignore_index=True)
    index = EmpiricalSpecialTransitionIndex(fixture, 2025, 2)
    sampled = fixture.loc[
        fixture["game_id"].eq("PUNT_RECOVERED_BY_KICKING_TEAM_OT")
        & fixture["play_type"].eq("punt")
    ].iloc[0]
    assert index.supports(sampled, "punt")
    with pytest.raises(SpecialTransitionError, match="kicking-play opportunity tracking"):
        index.resolve(
            _state(period=5, overtime_first_possession="HOME"),
            sampled,
            "punt",
            5,
        )



def test_punt_return_touchdown_scores_for_receiving_team_and_enters_try_phase():
    raw = _raw()
    raw.loc[raw["game_id"].eq("PUNT"), "return_touchdown"] = 1
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    sampled = raw.loc[raw["game_id"].eq("PUNT")].iloc[0]
    assert index.supports(sampled, "punt")
    result = index.resolve(
        _state(home_team="PHI", away_team="DET", possession="PHI"),
        sampled,
        "punt",
        7,
    )
    assert result.event_type == "punt"
    assert result.event_team == "PHI"
    assert result.next_possession == "DET"
    assert result.scoring_team == "DET"
    assert result.points_awarded == 6
    assert result.next_phase == "try"
    assert result.next_yardline_100 == 85


def test_field_goal_return_touchdown_remains_fail_closed():
    raw = _raw()
    raw.loc[raw["game_id"].eq("FG_BLOCK"), "return_touchdown"] = 1
    index = EmpiricalSpecialTransitionIndex(raw, 2025, 2)
    sampled = raw.loc[raw["game_id"].eq("FG_BLOCK")].iloc[0]
    assert not index.supports(sampled, "field_goal")
    with pytest.raises(SpecialTransitionError, match="return_touchdown"):
        index.resolve(_state(), sampled, "field_goal", 5)
