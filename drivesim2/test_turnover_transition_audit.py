import pandas as pd
import pytest

from turnover_transition_audit import build_turnover_transition_audit


def _raw():
    return pd.DataFrame([
        {
            "game_id": "G1", "play_id": 10, "posteam": "AAA", "defteam": "BBB",
            "fumbled_1_team": "AAA", "fumble_recovery_1_team": "BBB",
            "fumble_recovery_1_yards": 12, "return_yards": 0,
            "return_touchdown": 0, "td_team": None,
            "posteam_score": 7, "posteam_score_post": 7,
            "defteam_score": 3, "defteam_score_post": 3,
        },
        {
            "game_id": "G1", "play_id": 20, "posteam": "AAA", "defteam": "BBB",
            "return_team": "BBB", "return_yards": 37,
            "return_touchdown": 1, "td_team": "BBB",
            "posteam_score": 7, "posteam_score_post": 7,
            "defteam_score": 3, "defteam_score_post": 9,
            "interception_player_id": "P1",
        },
        {
            "game_id": "G1", "play_id": 30, "posteam": "AAA", "defteam": "BBB",
            "play_type": "run", "rush_attempt": 1, "rusher_player_id": "R1",
            "fumbled_1_team": "AAA", "fumble_recovery_1_team": "AAA",
            "fumble_recovery_1_yards": 4, "return_yards": 0,
            "return_touchdown": 0, "td_team": None, "play_type": "run",
        },
        {
            "game_id": "G1", "play_id": 40, "posteam": "AAA", "defteam": "BBB",
            "fumbled_1_team": "BBB", "fumble_recovery_1_team": "AAA",
            "fumble_recovery_1_yards": 0, "return_yards": 0,
            "return_touchdown": 0, "td_team": None, "play_type": "punt",
        },
        {
            "game_id": "G1", "play_id": 15, "posteam": "BBB", "defteam": "AAA",
            "play_type": "run", "rush_attempt": 1, "rusher_player_id": "R2",
            "yardline_100": 55, "qtr": 1, "game_seconds_remaining": 700,
        },
        {
            "game_id": "G1", "play_id": 50, "posteam": "AAA", "defteam": "BBB",
            "play_type": "pass", "pass_attempt": 1, "passer_player_id": "Q1",
            "yardline_100": 70, "qtr": 1, "game_seconds_remaining": 650,
        },
    ], index=[100, 200, 300, 400, 500, 600])


def _anomalies():
    return pd.DataFrame([
        {"audit_event": "fumble_lost", "_audit_row_index": 100},
        {"audit_event": "interception", "_audit_row_index": 200},
        {"audit_event": "fumble_lost", "_audit_row_index": 300},
        {"audit_event": "fumble_lost", "_audit_row_index": 400},
    ])


def test_extracts_only_exact_turnover_rows_and_classifies_nullable_teams():
    result = build_turnover_transition_audit(_raw(), _anomalies())
    assert len(result["rows"]) == 4
    assert set(result["rows"]["_audit_row_index"]) == {100, 200, 300, 400}
    counts = result["fumble_recovery_counts"].to_dict()
    assert counts["defteam"] == 1
    assert counts["same_team_as_fumbler"] == 1
    contexts = result["fumble_context_counts"].to_dict()
    assert contexts["scrimmage_offensive_fumble_recovered_by_defense_candidate"] == 1
    assert contexts["recovered_by_fumbling_team"] == 1
    assert contexts["punt_muff_or_receiving_team_fumble_recovered_by_kicking_team_candidate"] == 1


def test_keeps_recovery_and_return_yards_separate():
    result = build_turnover_transition_audit(_raw(), _anomalies())
    fumbles = result["fumbles"].set_index("play_id")
    assert fumbles.loc[10, "recovery_yards_num"] == 12
    assert fumbles.loc[10, "return_yards_num"] == 0
    assert not bool(fumbles.loc[10, "recovery_return_yards_equal"])


def test_interception_return_team_and_score_delta():
    result = build_turnover_transition_audit(_raw(), _anomalies())
    row = result["interceptions"].iloc[0]
    assert bool(row["return_team_matches_defteam"])
    assert row["defteam_score_delta"] == 6


def test_rejects_non_unique_raw_index():
    raw = pd.concat([_raw(), _raw().iloc[[0]]])
    with pytest.raises(ValueError, match="index must be unique"):
        build_turnover_transition_audit(raw, _anomalies())


def test_rejects_missing_source_index():
    with pytest.raises(ValueError, match="absent from raw_pbp"):
        build_turnover_transition_audit(_raw(), pd.DataFrame([
            {"audit_event": "fumble_lost", "_audit_row_index": 999}
        ]))



def test_turnover_audit_reports_next_live_scrimmage_possession():
    result = build_turnover_transition_audit(_raw(), _anomalies())
    sequence = result["next_live_scrimmage"].set_index("_audit_row_index")
    assert sequence.loc[100, "next_live_play_id"] == 15
    assert sequence.loc[100, "next_possession_relation"] == "next_scrimmage_defteam"
    assert sequence.loc[200, "next_live_play_status"] == "skipped_return_touchdown"
    assert sequence.loc[300, "next_live_play_id"] == 50
    assert sequence.loc[300, "next_possession_relation"] == "next_scrimmage_posteam"
    assert sequence.loc[400, "next_possession_relation"] == "next_scrimmage_posteam"
    compact = result["rows"].set_index("_audit_row_index")
    assert compact.loc[100, "next_posteam"] == "BBB"
    assert compact.loc[400, "next_yardline_100"] == 70
