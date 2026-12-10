import pandas as pd
import pytest

from source_transition_reconciliation import audit_special_transition_rows


def _raw():
    return pd.DataFrame([
        {"season": 2025, "week": 1, "game_id": "G1", "play_id": 10,
         "season_type": "REG", "play_type": "kickoff", "kickoff_attempt": 1,
         "own_kickoff_recovery": 0, "return_touchdown": 0, "posteam": None,
         "desc": "Kickoff", "qtr": 1, "game_seconds_remaining": 800},
        {"season": 2025, "week": 1, "game_id": "G1", "play_id": 11,
         "season_type": "REG", "play_type": "run", "rush_attempt": 1,
         "posteam": "HOME", "yardline_100": 75, "down": 1, "ydstogo": 10,
         "qtr": 1, "game_seconds_remaining": 790},
        {"season": 2025, "week": 1, "game_id": "G2", "play_id": 20,
         "season_type": "REG", "play_type": "kickoff", "kickoff_attempt": 1,
         "own_kickoff_recovery": 1, "return_touchdown": 0, "posteam": "AWAY",
         "desc": "Onside kick recovered by kicking team", "qtr": 2,
         "game_seconds_remaining": 400},
        {"season": 2025, "week": 1, "game_id": "G2", "play_id": 21,
         "season_type": "REG", "play_type": "run", "rush_attempt": 1,
         "posteam": "AWAY", "yardline_100": 40, "down": 1, "ydstogo": 10,
         "qtr": 2, "game_seconds_remaining": 395},
        {"season": 2025, "week": 1, "game_id": "G3", "play_id": 30,
         "season_type": "REG", "play_type": "kickoff", "kickoff_attempt": 1,
         "return_touchdown": 1, "posteam": None, "desc": "Kickoff return touchdown",
         "qtr": 4, "game_seconds_remaining": 0},
        {"season": 2025, "week": 1, "game_id": "G3", "play_id": 31,
         "season_type": "REG", "play_type": "extra_point", "posteam": "HOME"},
        {"season": 2025, "week": 1, "game_id": "G3", "play_id": 32,
         "season_type": "REG", "play_type": "kickoff", "kickoff_attempt": 1,
         "return_touchdown": 0, "posteam": "HOME", "desc": "Kickoff"},
        {"season": 2025, "week": 1, "game_id": "G3", "play_id": 33,
         "season_type": "REG", "play_type": "run", "rush_attempt": 1,
         "posteam": "AWAY", "yardline_100": 75, "down": 1, "ydstogo": 10},
        {"season": 2025, "week": 1, "game_id": "G4", "play_id": 40,
         "season_type": "POST", "play_type": "punt", "punt_attempt": 1,
         "return_touchdown": 0, "posteam": "HOME", "desc": "Punt"},
    ])


def test_audit_reconciles_archive_and_regular_season_flags_separately():
    summary, detail = audit_special_transition_rows(_raw())
    assert summary["structured_flag_counts_all"]["kickoff_attempt"] == 4
    assert summary["structured_flag_counts_regular_season"]["own_kickoff_recovery"] == 1
    assert summary["structured_flag_counts_all"]["return_touchdown"] == 1
    assert summary["description_special_match_count_all"] >= 4


def test_audit_pairs_ordinary_kickoff_and_same_team_recovery_to_next_live_play():
    _, detail = audit_special_transition_rows(_raw())
    kickoff = detail.loc[detail["play_id"].isin([10, 20])].set_index("play_id")
    assert kickoff.loc[10, "next_live_status"] == "paired"
    assert kickoff.loc[10, "next_live_posteam"] == "HOME"
    assert kickoff.loc[20, "next_live_status"] == "paired"
    assert kickoff.loc[20, "next_live_posteam"] == "AWAY"
    assert bool(kickoff.loc[20, "structured_own_kickoff_recovery"])


def test_audit_does_not_pair_return_touchdown_across_try_and_kickoff():
    _, detail = audit_special_transition_rows(_raw())
    row = detail.loc[detail["play_id"].eq(30)].iloc[0]
    assert row["next_live_status"] == "not_paired_return_touchdown"
    assert pd.isna(row["next_live_play_id"])


def test_audit_requires_stable_game_play_identity():
    with pytest.raises(ValueError, match="identity columns"):
        audit_special_transition_rows(pd.DataFrame({"game_id": ["G1"]}))



def test_penalty_audit_exports_structured_rows_without_guessing_enforcement():
    from source_transition_reconciliation import audit_penalty_transition_rows

    raw = _raw()
    raw.loc[0, "penalty"] = 1
    raw.loc[0, "penalty_team"] = "AWAY"
    raw.loc[0, "penalty_type"] = "False Start"
    raw.loc[0, "penalty_yards"] = 5
    raw.loc[0, "no_play"] = 1
    summary, detail = audit_penalty_transition_rows(raw)

    assert summary["structured_penalty_rows"] == 1
    assert summary["penalty_field_report"]["penalty_type"]["value_counts"] == {
        "False Start": 1
    }
    assert detail.iloc[0]["play_id"] == 10
    assert summary["classification_policy"].startswith("No accepted/declined")

def test_penalty_audit_preserves_immediate_source_rows_without_skipping_no_play():
    from source_transition_reconciliation import audit_penalty_transition_rows

    raw = pd.DataFrame([
        {
            "season": 2025, "week": 1, "game_id": "P1", "play_id": 10,
            "season_type": "REG", "play_type": "no_play", "penalty": 1,
            "penalty_team": "OFF", "penalty_type": "False Start",
            "penalty_yards": 5, "posteam": "OFF", "defteam": "DEF",
            "qtr": 1, "game_seconds_remaining": 800,
        },
        {
            "season": 2025, "week": 1, "game_id": "P1", "play_id": 20,
            "season_type": "REG", "play_type": "no_play", "penalty": 0,
            "posteam": "OFF", "defteam": "DEF",
            "qtr": 1, "game_seconds_remaining": 795,
        },
        {
            "season": 2025, "week": 1, "game_id": "P1", "play_id": 30,
            "season_type": "REG", "play_type": "pass", "pass_attempt": 1,
            "penalty": 0, "posteam": "OFF", "defteam": "DEF",
            "down": 1, "ydstogo": 10, "yardline_100": 75,
            "qtr": 1, "game_seconds_remaining": 790,
        },
    ])

    summary, detail = audit_penalty_transition_rows(raw)
    row = detail.iloc[0]

    assert summary["structured_penalty_rows"] == 1
    assert row["next_live_play_id"] == 30
    assert row["source_next_1_play_id"] == 20
    assert row["source_next_1_play_type"] == "no_play"
    assert row["source_next_2_play_id"] == 30
    assert row["source_next_2_play_type"] == "pass"
    assert "no intervening rows are skipped" in summary["source_sequence_policy"]
    assert "accepted/declined/offsetting" in summary["classification_policy"]

