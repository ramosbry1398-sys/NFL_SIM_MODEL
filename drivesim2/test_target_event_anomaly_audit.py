import pandas as pd
import pytest

from target_event_anomaly_audit import extract_target_event_anomalies


def _targets():
    return pd.DataFrame([{
        "game_id": f"G{i}", "season": 2024, "week": 1,
        "game_date": "2024-09-08", "home_team": "AAA", "away_team": "BBB",
    } for i in range(50)])


def _raw():
    rows = []
    # Target kickoff with anomalous TD yardage and a valid game/play identity.
    rows.append({
        "game_id": "G0", "play_id": 1, "season": 2024, "week": 1,
        "game_date": "2024-09-08", "play_type": "kickoff",
        "kickoff_attempt": 1, "posteam": "AAA", "defteam": "BBB",
        "kick_distance": 65, "return_yards": 0, "return_touchdown": 1,
        "touchback": 0, "kickoff_in_endzone": 1, "kickoff_out_of_bounds": 0,
        "kickoff_downed": 0, "kickoff_fair_catch": 0,
    })
    # Include one ordinary play for each other frozen target game so the
    # fixture validates complete manifest coverage.
    for i in range(1, 50):
        rows.append({
            "game_id": f"G{i}", "play_id": 10 + i, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "play_type": "run",
            "kickoff_attempt": 0, "punt_attempt": 0,
        })
    # Ordinary play must not appear as an anomaly.
    rows.append({
        "game_id": "G0", "play_id": 2, "season": 2024, "week": 1,
        "game_date": "2024-09-08", "play_type": "run", "kickoff_attempt": 0,
        "punt_attempt": 0, "posteam": "AAA", "defteam": "BBB",
    })
    # Non-target game must be excluded even if it is anomalous.
    rows.append({
        "game_id": "OTHER", "play_id": 3, "season": 2024, "week": 1,
        "game_date": "2024-09-08", "play_type": "kickoff", "kickoff_attempt": 1,
        "kick_distance": 70, "return_yards": 150, "return_touchdown": 1,
    })
    return pd.DataFrame(rows)


def test_extracts_only_target_game_anomalies_and_preserves_identity():
    result = extract_target_event_anomalies(_raw(), _targets())
    assert result["target_games_found"] == 50
    assert result["target_pbp_rows"] == 51
    out = result["anomalies"]
    assert ((out["game_id"] == "G0") & (out["play_id"] == 1)).any()
    assert "return_touchdown_nonpositive_yards" in set(out["audit_reason"])
    assert not out["game_id"].eq("OTHER").any()


def test_requires_exactly_50_unique_target_ids():
    with pytest.raises(ValueError, match="exactly 50 unique"):
        extract_target_event_anomalies(_raw(), _targets().iloc[:2])


def test_fails_closed_if_frozen_game_missing_from_pbp():
    raw = _raw().loc[lambda x: x["game_id"].ne("G0")]
    with pytest.raises(ValueError, match="absent from raw PBP"):
        extract_target_event_anomalies(raw, _targets())
