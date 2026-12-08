import pandas as pd
import pytest

from kickoff_transition_audit import (
    KickoffAuditError,
    audit_kickoff_transition_pools,
)


def _raw():
    rows = []
    for week, date in ((7, "2025-10-12"), (8, "2025-10-19")):
        for team, opp in (("CHI", "GB"), ("GB", "CHI")):
            for i in range(3):
                game_id = f"PBPGAME_{week}_{team}_{i}"
                rows.append({
                    "game_id": game_id,
                    "play_id": 1,
                    "season": 2025,
                    "season_type": "REG",
                    "week": week,
                    "game_date": date,
                    "play_type": "kickoff",
                    "posteam": team,
                    "defteam": opp,
                    "return_team": team,
                    "yardline_100": 35,
                    "yrdln": f"{team} 35",
                    "kick_distance": 65,
                    "kickoff_attempt": 1,
                    "kickoff_returner_player_id": f"ret-{i}" if i else None,
                    "kickoff_return_yards": 20 + i,
                    "kickoff_touchback": int(i == 0),
                    "return_yards": 20 + i,
                    "touchback": int(i == 0),
                    "kickoff_in_endzone": int(i == 0),
                    "kickoff_out_of_bounds": 0,
                    "kickoff_downed": 0,
                    "kickoff_fair_catch": 0,
                    "return_touchdown": int(i == 2),
                    "game_seconds_remaining": 1800,
                    "qtr": 2,
                })
                rows.append({
                    "game_id": game_id,
                    "play_id": 2,
                    "season": 2025,
                    "season_type": "REG",
                    "week": week,
                    "game_date": date,
                    "play_type": "run",
                    "posteam": team,
                    "defteam": opp,
                    "yardline_100": 75 if i == 0 else 65,
                    "rush_attempt": 1,
                    "rusher_player_id": f"rb-{i}",
                    "game_seconds_remaining": 1780,
                    "qtr": 2,
                })
    return pd.DataFrame(rows)


def _targets():
    return pd.DataFrame([{
        "game_id": f"2025_10_CHI_GB_{i}",
        "season": 2025,
        "week": 10,
        "game_date": "2025-10-26",
        "home_team": "CHI",
        "away_team": "GB",
    } for i in range(50)])


def test_audit_uses_exact_frozen_target_count_and_strict_pregame_cutoff():
    raw = _raw()
    target = _targets()
    # Add target-week rows: none may enter the selected pools.
    target_row = raw.iloc[0].copy()
    target_row["week"] = 10
    target_row["game_date"] = "2025-10-26"
    raw = pd.concat([raw, pd.DataFrame([target_row])], ignore_index=True)
    report = audit_kickoff_transition_pools(
        raw, target, recent_weeks=2, min_sample=3
    )
    assert report["target_games"] == 50
    assert report["target_team_checks"] == 100
    assert report["supported_checks"] == 100
    assert report["unsupported_checks"] == 0
    assert report["selected_pool_field_report"]["kick_distance"]["numeric"]["max"] == 65


def test_audit_reports_alias_equality_without_assuming_semantic_equivalence():
    raw = _raw()
    raw.loc[raw.index[0], "kickoff_return_yards"] = 24
    target = _targets()
    report = audit_kickoff_transition_pools(raw, target, recent_weeks=2, min_sample=3)
    # The production sampler now uses nflverse's generic return_yards field;
    # the obsolete kickoff_return_yards alias is not part of its sampled schema.
    assert "kickoff_vs_generic_return_yards" not in report["row_relationship_checks"]
    assert report["semantic_approval"] is False
    assert report["execution_gate"].startswith("blocked_")


def test_audit_reports_team_labels_without_asserting_kicking_or_receiving_team():
    report = audit_kickoff_transition_pools(
        _raw(), _targets(), recent_weeks=2, min_sample=3
    )
    labels = report["row_relationship_checks"]["team_label_comparisons"]
    assert labels["return_team_matches_posteam"] > 0
    assert labels["return_team_matches_defteam"] == 0
    assert "posteam, defteam, and return_team relate" in report["limitations"][0]


def test_invalid_target_manifest_fails_closed():
    with pytest.raises(KickoffAuditError, match="exactly 50"):
        audit_kickoff_transition_pools(
            _raw(), _targets().head(49), recent_weeks=2, min_sample=3
        )


def test_missing_required_kickoff_source_field_fails_closed():
    with pytest.raises(KickoffAuditError, match="kickoff_attempt"):
        audit_kickoff_transition_pools(
            _raw().drop(columns=["kickoff_attempt"]),
            _targets(),
            recent_weeks=2,
            min_sample=3,
        )



def test_kickoff_audit_excludes_postseason_event_pools_when_season_type_exists():
    raw = _raw()
    postseason = raw.copy()
    postseason["season_type"] = "POST"
    postseason["week"] = 6
    postseason["game_date"] = "2025-09-28"
    baseline = audit_kickoff_transition_pools(
        raw, _targets(), recent_weeks=2, min_sample=3
    )
    augmented = audit_kickoff_transition_pools(
        pd.concat([raw, postseason], ignore_index=True),
        _targets(), recent_weeks=2, min_sample=3,
    )
    assert (
        augmented["selected_pool_rows_with_duplicates_across_target_checks"]
        == baseline["selected_pool_rows_with_duplicates_across_target_checks"]
    )



def test_kickoff_audit_compares_next_live_offense_and_field_position():
    report = audit_kickoff_transition_pools(
        _raw(), _targets(), recent_weeks=2, min_sample=3
    )
    sequence = report["row_relationship_checks"]["next_live_scrimmage"]
    assert sequence["next_posteam_matches_posteam"] > 0
    assert sequence["next_posteam_matches_return_team"] > 0
    assert sequence["next_posteam_matches_defteam"] == 0
    assert sequence["status_counts"]["skipped_return_touchdown"] > 0
    assert sequence["next_yardline_100_numeric"]["min"] == 65
    assert sequence["next_yardline_100_numeric"]["max"] == 75
    assert report["semantic_approval"] is False



def test_kickoff_audit_handles_zero_supported_pools_without_sequence_merge_error():
    report = audit_kickoff_transition_pools(
        _raw(), _targets(), recent_weeks=2, min_sample=1000
    )
    assert report["unsupported_checks"] == 100
    assert report["selected_pool_rows_with_duplicates_across_target_checks"] == 0
    assert report["next_live_scrimmage"].empty
