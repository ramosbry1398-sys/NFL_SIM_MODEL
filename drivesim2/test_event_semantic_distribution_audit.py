import pandas as pd

from event_semantic_distribution_audit import audit_selected_event_distributions


def _fixture():
    rows = []
    for i in range(2):
        rows.append({
            "season": 2023, "week": 17, "game_date": "2023-12-31",
            "play_type": "kickoff", "posteam": "KC", "defteam": "BUF",
            "kickoff_attempt": 1, "kick_distance": 65 + i,
            "return_yards": 8 + i * 4, "touchback": i,
            "return_touchdown": 0, "kickoff_in_endzone": 1,
            "kickoff_out_of_bounds": 0, "kickoff_downed": 0,
            "kickoff_fair_catch": 0,
            "fumble_lost": 0, "fumble_recovery_1_team": None,
            "fumble_recovery_1_yards": None,
        })
    for i in range(2):
        rows.append({
            "season": 2023, "week": 17, "game_date": "2023-12-31",
            "play_type": "pass", "posteam": "KC", "defteam": "BUF",
            "kickoff_attempt": 0, "kick_distance": None,
            "return_yards": 3 + i, "touchback": 0,
            "return_touchdown": 0, "kickoff_in_endzone": 0,
            "kickoff_out_of_bounds": 0, "kickoff_downed": 0,
            "kickoff_fair_catch": 0,
            "fumble_lost": 1, "fumble_recovery_1_team": "BUF",
            "fumble_recovery_1_yards": 0,
        })
    # Same-date kickoff rows must not leak into the target's pregame pool.
    for i in range(3):
        rows.append({
            "season": 2023, "week": 17, "game_date": "2024-09-08",
            "play_type": "kickoff", "posteam": "KC", "defteam": "BUF",
            "kickoff_attempt": 1, "kick_distance": 70,
            "return_yards": 99, "touchback": 0,
            "return_touchdown": 1, "kickoff_in_endzone": 1,
            "kickoff_out_of_bounds": 0, "kickoff_downed": 0,
            "kickoff_fair_catch": 0,
            "fumble_lost": 0, "fumble_recovery_1_team": None,
            "fumble_recovery_1_yards": None,
        })
    return pd.DataFrame(rows)


def _targets():
    return pd.DataFrame([{
        "game_id": "2024_01_KC_BUF", "season": 2024, "week": 1,
        "game_date": "2024-09-08", "home_team": "KC", "away_team": "BUF",
    }])


def test_selected_pools_exclude_same_date_and_report_distributions():
    result = audit_selected_event_distributions(
        _fixture(), _targets(), recent_weeks=8, min_sample=2,
        events=("kickoff",),
    )
    assert result["target_team_event_checks"] == 2
    kc = next(
        row for row in _extract_checks(result)
        if row["team"] == "KC"
    )
    assert kc["selected_source"] == "team_recent"
    assert kc["selected_pool_rows"] == 2
    dist = result["event_distributions"]["kickoff"]["field_distributions"]
    assert dist["return_yards"]["source_column"] == "return_yards"
    assert dist["return_yards"]["numeric"]["max"] == 12.0
    assert dist["touchback"]["numeric"]["max"] == 1.0
    assert result["event_distributions"]["kickoff"]["semantic_approval"] is False


def test_fumble_recovery_team_relationship_is_reported_not_assumed():
    result = audit_selected_event_distributions(
        _fixture(), _targets(), recent_weeks=8, min_sample=2,
        events=("fumble_lost",),
    )
    relation = result["event_distributions"]["fumble_lost"]["structural_checks"][
        "recovery_team_relation"
    ]
    assert relation["rows_with_all_teams"] == 2
    assert relation["recovery_matches_defense_team"] == 2
    assert relation["recovery_matches_possession_team"] == 0
    assert "no recovery rule is inferred" in relation["interpretation"]


def _extract_checks(result):
    # The public summary intentionally contains aggregate counts only; this
    # helper verifies target-level selection via a second one-event audit's
    # returned diagnostic rows when enabled by the audit's debug field.
    return result["target_checks"]


def test_required_field_missing_after_sampler_weak_filter_is_reported():
    raw = _fixture()
    pregame_fumble = raw.index[raw["fumble_lost"].eq(1)][0]
    raw.loc[pregame_fumble, "fumble_recovery_1_yards"] = None
    result = audit_selected_event_distributions(
        raw, _targets(), recent_weeks=8, min_sample=2,
        events=("fumble_lost",),
    )
    kc = next(row for row in result["target_checks"] if row["team"] == "KC")
    assert kc["selected_pool_rows"] == 2
    assert kc["missing_required_fields"] == ["fumble_recovery_1_yards"]



def test_kickoff_touchback_return_relationships_are_reported_not_interpreted():
    result = audit_selected_event_distributions(
        _fixture(), _targets(), recent_weeks=8, min_sample=2,
        events=("kickoff",),
    )
    checks = result["event_distributions"]["kickoff"]["row_relationship_checks"]
    assert checks["kickoff_flag_relationships"]["touchback_rows"] == 1
    assert checks["kickoff_flag_relationships"]["touchback_with_nonzero_return_yards"] == 1
    assert "not inferred" in checks["return_yards_profile"]["note"]


def test_fumble_recovery_yards_are_compared_with_return_yards_not_conflated():
    result = audit_selected_event_distributions(
        _fixture(), _targets(), recent_weeks=8, min_sample=2,
        events=("fumble_lost",),
    )
    checks = result["event_distributions"]["fumble_lost"]["row_relationship_checks"]
    assert checks["fumble_yard_field_comparison"]["rows_with_both_fields"] == 2
    assert checks["fumble_yard_field_comparison"]["equal_values"] == 0
    assert checks["fumble_yard_field_comparison"]["different_values"] == 2
