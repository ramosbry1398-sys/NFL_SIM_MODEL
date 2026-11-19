import numpy as np
import pandas as pd

from target_pool_outcome_audit import audit_target_pool_outcomes


def _rows():
    rows = []
    for event in ("field_goal", "punt", "kickoff", "extra_point",
                  "two_point", "penalty", "interception", "fumble_lost"):
        for i in range(30):
            r = {
                "season": 2025, "week": 9, "game_date": "2025-10-25",
                "play_type": event, "posteam": "CHI", "penalty_team": "CHI",
                "field_goal_attempt": 0, "field_goal_result": "made",
                "punt_attempt": 0, "punt_blocked": 0,
                "kickoff_attempt": 0, "extra_point_attempt": 0,
                "extra_point_result": "good", "two_point_attempt": 0,
                "two_point_conv_result": "success", "penalty": 0,
                "penalty_type": "Offensive Holding", "penalty_yards": 10,
                "interception": 0, "interception_player_id": "def1",
                "fumble_lost": 0, "fumble_recovery_1_team": "GB",\n                "fumble_recovery_1_yards": 0,
                "kick_distance": 42, "return_yards": 0, "touchback": 0,\n                "return_touchdown": 0, "punt_inside_twenty": 0,\n                "punt_in_endzone": 0, "punt_out_of_bounds": 0,\n                "punt_downed": 0, "punt_fair_catch": 0,\n                "kickoff_in_endzone": 0, "kickoff_out_of_bounds": 0,\n                "kickoff_downed": 0, "kickoff_fair_catch": 0,
            }
            if event == "field_goal":
                r["field_goal_attempt"] = 1
            elif event == "punt":
                r["punt_attempt"] = 1
            elif event == "kickoff":
                r["kickoff_attempt"] = 1
                if i == 0:
                    r["return_yards"] = np.nan
            elif event == "extra_point":
                r["extra_point_attempt"] = 1
            elif event == "two_point":
                r["two_point_attempt"] = 1
            elif event == "penalty":
                r["penalty"] = 1
            elif event == "interception":
                r["interception"] = 1
            elif event == "fumble_lost":
                r["fumble_lost"] = 1
            rows.append(r)
    return pd.DataFrame(rows)


def test_selected_tier_reports_true_usable_rows_and_kickoff_alias():
    targets = pd.DataFrame([{
        "game_id": "2025_10_CHI_GB", "season": 2025, "week": 10,
        "game_date": "2025-11-01", "home_team": "CHI", "away_team": "GB",
    }])
    report = audit_target_pool_outcomes(
        _rows(), targets, recent_weeks=8, min_sample=30
    )
    assert len(report) == 16
    ko = report.loc[
        report.event.eq("kickoff") & report.team.eq("CHI")
    ].iloc[0]
    assert ko.selected_source == "team_recent"
    assert ko.tier_counts["team_recent"] == 30
    assert ko.tier_usable_counts["team_recent"] == 29
    assert not ko.selected_tier_field_complete
    assert ko.resolved_aliases == {
        "kickoff_return_yards": "return_yards",
        "kickoff_touchback": "touchback",
    }


def test_penalties_remain_blocked_for_rule_decision_layer():
    targets = pd.DataFrame([{
        "game_id": "2025_10_CHI_GB", "season": 2025, "week": 10,
        "game_date": "2025-11-01", "home_team": "CHI", "away_team": "GB",
    }])
    report = audit_target_pool_outcomes(
        _rows(), targets, recent_weeks=8, min_sample=30,
        events=("penalty",),
    )
    assert set(report.execution_gate) == {"blocked_rule_decision_layer"}


def test_same_date_and_target_week_are_excluded():
    raw = _rows()
    same_day = raw.iloc[[0]].copy()
    same_day["game_date"] = "2025-11-01"
    later_week = raw.iloc[[1]].copy()
    later_week["week"], later_week["game_date"] = 10, "2025-11-02"
    raw = pd.concat([raw, same_day, later_week], ignore_index=True)
    targets = pd.DataFrame([{
        "game_id": "2025_10_CHI_GB", "season": 2025, "week": 10,
        "game_date": "2025-11-01", "home_team": "CHI", "away_team": "GB",
    }])
    report = audit_target_pool_outcomes(
        raw, targets, recent_weeks=8, min_sample=30,
        events=("field_goal",),
    )
    chi = report.loc[report.team.eq("CHI")].iloc[0]
    assert chi.event_rows_pregame == 30
