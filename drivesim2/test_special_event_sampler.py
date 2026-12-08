"""Tests for raw-PBP empirical special-event sampling."""
import numpy as np
import pandas as pd
import pytest
from special_event_sampler import EmpiricalEventSampler, EventSamplerError, audit_event_outcomes, audit_event_support


def _raw_events():
    rows = []
    for i in range(40):
        rows.append({
            "season": 2025, "week": 8 if i < 20 else 9,
            "game_date": "2025-10-18" if i < 20 else "2025-10-25",
            "play_type": "field_goal", "posteam": "CHI" if i % 2 else "GB",
            "penalty_team": None, "field_goal_attempt": 1,
            "field_goal_result": "made" if i % 3 else "missed",
            "kick_distance": 38 + i % 20, "kicker_player_id": "K1", "punt_attempt": 0, "punt_blocked": 0,
            "punt_inside_twenty": 0, "punt_in_endzone": 0, "punt_out_of_bounds": 0,
            "punt_downed": 0, "punt_fair_catch": 0, "return_yards": 0,
            "kickoff_attempt": 0, "kickoff_returner_player_id": None,
            "kickoff_return_yards": np.nan, "kickoff_touchback": 0,
            "kickoff_in_endzone": 0, "kickoff_out_of_bounds": 0,
            "kickoff_downed": 0, "kickoff_fair_catch": 0,
            "extra_point_attempt": 0, "extra_point_result": None,
            "two_point_attempt": 0, "two_point_conv_result": None,
            "penalty": 0, "penalty_type": None, "penalty_yards": np.nan,
            "penalty_declined": 0, "penalty_offsetting": 0, "penalty_no_play": 0,
            "penalty_first_down": 0, "interception": 0, "interception_player_id": None,
            "fumble_lost": 0, "fumble_recovery_1_team": None,
            "fumble_recovery_1_yards": np.nan,
        })
    for i in range(35):
        rows.append({
            "season": 2025, "week": 9, "game_date": "2025-10-25",
            "play_type": "punt", "posteam": "CHI", "penalty_team": None,
            "field_goal_attempt": 0, "field_goal_result": None, "kick_distance": 45,
            "punt_attempt": 1, "punter_player_id": "P1", "punt_blocked": int(i == 0), "punt_inside_twenty": int(i < 8),
            "punt_in_endzone": 0, "punt_out_of_bounds": 0, "punt_downed": 0,
            "punt_fair_catch": 0, "return_yards": i % 9,
            "punt_returner_player_id": "punt_ret" if i % 9 else None,
            "kickoff_attempt": 0,
            "kickoff_returner_player_id": None, "kickoff_return_yards": np.nan,
            "kickoff_touchback": 0, "kickoff_in_endzone": 0, "kickoff_out_of_bounds": 0,
            "kickoff_downed": 0, "kickoff_fair_catch": 0, "extra_point_attempt": 0,
            "extra_point_result": None, "two_point_attempt": 0, "two_point_conv_result": None,
            "penalty": 0, "penalty_type": None, "penalty_yards": np.nan,
            "penalty_declined": 0, "penalty_offsetting": 0, "penalty_no_play": 0,
            "penalty_first_down": 0, "interception": 0, "interception_player_id": None,
            "fumble_lost": 0, "fumble_recovery_1_team": None, "fumble_recovery_1_yards": np.nan,
        })
    for i in range(35):
        rows.append({
            "season": 2025, "week": 9, "game_date": "2025-10-25",
            "play_type": "pass", "posteam": "CHI", "penalty_team": "CHI",
            "field_goal_attempt": 0, "field_goal_result": None, "kick_distance": np.nan,
            "punt_attempt": 0, "punt_blocked": 0, "punt_inside_twenty": 0,
            "punt_in_endzone": 0, "punt_out_of_bounds": 0, "punt_downed": 0,
            "punt_fair_catch": 0, "return_yards": 0, "kickoff_attempt": 0,
            "kickoff_returner_player_id": None, "kickoff_return_yards": np.nan,
            "kickoff_touchback": 0, "kickoff_in_endzone": 0, "kickoff_out_of_bounds": 0,
            "kickoff_downed": 0, "kickoff_fair_catch": 0, "extra_point_attempt": 0,
            "extra_point_result": None, "two_point_attempt": 0, "two_point_conv_result": None,
            "penalty": 1, "penalty_type": "Offensive Holding", "penalty_yards": 10,
            "penalty_declined": 0, "penalty_offsetting": 0, "penalty_no_play": 0,
            "penalty_first_down": 0, "interception": 0, "interception_player_id": None,
            "fumble_lost": 0, "fumble_recovery_1_team": None, "fumble_recovery_1_yards": np.nan,
        })
    for i in range(35):
        rows.append({
            "season": 2025, "week": 9, "game_date": "2025-10-25",
            "play_type": "kickoff", "posteam": "GB", "penalty_team": None,
            "field_goal_attempt": 0, "field_goal_result": None, "kick_distance": 64,
            "punt_attempt": 0, "punt_blocked": 0, "punt_inside_twenty": 0,
            "punt_in_endzone": 0, "punt_out_of_bounds": 0, "punt_downed": 0,
            "punt_fair_catch": 0, "return_yards": 25 if i % 2 else 0, "kickoff_attempt": 1,
            "kickoff_returner_player_id": "ret1" if i % 2 else None,
            "kickoff_return_yards": 25 if i % 2 else np.nan,
            "kickoff_touchback": int(i % 2 == 0), "kickoff_in_endzone": 1,
            "kickoff_out_of_bounds": 0, "kickoff_downed": 0, "kickoff_fair_catch": 0,
            "extra_point_attempt": 0, "extra_point_result": None, "two_point_attempt": 0,
            "two_point_conv_result": None, "penalty": 0, "penalty_type": None,
            "penalty_yards": np.nan, "penalty_declined": 0, "penalty_offsetting": 0,
            "penalty_no_play": 0, "penalty_first_down": 0, "interception": 0,
            "interception_player_id": None, "fumble_lost": 0,
            "fumble_recovery_1_team": None, "fumble_recovery_1_yards": np.nan,
        })
    frame = pd.DataFrame(rows)
    frame["season_type"] = "REG"
    return frame


def test_event_sampler_uses_regular_season_history_only():
    raw = _raw_events()
    postseason = raw.loc[raw["play_type"].eq("kickoff")].copy()
    postseason["season_type"] = "POST"
    postseason["game_date"] = "2025-10-20"
    sampler = EmpiricalEventSampler(
        pd.concat([raw, postseason], ignore_index=True),
        2025, 10, 2, min_sample=10,
    )
    kickoff_rows = sampler._event_frame("kickoff")
    assert len(kickoff_rows) == 35
    assert set(kickoff_rows["season_type"]) == {"REG"}


def test_cutoff_excludes_target_week_and_same_date():
    raw = _raw_events()
    extra = raw.iloc[0].copy()
    extra["week"], extra["game_date"] = 10, "2025-11-01"
    raw = pd.concat([raw, extra.to_frame().T], ignore_index=True)
    sampler = EmpiricalEventSampler(raw, 2025, 10, 2, min_sample=30,
                                    game_date="2025-10-25")
    assert sampler.frame["week"].max() == 8
    assert (pd.to_datetime(sampler.frame["game_date"]).dt.date <
            pd.Timestamp("2025-10-25").date()).all()


def test_field_goal_sampler_uses_actual_attempt_and_outcome_fields():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    result = sampler.sample("field_goal", "CHI", np.random.default_rng(4))
    assert result["row"]["field_goal_result"] in {"made", "missed"}
    assert result["row"]["kick_distance"] >= 18
    assert result["row"]["kicker_player_id"] == "K1"
    assert result["source"] in {"team_recent", "team_full", "league_recent", "league_full"}


def test_punt_sampler_preserves_punt_specific_outcome_fields():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    result = sampler.sample("punt", "CHI", np.random.default_rng(1))
    assert result["row"]["punt_attempt"] == 1
    assert "punt_inside_twenty" in result["row"]
    assert result["row"]["return_yards"] >= 0
    assert "punt_returner_player_id" in result["row"]
    assert result["row"]["punter_player_id"] == "P1"


def test_kickoff_sampler_preserves_kickoff_return_and_touchback():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    result = sampler.sample("kickoff", "GB", np.random.default_rng(2))
    assert result["row"]["kickoff_attempt"] == 1
    assert "return_yards" in result["row"]
    assert "kickoff_touchback" in result["row"]


def test_penalty_sampler_conditions_on_penalized_team():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    result = sampler.sample("penalty", "CHI", np.random.default_rng(3))
    assert result["row"]["penalty_team"] == "CHI"
    assert result["row"]["penalty_type"] == "Offensive Holding"
    assert "penalty_declined" in result["row"]


def test_null_optional_return_fields_are_not_discarded():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    result = sampler.sample("kickoff", "GB", np.random.default_rng(5))
    assert "kickoff_return_yards" in result["row"]
    assert result["row"]["kickoff_touchback"] in {0, 1}


def test_undersized_pool_fails_closed():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=36)
    with pytest.raises(EventSamplerError, match="below min_sample"):
        sampler.sample("punt", "CHI", np.random.default_rng(1))


def test_missing_event_schema_fails_closed():
    sampler = EmpiricalEventSampler(_raw_events().drop(columns=["field_goal_result"]),
                                    2025, 10, 2, min_sample=10)
    with pytest.raises(EventSamplerError, match="schema incomplete"):
        sampler.sample("field_goal", "CHI", np.random.default_rng(1))


def test_coverage_reports_actual_nonnull_outcome_fields():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    report = sampler.coverage()
    assert report["kickoff"]["schema_ready"]
    assert report["kickoff"]["event_rows"] == 35
    assert report["kickoff"]["outcome_fields"]["return_yards"]["non_null"] == 35


def test_full_source_event_audit_reports_team_counts_and_outcome_coverage():
    report = audit_event_outcomes(_raw_events())
    kickoff = report["events"]["kickoff"]
    assert kickoff["event_rows"] == 35
    assert kickoff["team_counts"] == {"GB": 35}
    assert kickoff["outcomes"]["return_yards"]["non_null"] == 35
    assert kickoff["outcomes"]["kickoff_touchback"]["value_counts"] == {"1": 18, "0": 17}
    penalty = report["events"]["penalty"]
    assert penalty["complete_required_rows"] == 35
    assert penalty["outcomes"]["penalty_type"]["value_counts"]["Offensive Holding"] == 35


def test_support_reports_cutoff_specific_backoff_counts_without_sampling():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=30)
    report = sampler.support("kickoff", "GB")
    assert report["event"] == "kickoff"
    assert report["team"] == "GB"
    assert report["tier_counts"]["team_recent"] == 35
    assert report["tier_counts"]["team_full"] == 35
    assert report["tier_counts"]["league_full"] == 35
    assert report["selected_source"] == "team_recent"
    assert report["supported"] is True
    assert sampler.audit == []


def test_historical_support_audit_checks_both_teams_at_strict_game_cutoff():
    targets = pd.DataFrame([{
        "game_id": "2025_10_CHI_GB", "season": 2025, "week": 10,
        "game_date": "2025-10-30", "home_team": "CHI", "away_team": "GB",
    }])
    report = audit_event_support(_raw_events(), targets, recent_weeks=8,
                                 min_sample=30, events=("kickoff",))
    assert len(report) == 2
    gb = report.loc[report["team"].eq("GB")].iloc[0]
    chi = report.loc[report["team"].eq("CHI")].iloc[0]
    assert gb["tier_counts"]["team_recent"] == 35
    assert gb["selected_source"] == "team_recent"
    assert chi["tier_counts"]["team_recent"] == 0
    assert chi["selected_source"] == "league_recent"
    assert report["game_id"].eq("2025_10_CHI_GB").all()


def test_support_audit_tolerates_absent_optional_outcome_columns():
    raw = _raw_events().drop(columns=[
        "kickoff_return_yards", "kickoff_touchback",
        "penalty_declined", "penalty_first_down",
        "penalty_no_play", "penalty_offsetting",
    ])
    targets = pd.DataFrame([{
        "game_id": "2025_10_CHI_GB", "season": 2025, "week": 10,
        "game_date": "2025-10-30", "home_team": "CHI", "away_team": "GB",
    }])
    report = audit_event_support(
        raw, targets, recent_weeks=8, min_sample=30,
        events=("kickoff", "penalty"),
    )
    assert len(report) == 4
    kickoff_gb = report.loc[
        report["team"].eq("GB") & report["event"].eq("kickoff")
    ].iloc[0]
    assert kickoff_gb["selected_source"] == "team_recent"
    assert kickoff_gb["tier_counts"]["team_recent"] == 35
    penalty_chi = report.loc[
        report["team"].eq("CHI") & report["event"].eq("penalty")
    ].iloc[0]
    assert penalty_chi["selected_source"] == "team_recent"
    assert penalty_chi["tier_counts"]["team_recent"] == 35


def test_support_audit_retains_flag_columns_for_flag_driven_events():
    raw = _raw_events()
    templates = []
    cases = [
        ("two_point_attempt", "two_point_conv_result", "success", "GB", None),
        ("penalty", "penalty_type", "Offensive Holding", "CHI", "CHI"),
        ("interception", "interception_player_id", "def1", "CHI", None),
        ("fumble_lost", "fumble_recovery_1_team", "GB", "GB", None),
    ]
    for flag, outcome_col, outcome, posteam, penalty_team in cases:
        for _ in range(35):
            row = raw.iloc[0].copy()
            row["season"], row["week"], row["game_date"] = 2025, 9, "2025-10-25"
            row["play_type"], row["posteam"], row["penalty_team"] = "pass", posteam, penalty_team
            for flag_col in ("two_point_attempt", "penalty", "interception", "fumble_lost"):
                row[flag_col] = int(flag_col == flag)
            row[outcome_col] = outcome
            if flag == "fumble_lost":
                row["fumble_recovery_1_yards"] = 0
            templates.append(row)
    raw = pd.concat([raw, pd.DataFrame(templates)], ignore_index=True)
    targets = pd.DataFrame([{
        "game_id": "2025_10_CHI_GB", "season": 2025, "week": 10,
        "game_date": "2025-10-30", "home_team": "CHI", "away_team": "GB",
    }])
    report = audit_event_support(
        raw, targets, recent_weeks=8, min_sample=30,
        events=("two_point", "penalty", "interception", "fumble_lost"),
    )
    assert len(report) == 8
    for event, team in (("two_point", "GB"), ("penalty", "CHI"),
                        ("interception", "CHI"), ("fumble_lost", "GB")):
        row = report.loc[
            report["event"].eq(event) & report["team"].eq(team)
        ].iloc[0]
        assert row["tier_counts"]["team_recent"] >= 35
        assert row["selected_source"] == "team_recent"


def test_kickoff_sampler_can_filter_to_validated_transition_rows_before_threshold():
    raw = _raw_events()
    sampler = EmpiricalEventSampler(raw, 2025, 10, 2, min_sample=10)
    result = sampler.sample(
        "kickoff", "__DRIVESIM2_LEAGUE__", np.random.default_rng(19),
        row_filter=lambda row: row.get("kickoff_returner_player_id") == "ret1",
    )
    assert result["n"] == 17
    assert result["row"]["kickoff_returner_player_id"] == "ret1"

def test_kickoff_sampler_uses_raw_return_yards_without_legacy_column():
    raw = _raw_events().drop(columns=["kickoff_return_yards"])
    sampler = EmpiricalEventSampler(raw, 2025, 10, 2, min_sample=10)
    result = sampler.sample("kickoff", "GB", np.random.default_rng(22))
    assert result["row"]["return_yards"] in {0, 25}
    assert "kickoff_return_yards" not in result["row"]
