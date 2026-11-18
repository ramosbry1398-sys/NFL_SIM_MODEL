"""Tests for raw-PBP empirical event sampling."""
import numpy as np
import pandas as pd
import pytest
from special_event_sampler import EmpiricalEventSampler, EventSamplerError


def _raw_events():
    rows = []
    for i in range(40):
        rows.append({
            "season": 2025, "week": 8 if i < 20 else 9,
            "game_date": "2025-10-18" if i < 20 else "2025-10-25",
            "play_type": "field_goal", "posteam": "CHI" if i % 2 else "GB",
            "defteam": "GB" if i % 2 else "CHI", "field_goal_attempt": 1,
            "field_goal_result": "made" if i % 3 else "missed",
            "kick_distance": 38 + i % 20, "punt_attempt": 0, "punt_blocked": 0,
            "return_yards": 0, "kickoff_attempt": 0, "extra_point_attempt": 0,
            "extra_point_result": None, "two_point_attempt": 0,
            "two_point_conv_result": None, "penalty": 0, "penalty_type": None,
            "penalty_yards": np.nan, "penalty_team": None, "interception": 0,
            "interception_player_id": None, "fumble_lost": 0,
            "fumble_recovery_1_team": None,
        })
    for i in range(12):
        rows.append({
            "season": 2025, "week": 9, "game_date": "2025-10-25",
            "play_type": "punt", "posteam": "CHI", "defteam": "GB",
            "field_goal_attempt": 0, "field_goal_result": None, "kick_distance": 45,
            "punt_attempt": 1, "punt_blocked": int(i == 0), "return_yards": i % 9,
            "kickoff_attempt": 0, "extra_point_attempt": 0, "extra_point_result": None,
            "two_point_attempt": 0, "two_point_conv_result": None, "penalty": 0,
            "penalty_type": None, "penalty_yards": np.nan, "penalty_team": None,
            "interception": 0, "interception_player_id": None, "fumble_lost": 0,
            "fumble_recovery_1_team": None,
        })
    for _ in range(12):
        rows.append({
            "season": 2025, "week": 9, "game_date": "2025-10-25",
            "play_type": "pass", "posteam": "CHI", "defteam": "GB",
            "field_goal_attempt": 0, "field_goal_result": None, "kick_distance": np.nan,
            "punt_attempt": 0, "punt_blocked": 0, "return_yards": 0,
            "kickoff_attempt": 0, "extra_point_attempt": 0, "extra_point_result": None,
            "two_point_attempt": 0, "two_point_conv_result": None, "penalty": 1,
            "penalty_type": "Offensive Holding", "penalty_yards": 10,
            "penalty_team": "CHI", "interception": 0, "interception_player_id": None,
            "fumble_lost": 0, "fumble_recovery_1_team": None,
        })
    return pd.DataFrame(rows)


def test_cutoff_excludes_target_week_and_same_date():
    raw = _raw_events()
    extra = raw.iloc[0].copy()
    extra["week"], extra["game_date"] = 10, "2025-11-01"
    raw = pd.concat([raw, extra.to_frame().T], ignore_index=True)
    sampler = EmpiricalEventSampler(raw, 2025, 10, 2, min_sample=10, game_date="2025-10-25")
    assert sampler.frame["week"].max() == 8
    assert (pd.to_datetime(sampler.frame["game_date"]).dt.date <
            pd.Timestamp("2025-10-25").date()).all()


def test_field_goal_sampling_returns_observed_outcome_and_audit():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    result = sampler.sample("field_goal", "CHI", np.random.default_rng(4))
    assert result["row"]["field_goal_result"] in {"made", "missed"}
    assert result["row"]["kick_distance"] >= 18
    assert result["n"] >= 10
    assert sampler.audit[-1]["event"] == "field_goal"


def test_punt_and_penalty_sample_actual_event_rows():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=10)
    punt = sampler.sample("punt", "CHI", np.random.default_rng(1))
    penalty = sampler.sample("penalty", "CHI", np.random.default_rng(2))
    assert punt["row"]["punt_attempt"] == 1
    assert penalty["row"]["penalty_type"] == "Offensive Holding"
    assert penalty["row"]["penalty_team"] == "CHI"


def test_undersized_pool_fails_closed():
    sampler = EmpiricalEventSampler(_raw_events(), 2025, 10, 2, min_sample=13)
    with pytest.raises(EventSamplerError, match="below min_sample"):
        sampler.sample("punt", "CHI", np.random.default_rng(1))


def test_missing_event_schema_fails_closed():
    sampler = EmpiricalEventSampler(_raw_events().drop(columns=["field_goal_result"]),
                                    2025, 10, 2, min_sample=10)
    with pytest.raises(EventSamplerError, match="schema incomplete"):
        sampler.sample("field_goal", "CHI", np.random.default_rng(1))
