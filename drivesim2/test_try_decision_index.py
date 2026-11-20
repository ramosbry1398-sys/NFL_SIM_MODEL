import numpy as np
import pandas as pd
import pytest

from try_decision_index import EmpiricalTryDecisionIndex, TryDecisionError


def _pbp():
    rows = []
    for week in range(1, 7):
        rows.append({
            "season": 2025, "season_type": "REG", "week": week,
            "game_id": f"G{week}", "play_id": 10, "posteam": "HOME",
            "qtr": 1, "extra_point_attempt": int(week % 2 == 1),
            "two_point_attempt": int(week % 2 == 0),
        })
        rows.append({
            "season": 2025, "season_type": "REG", "week": week,
            "game_id": f"G{week}", "play_id": 11, "posteam": "AWAY",
            "qtr": 1, "extra_point_attempt": int(week % 2 == 0),
            "two_point_attempt": int(week % 2 == 1),
        })
    return pd.DataFrame(rows)


def test_try_decision_index_learns_team_and_period_choice():
    index = EmpiricalTryDecisionIndex(
        _pbp(), target_season=2025, target_week=7,
        recent_weeks=6, min_sample=3,
    )
    home, source, n = index.choose("HOME", 1, np.random.default_rng(1))
    away, _, _ = index.choose("AWAY", 1, np.random.default_rng(2))
    assert home == "extra_point"
    assert away == "two_point"
    assert source == "team_period_recent"
    assert n == 6


def test_try_decision_index_falls_back_to_league_when_team_is_unseen():
    index = EmpiricalTryDecisionIndex(
        _pbp(), target_season=2025, target_week=7,
        recent_weeks=6, min_sample=3,
    )
    choice, source, n = index.choose("UNKNOWN", 1, np.random.default_rng(3))
    assert choice in {"extra_point", "two_point"}
    assert source == "league_period_recent"
    assert n == 12


def test_try_decision_index_excludes_postseason_and_target_week():
    frame = _pbp()
    postseason = frame.iloc[[0]].copy()
    postseason["season_type"] = "POST"
    postseason["week"] = 6
    target_week = frame.iloc[[1]].copy()
    target_week["week"] = 7
    index = EmpiricalTryDecisionIndex(
        pd.concat([frame, postseason, target_week], ignore_index=True),
        target_season=2025, target_week=7,
        recent_weeks=6, min_sample=3,
    )
    assert len(index.frame) == 12
    assert set(index.frame["season_type"]) == {"REG"}
    assert index.frame["_week"].max() == 6


def test_try_decision_index_rejects_ambiguous_dual_attempt_flags():
    frame = _pbp()
    frame.loc[0, "two_point_attempt"] = 1
    with pytest.raises(TryDecisionError, match="both an extra-point and two-point"):
        EmpiricalTryDecisionIndex(
            frame, target_season=2025, target_week=7,
            recent_weeks=6, min_sample=1,
        )


def test_try_decision_index_fails_closed_below_support():
    with pytest.raises(TryDecisionError, match="no try-decision pool meets"):
        EmpiricalTryDecisionIndex(
            _pbp().iloc[:1], target_season=2025, target_week=7,
            recent_weeks=6, min_sample=3,
        ).choose("UNKNOWN", 1, np.random.default_rng(4))
