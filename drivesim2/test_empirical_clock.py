import numpy as np
import pandas as pd
import pytest

from empirical_clock import EmpiricalClockError, EmpiricalPlayClock


def _pbp():
    rows = []
    for game_num in range(4):
        times = [900, 875, 860, 840, 825]
        actions = ["pass", "run", "punt", "field_goal", "pass"]
        for i, (seconds, action) in enumerate(zip(times, actions)):
            rows.append({
                "season": 2025, "week": game_num + 1,
                "game_id": f"GAME_{game_num}", "play_id": i + 1,
                "qtr": 1, "game_seconds_remaining": seconds,
                "posteam": "HOME", "play_type": action,
                "pass_attempt": int(action == "pass"),
                "rush_attempt": int(action == "run"),
                "punt_attempt": int(action == "punt"),
                "field_goal_attempt": int(action == "field_goal"),
            })
    return pd.DataFrame(rows)


def test_clock_model_learns_action_specific_elapsed_time_with_strict_cutoff():
    frame = _pbp()
    target = frame.iloc[0].copy()
    target["week"] = 5
    target["game_id"] = "TARGET"
    target["play_id"] = 1
    frame = pd.concat([frame, pd.DataFrame([target])], ignore_index=True)
    clock = EmpiricalPlayClock(
        frame, target_season=2025, target_week=5,
        recent_weeks=4, min_sample=4,
    )
    assert not clock.frame["_week"].ge(5).any()
    elapsed, source, n = clock.sample("pass", np.random.default_rng(1))
    assert elapsed in (15, 25)
    assert source == "recent_pass_clock"
    assert n >= 4


def test_clock_model_uses_regular_season_history_only():
    frame = _pbp()
    frame["season_type"] = "REG"
    postseason = frame.iloc[:2].copy()
    postseason["game_id"] = "POSTSEASON"
    postseason["season_type"] = "POST"
    postseason["play_id"] = [1, 2]
    postseason["game_seconds_remaining"] = [900, 850]
    clock = EmpiricalPlayClock(
        pd.concat([frame, postseason], ignore_index=True),
        target_season=2025, target_week=5,
        recent_weeks=4, min_sample=4,
    )
    assert "POSTSEASON" not in set(clock.frame["game_id"])
    assert set(clock.frame["season_type"]) == {"REG"}


def test_clock_model_excludes_period_boundary_intervals():
    frame = _pbp().iloc[:2].copy()
    frame.loc[frame.index[0], "qtr"] = 1
    frame.loc[frame.index[1], "qtr"] = 2
    with pytest.raises(EmpiricalClockError, match="same-period"):
        EmpiricalPlayClock(
            frame, target_season=2025, target_week=5,
            recent_weeks=4, min_sample=1,
        )


def test_clock_model_fails_closed_below_action_support():
    frame = _pbp()
    clock = EmpiricalPlayClock(
        frame, target_season=2025, target_week=5,
        recent_weeks=4, min_sample=5,
    )
    with pytest.raises(EmpiricalClockError, match="no clock pool meets min_sample"):
        clock.sample("punt", np.random.default_rng(2))



def test_clock_model_retains_long_same_period_stoppage_intervals():
    frame = _pbp().iloc[:2].copy()
    frame.loc[frame.index[1], "game_seconds_remaining"] = 700
    clock = EmpiricalPlayClock(
        frame, target_season=2025, target_week=5,
        recent_weeks=4, min_sample=1,
    )
    assert clock.frame["_elapsed"].tolist() == [200.0]
