import numpy as np
import pandas as pd
import pytest

from game_model_context import EmpiricalGameContext, GameModelConfig


def _raw_pbp():
    rows = []
    for week in range(1, 7):
        home, away = "HOME", "AWAY"
        opening_team = home if week % 2 else away
        events = [
            ("run", opening_team, 1, 10, 75, 900),
            ("pass", opening_team, 2, 5, 70, 875),
            ("punt", opening_team, 4, 8, 45, 850),
            ("field_goal", opening_team, 4, 6, 25, 825),
            ("run", away if opening_team == home else home, 1, 10, 75, 800),
        ]
        for play_id, (action, team, down, distance, spot, seconds) in enumerate(events, 1):
            rows.append({
                "season": 2025, "season_type": "REG", "week": week,
                "game_id": f"GAME_{week}", "play_id": play_id,
                "posteam": team, "home_team": home, "away_team": away,
                "play_type": action, "down": down, "ydstogo": distance,
                "yardline_100": spot, "qtr": 1,
                "game_seconds_remaining": seconds,
                "pass_attempt": int(action == "pass"),
                "rush_attempt": int(action == "run"),
                "punt_attempt": int(action == "punt"),
                "field_goal_attempt": int(action == "field_goal"),
                "rusher_player_id": f"{team}_RB" if action == "run" else None,
            })
        is_home_try = opening_team == home
        rows.append({
            "season": 2025, "season_type": "REG", "week": week,
            "game_id": f"GAME_{week}", "play_id": 6,
            "posteam": opening_team, "home_team": home, "away_team": away,
            "play_type": "extra_point" if is_home_try else "pass",
            "qtr": 1, "game_seconds_remaining": 790,
            "extra_point_attempt": int(is_home_try),
            "two_point_attempt": int(not is_home_try),
        })
    return pd.DataFrame(rows)


def _context():
    return EmpiricalGameContext(
        _raw_pbp(), target_season=2025, target_week=7,
        config=GameModelConfig(
            recent_weeks=6, recency_decay=0.9,
            min_opening_sample=6, min_decision_sample=1,
            min_clock_sample=1, min_try_sample=1,
        ),
    )


def test_game_context_initializes_state_and_samples_decision_and_clock():
    context = _context()
    rng = np.random.default_rng(2026)
    state, opening_audit = context.initialize_game("HOME", "AWAY", rng)
    assert state.possession in {"HOME", "AWAY"}
    assert state.yardline_100 == 75
    assert opening_audit["opening_sample_n"] == 6

    action, decision_source, decision_n = context.choose_decision(state, rng)
    assert action == "run"
    assert decision_source in {"team_situation_recent", "team_week_recent"}
    assert decision_n >= 1

    elapsed, clock_source, clock_n = context.sample_elapsed(action, rng)
    assert elapsed == 25
    assert clock_source == "recent_run_clock"
    assert clock_n >= 1

    try_type, try_source, try_n = context.choose_try(state, rng)
    assert try_type == ("extra_point" if state.possession == "HOME" else "two_point")
    assert try_source == "team_period_recent"
    assert try_n == 3


def test_game_context_is_reproducible_with_a_shared_seed():
    a, b = _context(), _context()
    state_a, audit_a = a.initialize_game("HOME", "AWAY", np.random.default_rng(7))
    state_b, audit_b = b.initialize_game("HOME", "AWAY", np.random.default_rng(7))
    assert state_a == state_b
    assert audit_a == audit_b
    decision_a = a.choose_decision(state_a, np.random.default_rng(8))
    decision_b = b.choose_decision(state_b, np.random.default_rng(8))
    assert decision_a == decision_b
    clock_a = a.sample_elapsed("run", np.random.default_rng(9))
    clock_b = b.sample_elapsed("run", np.random.default_rng(9))
    assert clock_a == clock_b
    try_a = a.choose_try(state_a, np.random.default_rng(10))
    try_b = b.choose_try(state_b, np.random.default_rng(10))
    assert try_a == try_b


@pytest.mark.parametrize("kwargs", [
    {"recent_weeks": 0},
    {"min_opening_sample": 0},
    {"min_decision_sample": -1},
    {"min_clock_sample": True},
    {"min_try_sample": 0},
    {"recency_decay": 0},
    {"max_elapsed_seconds": 901},
])
def test_game_context_config_fails_fast(kwargs):
    with pytest.raises(ValueError):
        GameModelConfig(**kwargs)
