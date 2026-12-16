import pandas as pd
import pytest

from game_simulator import GameSimulator
from kicker_xp_profile import (
    KickerXPProfileError,
    build_kicker_xp_profile,
)


def _pbp_rows():
    rows = []
    for index in range(10):
        rows.append({
            "season": 2024, "week": 5 + index // 2,
            "posteam": "AAA", "kicker_player_id": 101,
            "extra_point_attempt": 1,
            "extra_point_result": "good" if index < 8 else "missed",
            "season_type": "REG", "game_id": f"A{index}",
            "play_id": index + 1,
        })
    for index in range(5):
        rows.append({
            "season": 2024, "week": 12 + index,
            "posteam": "BBB", "kicker_player_id": 202,
            "extra_point_attempt": 1,
            "extra_point_result": "good" if index < 2 else "missed",
            "season_type": "REG", "game_id": f"B{index}",
            "play_id": index + 1,
        })
    # Same target week: this attempt must not leak into the pregame profile.
    rows.append({
        "season": 2025, "week": 10, "posteam": "AAA",
        "kicker_player_id": 101, "extra_point_attempt": 1,
        "extra_point_result": "good", "season_type": "REG",
        "game_id": "FUTURE", "play_id": 1,
    })
    return pd.DataFrame(rows)


def test_profile_uses_current_team_kicker_historical_percentage_and_league_fallback():
    profile = build_kicker_xp_profile(
        _pbp_rows(), target_season=2025, target_week=10,
        min_kicker_attempts=10,
    )

    assert profile.team_kickers == {"AAA": "101", "BBB": "202"}
    assert profile.team_rates == {"AAA": pytest.approx(0.8)}
    assert profile.league_attempts == 15
    assert profile.league_rate == pytest.approx(10 / 15)


def test_game_uses_kicker_rate_and_logs_its_source():
    result = GameSimulator(
        seed=17,
        kicker_xp_rates={"HOME": 1.0},
        league_xp_rate=0.0,
    ).run("HOME", "AWAY", opening_possession="HOME")

    xp_lines = [line for line in result.play_by_play if "EXTRA POINT" in line]
    assert xp_lines
    assert all("EXTRA POINT GOOD (+1) [100.0% KICKER]" in line for line in xp_lines)


def test_missing_team_kicker_uses_league_rate():
    result = GameSimulator(
        seed=17,
        kicker_xp_rates={"AWAY": 1.0},
        league_xp_rate=0.0,
    ).run("HOME", "AWAY", opening_possession="HOME")

    xp_lines = [line for line in result.play_by_play if "EXTRA POINT" in line]
    assert xp_lines
    assert all("EXTRA POINT MISSED [0.0% LEAGUE AVG]" in line for line in xp_lines)


def test_invalid_kicker_rates_are_rejected():
    with pytest.raises(ValueError, match="league_xp_rate"):
        GameSimulator(league_xp_rate=1.1)
    with pytest.raises(ValueError, match="HOME"):
        GameSimulator(kicker_xp_rates={"HOME": -0.1})


def test_profile_requires_historical_extra_point_fields():
    with pytest.raises(KickerXPProfileError, match="missing required columns"):
        build_kicker_xp_profile(
            pd.DataFrame({"season": [2024]}),
            target_season=2025, target_week=1,
        )
