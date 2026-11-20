import numpy as np
import pandas as pd
import pytest

from game_state import GameState
from opening_drive_index import EmpiricalOpeningDriveIndex, OpeningDriveError


def _pbp():
    rows = []
    opening = [
        ("HOME", 75), ("AWAY", 68), ("HOME", 80),
        ("HOME", 72), ("AWAY", 77), ("HOME", 65),
    ]
    for i, (role, spot) in enumerate(opening, start=1):
        home, away = "HOME", "AWAY"
        posteam = home if role == "HOME" else away
        rows.append({
            "season": 2025, "week": i, "game_id": f"GAME_{i}",
            "play_id": 1, "posteam": posteam,
            "home_team": home, "away_team": away,
            "yardline_100": spot, "play_type": "run",
            "rush_attempt": 1, "rusher_player_id": f"{posteam}_RB",
        })
        # A later play must never be mistaken for the opening play.
        rows.append({
            "season": 2025, "week": i, "game_id": f"GAME_{i}",
            "play_id": 2, "posteam": away if posteam == home else home,
            "home_team": home, "away_team": away,
            "yardline_100": 50, "play_type": "pass",
            "pass_attempt": 1,
        })
    return pd.DataFrame(rows)


def test_opening_drive_index_samples_first_offense_and_field_position_jointly():
    index = EmpiricalOpeningDriveIndex(
        _pbp(), target_season=2025, target_week=7,
        recent_weeks=6, min_sample=6,
    )
    assert len(index.frame) == 6
    assert set(index.frame["_yardline"]) == {65, 68, 72, 75, 77, 80}
    state, audit = index.initialize_state("H", "A", np.random.default_rng(5))
    assert isinstance(state, GameState)
    assert state.possession in {"H", "A"}
    assert state.yardline_100 in {65, 68, 72, 75, 77, 80}
    assert state.distance == min(10, state.yardline_100)
    assert audit["opening_sample_n"] == 6


def test_opening_drive_index_uses_regular_season_history_only():
    frame = _pbp()
    frame["season_type"] = "REG"
    postseason = frame.iloc[[0]].copy()
    postseason["game_id"] = "POSTSEASON"
    postseason["season_type"] = "POST"
    index = EmpiricalOpeningDriveIndex(
        pd.concat([frame, postseason], ignore_index=True),
        target_season=2025, target_week=7,
        recent_weeks=6, min_sample=6,
    )
    assert "POSTSEASON" not in set(index.frame["game_id"])
    assert set(index.frame["season_type"]) == {"REG"}


def test_opening_drive_index_is_seed_reproducible_and_cutoff_strict():
    frame = _pbp()
    target = frame.iloc[[0]].copy()
    target["week"] = 7
    target["game_id"] = "TARGET"
    frame = pd.concat([frame, target], ignore_index=True)
    index = EmpiricalOpeningDriveIndex(
        frame, target_season=2025, target_week=7,
        recent_weeks=6, min_sample=6,
    )
    a = index.sample("HOME", "AWAY", np.random.default_rng(77))
    b = index.sample("HOME", "AWAY", np.random.default_rng(77))
    assert a == b
    assert "TARGET" not in set(index.frame["game_id"])


def test_opening_drive_index_fails_closed_below_support():
    index = EmpiricalOpeningDriveIndex(
        _pbp().head(2), target_season=2025, target_week=7,
        recent_weeks=6, min_sample=3,
    )
    with pytest.raises(OpeningDriveError, match="below min_sample"):
        index.sample("HOME", "AWAY", np.random.default_rng(1))


def test_opening_drive_index_rejects_invalid_game_teams():
    index = EmpiricalOpeningDriveIndex(
        _pbp(), target_season=2025, target_week=7,
        recent_weeks=6, min_sample=6,
    )
    with pytest.raises(ValueError, match="distinct"):
        index.sample("HOME", "HOME", np.random.default_rng(1))
