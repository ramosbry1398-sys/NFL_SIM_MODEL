import pandas as pd
import pytest

from empirical_game_factory import _restrict_profiles_to_matchup


def _profiles():
    return pd.DataFrame([
        {"team": "PHI", "player_id": "p1", "position": "QB", "last_week": 202510},
        {"team": "PHI", "player_id": "p2", "position": "RB", "last_week": 202510},
        {"team": "DET", "player_id": "d1", "position": "QB", "last_week": 202510},
        {"team": "DET", "player_id": "d2", "position": "WR", "last_week": 202510},
        {"team": "KC", "player_id": "k1", "position": "QB", "last_week": 202510},
    ])


def test_matchup_profile_universe_excludes_every_third_team():
    result = _restrict_profiles_to_matchup(_profiles(), "phi", "DET")
    assert set(result["team"]) == {"PHI", "DET"}
    assert set(result["player_id"]) == {"p1", "p2", "d1", "d2"}
    assert not result["player_id"].duplicated().any()


def test_matchup_profile_universe_fails_when_home_team_has_no_profiles():
    profiles = _profiles().loc[lambda frame: frame["team"].ne("PHI")]
    with pytest.raises(ValueError, match="no eligible pregame player profiles.*PHI"):
        _restrict_profiles_to_matchup(profiles, "PHI", "DET")


def test_matchup_profile_universe_fails_when_away_team_has_no_profiles():
    profiles = _profiles().loc[lambda frame: frame["team"].ne("DET")]
    with pytest.raises(ValueError, match="no eligible pregame player profiles.*DET"):
        _restrict_profiles_to_matchup(profiles, "PHI", "DET")


def test_traded_player_is_assigned_to_latest_pregame_team_only():
    profiles = pd.concat([
        _profiles(),
        pd.DataFrame([
            {"team": "PHI", "player_id": "traded", "position": "WR", "last_week": 202508},
            {"team": "DET", "player_id": "traded", "position": "WR", "last_week": 202510},
        ]),
    ], ignore_index=True)
    result = _restrict_profiles_to_matchup(profiles, "PHI", "DET")
    traded = result.loc[result["player_id"].eq("traded")]
    assert len(traded) == 1
    assert traded.iloc[0]["team"] == "DET"


def test_traded_player_with_tied_latest_team_assignment_fails_closed():
    profiles = pd.concat([
        _profiles(),
        pd.DataFrame([
            {"team": "PHI", "player_id": "traded", "position": "WR", "last_week": 202510},
            {"team": "DET", "player_id": "traded", "position": "WR", "last_week": 202510},
        ]),
    ], ignore_index=True)
    with pytest.raises(ValueError, match="latest pregame week is tied"):
        _restrict_profiles_to_matchup(profiles, "PHI", "DET")
