import numpy as np
import pandas as pd
import pytest

from drivesim2_empirical import (
    SimConfig, SimulationDataError, _EmpiricalOutcomeIndex,
    _attach_week_age, _choose_role_player, simulate_matchup,
)


def _outcomes():
    rows = []
    for week in range(1, 11):
        for team in ("HOME", "AWAY"):
            for action in ("pass", "run"):
                rows.append({
                    "season": 2025, "week": week, "posteam": team, "action": action,
                    "sample_count": 20, "mean_yards": 6.0,
                    "completion_rate": 0.65 if action == "pass" else 0.0,
                    "sack_rate": 0.04 if action == "pass" else 0.0,
                    "interception_rate": 0.02 if action == "pass" else 0.0,
                    "fumble_lost_rate": 0.01,
                    "historical_td_rate": 0.04,
                    "historical_first_down_rate": 0.25,
                })
    return pd.DataFrame(rows)


def _fixtures():
    pbp_rows = []
    pg_rows = []
    call_rows = []
    pos_rows = []
    for week in range(1, 11):
        for team, opponent in (("HOME", "AWAY"), ("AWAY", "HOME")):
            game_id = f"2025_{week:02d}_{team}"
            for i in range(40):
                action = "pass" if i % 2 == 0 else "run"
                row = {
                    "season": 2025, "week": week, "game_id": game_id,
                    "game_date": f"2025-{(week + 1):02d}-01",
                    "season_type": "REG", "posteam": team, "defteam": opponent,
                    "action": action, "play_type": action, "down": 1,
                    "down_bucket": "1", "ydstogo": 10, "distance_bucket": "long",
                    "yardline_100": 50, "field_bucket": "midfield",
                    "yards_gained": 8 if action == "pass" else 5,
                    "pass_attempt": int(action == "pass"),
                    "complete_pass": int(action == "pass"),
                    "incomplete_pass": 0, "sack": 0, "interception": 0,
                    "fumble_lost": 0, "first_down": 0,
                    "touchdown": 0, "pass_touchdown": 0, "rush_touchdown": 0,
                    "passing_yards": 8 if action == "pass" else np.nan,
                    "receiving_yards": 8 if action == "pass" else np.nan,
                    "rushing_yards": 5 if action == "run" else np.nan,
                    "passer_player_id": f"{team}_QB" if action == "pass" else None,
                    "rusher_player_id": f"{team}_RB" if action == "run" else None,
                    "receiver_player_id": f"{team}_WR" if action == "pass" else None,
                }
                pbp_rows.append(row)
            for pid, pos, carries, targets, rec, py, ry, rcy in (
                (f"{team}_QB", "QB", 2, 0, 0, 220, 5, 0),
                (f"{team}_RB", "RB", 15, 3, 2, 0, 65, 20),
                (f"{team}_WR", "WR", 0, 9, 6, 0, 0, 75),
                (f"{team}_TE", "TE", 0, 4, 3, 0, 0, 35),
            ):
                pg_rows.append({
                    "season": 2025, "week": week, "team": team,
                    "player_id": pid, "player_name": pid, "position_clean": pos,
                    "carries": carries, "targets": targets, "receptions": rec,
                    "passing_yards": py, "rushing_yards": ry, "receiving_yards": rcy,
                    "offense_snaps": 55, "offense_pct": 0.8,
                    "passing_tds": 1 if pos == "QB" else 0,
                    "rushing_tds": 0, "receiving_tds": 0,
                })
            for down in (1, 2, 3, 4):
                for distance in ("short", "medium", "long", "very_long"):
                    for field in ("goal", "red_zone", "plus", "midfield", "backed_up"):
                        for action in ("pass", "run"):
                            call_rows.append({
                                "season": 2025, "week": week, "posteam": team,
                                "down_bucket": float(down), "distance_bucket": distance,
                                "field_bucket": field, "action": action,
                                "play_count": 10, "situation_total": 20,
                                "action_rate": 0.5,
                            })
            for pos, carries_sum, targets_sum in (
                ("QB", 2, 0), ("RB", 15, 3), ("WR", 0, 9), ("TE", 0, 4),
            ):
                pos_rows.append({
                    "season": 2025, "week": week, "team": team,
                    "model_position": pos, "carries_sum": carries_sum,
                    "targets_sum": targets_sum,
                })
    return (
        pd.DataFrame(pbp_rows), pd.DataFrame(pg_rows),
        pd.DataFrame(call_rows), pd.DataFrame(call_rows),
        pd.DataFrame(pos_rows),
    )


def test_new_core_is_seeded_and_generates_player_statlines():
    pbp, players, situation, weekly, positions = _fixtures()
    cfg = SimConfig(
        n_simulations=3, recent_weeks=8, recent_team_games=8,
        min_situation_plays=5, min_outcome_pool=5,
        min_player_outcomes=1000, roster_lookback_weeks=8,
    )
    kwargs = dict(
        home_team="HOME", away_team="AWAY", target_season=2025,
        target_week=11, target_date="2025-11-15",
        scrimmage_pbp=pbp, player_games=players,
        team_situation_playcalling=situation,
        team_week_playcalling=weekly,
        player_team_week_position=positions,
        team_situation_outcomes=_outcomes(), config=cfg, seed=123,
    )
    a = simulate_matchup(**kwargs)
    b = simulate_matchup(**kwargs)
    pd.testing.assert_frame_equal(a["statlines"], b["statlines"])
    assert len(a["team_audit"]) == 6
    assert set(a["statlines"]["team"]) == {"HOME", "AWAY"}
    assert set(a["statlines"]["position"]) >= {"QB", "RB", "WR", "TE"}
    assert (a["team_audit"]["simulated_scrimmage_plays"] >= cfg.min_plays_per_team).all()


def test_passing_and_receiving_stats_remain_coherent():
    pbp, players, situation, weekly, positions = _fixtures()
    result = simulate_matchup(
        "HOME", "AWAY", 2025, 11, "2025-11-15", pbp, players,
        situation, weekly, positions, team_situation_outcomes=_outcomes(),
        config=SimConfig(n_simulations=2, min_player_outcomes=1000,
                         min_outcome_pool=5, recent_team_games=8),
        seed=7,
    )
    stats = result["statlines"]
    for (_, _), team_rows in stats.groupby(["simulation_id", "team"]):
        qb = team_rows.loc[team_rows["position"].eq("QB")].iloc[0]
        assert int(qb["completions"]) == int(team_rows["receptions"].sum())
        assert int(qb["passing_yards"]) == int(team_rows["receiving_yards"].sum())
        assert int(qb["passing_tds"]) == int(team_rows["receiving_tds"].sum())


def test_target_week_rows_are_excluded_from_player_history_and_outcome_pool():
    pbp, players, situation, weekly, positions = _fixtures()
    # A target-week record with huge usage must not change the prior player profile.
    extra = players.iloc[[0]].copy()
    extra["season"], extra["week"], extra["passing_yards"] = 2025, 11, 9999
    players = pd.concat([players, extra], ignore_index=True)
    result = simulate_matchup(
        "HOME", "AWAY", 2025, 11, "2025-11-15", pbp, players,
        situation, weekly, positions,
        config=SimConfig(n_simulations=1, min_player_outcomes=1000,
                         min_outcome_pool=5, recent_team_games=8),
        seed=9,
    )
    assert result["metadata"]["pregame_cutoff"] == "season/week strictly before 2025/11"


def test_missing_empirical_history_fails_closed():
    pbp, players, situation, weekly, positions = _fixtures()
    with pytest.raises(SimulationDataError, match="No pregame empirical"):
        simulate_matchup(
            "HOME", "AWAY", 2025, 1, "2025-09-01",
            pbp, players, situation, weekly, positions,
            config=SimConfig(n_simulations=1),
        )


def test_optional_pregame_roster_restricts_player_pool():
    pbp, players, situation, weekly, positions = _fixtures()
    roster = pd.DataFrame([
        {"team": team, "player_id": f"{team}_{pos}", "position": pos}
        for team in ("HOME", "AWAY") for pos in ("QB", "RB", "WR")
    ])
    result = simulate_matchup(
        "HOME", "AWAY", 2025, 11, "2025-11-15", pbp, players,
        situation, weekly, positions, roster,
        team_situation_outcomes=_outcomes(),
        config=SimConfig(n_simulations=1, min_player_outcomes=1000,
                         min_outcome_pool=5, recent_team_games=8),
        seed=4,
    )
    assert not result["statlines"]["player_id"].str.endswith("_TE").any()



def test_aggregated_outcomes_are_returned_as_pregame_calibration_reference():
    pbp, players, situation, weekly, positions = _fixtures()
    result = simulate_matchup(
        "HOME", "AWAY", 2025, 11, "2025-11-15", pbp, players,
        situation, weekly, positions, team_situation_outcomes=_outcomes(),
        config=SimConfig(n_simulations=1, min_player_outcomes=1000,
                         min_outcome_pool=5, recent_team_games=8),
        seed=22,
    )
    reference = result["outcome_reference"]
    assert set(reference["team"]) == {"HOME", "AWAY"}
    assert set(reference["action"]) == {"pass", "run"}
    assert (reference["weighted_sample_count"] > 0).all()



def test_outcome_sampler_uses_opponent_defense_situation_pool():
    pbp, _, _, _, _ = _fixtures()
    indexed = _attach_week_age(pbp)
    sampler = _EmpiricalOutcomeIndex(
        indexed,
        SimConfig(recent_weeks=8, min_player_outcomes=1000, min_outcome_pool=5),
    )
    row, source, n = sampler.sample(
        "NO_OFFENSE_HISTORY", "AWAY", "pass", 1, 10, 50,
        "UNKNOWN_QB", np.random.default_rng(3),
    )
    assert source == "defense_recent_situation"
    assert n >= 5
    assert row["defteam"] == "AWAY"

def test_role_selection_uses_hierarchical_position_prior_without_zero_usage_floor():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "WR1", "position": "WR", "targets_pbp_w": 80.0},
        {"team": "HOME", "player_id": "WR_ZERO", "position": "WR", "targets_pbp_w": 0.0},
        {"team": "HOME", "player_id": "TE1", "position": "TE", "targets_pbp_w": 20.0},
    ])
    rng = np.random.default_rng(2025)
    selected = [
        _choose_role_player(
            profiles, "HOME", "REC", rng,
            position_usage={"WR": 0.8, "TE": 0.2},
        )["player_id"]
        for _ in range(3000)
    ]
    counts = pd.Series(selected).value_counts(normalize=True)
    assert "WR_ZERO" not in counts.index
    assert counts["TE1"] == pytest.approx(0.20, abs=0.035)
    assert counts["WR1"] == pytest.approx(0.80, abs=0.035)


def test_role_selection_fails_closed_when_no_player_has_role_usage():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "WR_ZERO", "position": "WR", "targets_pbp_w": 0.0},
        {"team": "HOME", "player_id": "TE_ZERO", "position": "TE", "targets_pbp_w": 0.0},
    ])
    with pytest.raises(SimulationDataError, match="zero-usage player"):
        _choose_role_player(
            profiles, "HOME", "REC", np.random.default_rng(1),
            position_usage={"WR": 0.8, "TE": 0.2},
        )

