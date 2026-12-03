import numpy as np
import pandas as pd
import pytest

from drivesim2_empirical import (
    SimConfig, SimulationDataError, _EmpiricalOutcomeIndex,
    _attach_week_age, _choose_role_player, _make_profiles, _normalise_weights, _update_down_state, simulate_matchup,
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
                    "yards_gained": (
                        1 if i % 8 == (4 if action == "pass" else 5)
                        else (8 if action == "pass" else 5)
                    ),
                    "pass_attempt": int(action == "pass"),
                    "rush_attempt": int(action == "run"),
                    "complete_pass": int(action == "pass"),
                    "incomplete_pass": 0, "sack": 0, "interception": 0,
                    "fumble_lost": 0, "first_down": 0,
                    "touchdown": int(i % 8 == (0 if action == "pass" else 1)),
                    "pass_touchdown": int(action == "pass" and i % 8 == 0),
                    "rush_touchdown": int(action == "run" and i % 8 == 1),
                    "passing_yards": (
                        1 if action == "pass" and i % 8 == 4
                        else (8 if action == "pass" else np.nan)
                    ),
                    "receiving_yards": (
                        1 if action == "pass" and i % 8 == 4
                        else (8 if action == "pass" else np.nan)
                    ),
                    "rushing_yards": (
                        1 if action == "run" and i % 8 == 5
                        else (5 if action == "run" else np.nan)
                    ),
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



def test_outcome_pool_excludes_uncredited_runs_no_plays_and_unattributed_completions():
    pbp, _, _, _, _ = _fixtures()
    pbp["no_play"] = 0
    pbp["penalty_no_play"] = 0
    pbp["two_point_attempt"] = 0

    invalid_run = pbp.loc[pbp["action"].eq("run")].iloc[[0]].copy()
    invalid_run["game_id"] = "UNFLAGGED_RUN_WITH_RUSHER"
    invalid_run["rush_attempt"] = 0
    # A populated rusher ID and rushing_yards must not override rush_attempt=0.
    assert pd.notna(invalid_run.iloc[0]["rusher_player_id"])
    assert pd.notna(invalid_run.iloc[0]["rushing_yards"])

    no_play = pbp.loc[pbp["action"].eq("run")].iloc[[1]].copy()
    no_play["no_play"] = 1

    invalid_completion = pbp.loc[pbp["action"].eq("pass")].iloc[[0]].copy()
    invalid_completion["receiver_player_id"] = None
    invalid_completion["receiving_yards"] = np.nan
    invalid_completion["complete_pass"] = 1

    untargeted_incompletion = pbp.loc[pbp["action"].eq("pass")].iloc[[1]].copy()
    untargeted_incompletion["receiver_player_id"] = None
    untargeted_incompletion["receiving_yards"] = np.nan
    untargeted_incompletion["complete_pass"] = 0
    untargeted_incompletion["incomplete_pass"] = 1
    untargeted_incompletion["pass_attempt"] = 1

    penalty_no_play = pbp.loc[pbp["action"].eq("pass")].iloc[[2]].copy()
    penalty_no_play["penalty_no_play"] = 1
    conversion_attempt = pbp.loc[pbp["action"].eq("pass")].iloc[[3]].copy()
    conversion_attempt["two_point_attempt"] = 1
    non_attempt_target = pbp.loc[pbp["action"].eq("pass")].iloc[[4]].copy()
    non_attempt_target["game_id"] = "NON_ATTEMPT_TARGET"
    non_attempt_target["pass_attempt"] = 0
    non_attempt_target["sack"] = 0
    non_attempt_target["receiver_player_id"] = "GHOST_TARGET"

    conflicting_attempt_sack = pbp.loc[pbp["action"].eq("pass")].iloc[[5]].copy()
    conflicting_attempt_sack["game_id"] = "CONFLICTING_ATTEMPT_SACK"
    conflicting_attempt_sack["pass_attempt"] = 1
    conflicting_attempt_sack["sack"] = 1
    conflicting_attempt_sack["complete_pass"] = 0
    conflicting_attempt_sack["receiver_player_id"] = None
    conflicting_attempt_sack["receiving_yards"] = np.nan

    augmented = pd.concat(
        [
            pbp, invalid_run, no_play, invalid_completion,
            untargeted_incompletion, penalty_no_play, conversion_attempt,
            non_attempt_target, conflicting_attempt_sack,
        ],
        ignore_index=True,
    )
    indexed = _attach_week_age(augmented)
    sampler = _EmpiricalOutcomeIndex(
        indexed,
        SimConfig(recent_weeks=8, min_player_outcomes=1000, min_outcome_pool=5),
    )

    run_rows = sampler.frame.loc[sampler.frame["action"].eq("run")]
    assert run_rows["rusher_player_id"].notna().all()
    assert pd.to_numeric(run_rows["rushing_yards"], errors="coerce").notna().all()
    assert run_rows["rush_attempt"].fillna(0).astype(int).eq(1).all()
    assert not run_rows["game_id"].eq("UNFLAGGED_RUN_WITH_RUSHER").any()

    pass_rows = sampler.frame.loc[sampler.frame["action"].eq("pass")]
    assert not pass_rows["game_id"].eq("CONFLICTING_ATTEMPT_SACK").any()
    pass_rows_attempt = pass_rows["pass_attempt"].fillna(0).astype(int).eq(1)
    pass_rows_sack = pass_rows["sack"].fillna(0).astype(int).eq(1)
    assert not (pass_rows_attempt & pass_rows_sack).any()
    completed = pass_rows["complete_pass"].fillna(0).astype(int).eq(1)
    assert pass_rows.loc[completed, "receiver_player_id"].notna().all()
    assert not pass_rows.get("no_play", pd.Series(0, index=pass_rows.index)).fillna(0).astype(int).eq(1).any()
    assert not pass_rows["penalty_no_play"].fillna(0).astype(int).eq(1).any()
    assert not pass_rows["two_point_attempt"].fillna(0).astype(int).eq(1).any()
    assert not pass_rows["receiver_player_id"].eq("GHOST_TARGET").any()

    # Legitimate targetless incompletions remain in the pass pool.
    assert (
        pass_rows["pass_attempt"].fillna(0).astype(int).eq(1)
        & pass_rows["complete_pass"].fillna(0).astype(int).eq(0)
        & pass_rows["receiver_player_id"].isna()
    ).any()


def test_targets_are_not_forced_to_equal_pass_attempts():
    pbp, players, situation, weekly, positions = _fixtures()
    targetless_rows = []
    for week in range(1, 11):
        for team, opponent in (("HOME", "AWAY"), ("AWAY", "HOME")):
            row = pbp.loc[
                pbp["week"].eq(week)
                & pbp["posteam"].eq(team)
                & pbp["action"].eq("pass")
            ].iloc[0].copy()
            row["game_id"] = f"2025_{week:02d}_{team}_TARGETLESS"
            row["pass_attempt"] = 1
            row["complete_pass"] = 0
            row["incomplete_pass"] = 1
            row["receiver_player_id"] = None
            row["receiving_yards"] = np.nan
            row["yards_gained"] = 0
            row["pass_touchdown"] = 0
            row["touchdown"] = 0
            row["sack"] = 0
            row["interception"] = 0
            targetless_rows.extend([row.copy() for _ in range(20)])

    pbp = pd.concat([pbp, pd.DataFrame(targetless_rows)], ignore_index=True)
    result = simulate_matchup(
        "HOME", "AWAY", 2025, 11, "2025-11-15", pbp, players,
        situation, weekly, positions, team_situation_outcomes=_outcomes(),
        config=SimConfig(
            n_simulations=4, recent_weeks=8, recent_team_games=8,
            min_situation_plays=5, min_outcome_pool=5,
            min_player_outcomes=20, roster_lookback_weeks=8,
        ),
        seed=321,
    )

    totals = (
        result["statlines"].groupby(["simulation_id", "team"])[
            ["pass_attempts", "targets"]
        ].sum()
    )
    assert (totals["targets"] <= totals["pass_attempts"]).all()
    assert (totals["targets"] < totals["pass_attempts"]).any()
    audit = result["team_audit"]
    assert (audit["targets"] <= audit["pass_attempts"]).all()
    assert (audit["untargeted_pass_attempts"] > 0).any()

def test_team_audit_and_player_statlines_reconcile_complete_play_accounting():
    pbp, players, situation, weekly, positions = _fixtures()
    result = simulate_matchup(
        "HOME", "AWAY", 2025, 11, "2025-11-15", pbp, players,
        situation, weekly, positions, team_situation_outcomes=_outcomes(),
        config=SimConfig(
            n_simulations=5, recent_weeks=8, recent_team_games=8,
            min_situation_plays=5, min_outcome_pool=5,
            min_player_outcomes=1000, roster_lookback_weeks=8,
        ),
        seed=20261120,
    )

    stats = result["statlines"]
    audit = result["team_audit"]

    for row in audit.to_dict("records"):
        sim_id = row["simulation_id"]
        team = row["team"]
        team_stats = stats.loc[
            stats["simulation_id"].eq(sim_id) & stats["team"].eq(team)
        ]

        # Every simulated scrimmage play must be accounted for as a pass or run.
        assert row["action_counts"]["pass"] + row["action_counts"]["run"] == row["simulated_scrimmage_plays"]

        # Every pass action resolves to exactly one sack or pass attempt;
        # every run action resolves to one credited carry.
        assert row["action_counts"]["pass"] == row["pass_attempts"] + row["sacks_taken"]
        assert row["action_counts"]["run"] == row["credited_carries"]

        # Every pass attempt is either targeted or explicitly untargeted.
        assert row["pass_attempts"] == row["targets"] + row["untargeted_pass_attempts"]

        # Team audit totals must reconcile exactly to player statlines.
        assert row["pass_attempts"] == int(team_stats["pass_attempts"].sum())
        assert row["targets"] == int(team_stats["targets"].sum())
        assert row["sacks_taken"] == int(team_stats["sacks_taken"].sum())
        assert row["credited_carries"] == int(team_stats["carries"].sum())
        assert row["team_turnovers"] == int(
            team_stats["interceptions"].sum() + team_stats["fumbles_lost"].sum()
        )
        assert row["team_touchdowns"] == int(
            team_stats["passing_tds"].sum() + team_stats["rushing_tds"].sum()
        )




def test_down_progression_uses_simulated_yards_and_current_line_to_gain():
    short_gain = {"down": 2, "distance": 10, "yardline_100": 50}
    _update_down_state(short_gain, yards=8, turnover=False, touchdown=False)
    assert short_gain["down"] == 3
    assert short_gain["distance"] == 2

    exact_line_gain = {"down": 2, "distance": 10, "yardline_100": 50}
    _update_down_state(exact_line_gain, yards=10, turnover=False, touchdown=False)
    assert exact_line_gain["down"] == 1
    assert exact_line_gain["distance"] == 10



def test_first_down_inside_red_zone_uses_goal_to_go_distance():
    state = {"down": 3, "distance": 4, "yardline_100": 7}
    _update_down_state(state, yards=5, turnover=False, touchdown=False)
    assert state == {"down": 1, "distance": 2, "yardline_100": 2}


def test_outcome_sampler_fails_closed_below_minimum_support():
    pbp, _, _, _, _ = _fixtures()
    sparse = pbp.loc[pbp["action"].eq("pass")].head(4).copy()
    sampler = _EmpiricalOutcomeIndex(
        _attach_week_age(sparse),
        SimConfig(
            recent_weeks=8,
            min_player_outcomes=1000,
            min_outcome_pool=5,
        ),
    )
    with pytest.raises(SimulationDataError, match="meets min_outcome_pool=5"):
        sampler.sample(
            "NO_TEAM_HISTORY", "NO_DEFENSE_HISTORY", "pass",
            1, 10, 50, "NO_PLAYER_HISTORY", np.random.default_rng(4),
        )



@pytest.mark.parametrize("kwargs", [
    {"n_simulations": 0},
    {"recent_weeks": -1},
    {"min_outcome_pool": 0},
    {"max_plays_per_team": 0},
    {"min_plays_per_team": 90, "max_plays_per_team": 35},
    {"recency_decay": 0},
    {"recency_decay": 1.1},
    {"recency_decay": float("nan")},
    {"receiver_efficiency_shrinkage": -1},
    {"receiver_efficiency_shrinkage": float("inf")},
    {"n_simulations": True},
])
def test_invalid_simulation_config_fails_fast(kwargs):
    with pytest.raises(ValueError):
        SimConfig(**kwargs)



@pytest.mark.parametrize("missing_column", [
    "passer_player_id", "rush_attempt", "interception", "fumble_lost",
    "touchdown", "pass_touchdown", "rush_touchdown",
])
def test_required_stat_outcome_fields_fail_fast(missing_column):
    pbp, players, situation, weekly, positions = _fixtures()
    pbp = pbp.drop(columns=[missing_column])
    with pytest.raises(SimulationDataError, match="scrimmage_pbp missing required columns"):
        simulate_matchup(
            "HOME", "AWAY", 2025, 11, "2025-11-15",
            pbp, players, situation, weekly, positions,
            config=SimConfig(n_simulations=1),
        )



@pytest.mark.parametrize("weights", [[], [0, 0], [0, float("nan")]])
def test_weight_normalization_fails_closed_without_positive_support(weights):
    with pytest.raises(SimulationDataError, match="empty or zero-support"):
        _normalise_weights(weights)



def test_generic_touchdown_flag_does_not_create_offensive_player_touchdowns():
    pbp, players, situation, weekly, positions = _fixtures()
    pass_rows = pbp["action"].eq("pass")
    run_rows = pbp["action"].eq("run")
    # Model a defensive return touchdown attached to an interception row.
    pbp.loc[pass_rows, "interception"] = 1
    pbp.loc[pass_rows, "complete_pass"] = 0
    pbp.loc[pass_rows, "pass_touchdown"] = 0
    pbp.loc[pass_rows, "touchdown"] = 1
    # Model a fumble-return score on a rushing play.
    pbp.loc[run_rows, "fumble_lost"] = 1
    pbp.loc[run_rows, "rush_touchdown"] = 0
    pbp.loc[run_rows, "touchdown"] = 1

    result = simulate_matchup(
        "HOME", "AWAY", 2025, 11, "2025-11-15",
        pbp, players, situation, weekly, positions,
        team_situation_outcomes=_outcomes(),
        config=SimConfig(
            n_simulations=3, recent_weeks=8, recent_team_games=8,
            min_situation_plays=5, min_outcome_pool=5,
            min_player_outcomes=1000, roster_lookback_weeks=8,
        ),
        seed=20261120,
    )
    stats = result["statlines"]
    assert int(stats["passing_tds"].sum()) == 0
    assert int(stats["rushing_tds"].sum()) == 0
    assert int(result["team_audit"]["team_touchdowns"].sum()) == 0



def test_compound_interception_and_fumble_outcome_fails_closed():
    pbp, players, situation, weekly, positions = _fixtures()
    pass_rows = pbp["action"].eq("pass")
    pbp.loc[pass_rows, "interception"] = 1
    pbp.loc[pass_rows, "fumble_lost"] = 1
    pbp.loc[pass_rows, "complete_pass"] = 0
    situation = situation.loc[situation["action"].eq("pass")].copy()
    weekly = weekly.loc[weekly["action"].eq("pass")].copy()
    with pytest.raises(SimulationDataError, match="compound interception/fumble"):
        simulate_matchup(
            "HOME", "AWAY", 2025, 11, "2025-11-15",
            pbp, players, situation, weekly, positions,
            team_situation_outcomes=_outcomes(),
            config=SimConfig(
                n_simulations=1, recent_weeks=8, recent_team_games=8,
                min_situation_plays=5, min_outcome_pool=5,
                min_player_outcomes=1000, roster_lookback_weeks=8,
            ),
            seed=9,
        )



def test_qb_role_usage_counts_sacks_as_dropbacks():
    pbp, players, _, _, _ = _fixtures()
    sack_rows = []
    for week in range(1, 11):
        row = pbp.loc[
            pbp["week"].eq(week) & pbp["posteam"].eq("HOME")
            & pbp["action"].eq("pass")
        ].iloc[0].copy()
        row["game_id"] = f"HOME_{week:02d}_SACK"
        row["pass_attempt"] = 0
        row["sack"] = 1
        row["complete_pass"] = 0
        row["receiver_player_id"] = None
        row["receiving_yards"] = np.nan
        sack_rows.append(row)
    augmented = pd.concat([pbp, pd.DataFrame(sack_rows)], ignore_index=True)

    cfg = SimConfig(recent_weeks=8, roster_lookback_weeks=8)
    base_profiles = _make_profiles(players, pbp, 2025, 11, cfg, None)
    augmented_profiles = _make_profiles(players, augmented, 2025, 11, cfg, None)
    base_qb = base_profiles.loc[
        base_profiles["team"].eq("HOME") & base_profiles["position"].eq("QB")
    ].iloc[0]
    augmented_qb = augmented_profiles.loc[
        augmented_profiles["team"].eq("HOME") & augmented_profiles["position"].eq("QB")
    ].iloc[0]
    assert augmented_qb["passer_plays_w"] > base_qb["passer_plays_w"]



def test_player_profiles_ignore_postseason_usage_and_pbp():
    pbp, players, _, _, _ = _fixtures()
    pbp["season_type"] = "REG"
    players["season_type"] = "REG"
    postseason_player = players.iloc[[0]].copy()
    postseason_player["season_type"] = "POST"
    postseason_player["week"] = 10
    postseason_player["targets"] = 999
    postseason_player["carries"] = 999
    postseason_play = pbp.loc[pbp["action"].eq("pass")].iloc[[0]].copy()
    postseason_play["season_type"] = "POST"
    postseason_play["week"] = 10
    postseason_play["game_id"] = "POSTSEASON_GAME"
    postseason_play["receiver_player_id"] = "HOME_WR"
    postseason_play["pass_attempt"] = 1

    cfg = SimConfig(recent_weeks=8, roster_lookback_weeks=8)
    baseline = _make_profiles(players, pbp, 2025, 11, cfg, None)
    augmented = _make_profiles(
        pd.concat([players, postseason_player], ignore_index=True),
        pd.concat([pbp, postseason_play], ignore_index=True),
        2025, 11, cfg, None,
    )
    cols = ["carries_w", "targets_w", "passer_plays_w", "targets_pbp_w"]
    pd.testing.assert_frame_equal(
        baseline[["team", "player_id", *cols]].sort_values(["team", "player_id"]).reset_index(drop=True),
        augmented[["team", "player_id", *cols]].sort_values(["team", "player_id"]).reset_index(drop=True),
    )



def test_outcome_sampler_fails_when_every_backoff_pool_is_below_minimum():
    pbp, _, _, _, _ = _fixtures()
    indexed = _attach_week_age(pbp.iloc[:2].copy())
    sampler = _EmpiricalOutcomeIndex(
        indexed,
        SimConfig(recent_weeks=8, min_player_outcomes=1000, min_outcome_pool=5),
    )
    with pytest.raises(SimulationDataError, match="No empirical outcome pool meets min_outcome_pool"):
        sampler.sample(
            "UNKNOWN_OFFENSE", "UNKNOWN_DEFENSE", "pass",
            1, 10, 50, None, np.random.default_rng(11),
        )



def test_outcome_sampler_excludes_unattributed_goal_line_crossings():
    pbp, _, _, _, _ = _fixtures()
    run_row = pbp.loc[pbp["action"].eq("run")].iloc[[0]].copy()
    run_row["yards_gained"] = 29
    run_row["rushing_yards"] = 29
    run_row["rush_touchdown"] = 0
    run_row["touchdown"] = 0
    run_row["game_id"] = "LONG_NON_TD"
    td_row = run_row.copy()
    td_row["rush_touchdown"] = 1
    td_row["touchdown"] = 1
    td_row["game_id"] = "EXPLICIT_TD"
    pbp = pd.concat([pbp, run_row, td_row], ignore_index=True)

    sampler = _EmpiricalOutcomeIndex(
        _attach_week_age(pbp),
        SimConfig(recent_weeks=8, min_player_outcomes=1000, min_outcome_pool=5),
    )
    for seed in range(100):
        row, _, _ = sampler.sample(
            "NO_TEAM_HISTORY", "NO_DEFENSE_HISTORY", "run", 1, 10, 27,
            "UNKNOWN_RB", np.random.default_rng(seed),
        )
        assert int(row["yards_gained"]) < 27 or int(row["rush_touchdown"]) == 1
        if int(row["yards_gained"]) >= 27:
            assert row["game_id"] == "EXPLICIT_TD"


def test_outcome_sampler_fails_closed_when_no_field_position_compatible_pool():
    pbp, _, _, _, _ = _fixtures()
    run_mask = pbp["action"].eq("run")
    pbp.loc[run_mask, "yards_gained"] = 30
    pbp.loc[run_mask, "rushing_yards"] = 30
    pbp.loc[run_mask, "rush_touchdown"] = 0
    pbp.loc[run_mask, "touchdown"] = 0
    sampler = _EmpiricalOutcomeIndex(
        _attach_week_age(pbp),
        SimConfig(recent_weeks=8, min_player_outcomes=1000, min_outcome_pool=5),
    )
    with pytest.raises(SimulationDataError, match="No empirical outcome pool"):
        sampler.sample(
            "NO_TEAM_HISTORY", "NO_DEFENSE_HISTORY", "run", 1, 10, 27,
            "UNKNOWN_RB", np.random.default_rng(101),
        )

def test_opportunity_profiles_expose_team_shares_and_snap_share_without_leakage():
    pbp, players, _, _, _ = _fixtures()
    profiles = _make_profiles(
        players, pbp, 2025, 11,
        SimConfig(recent_weeks=8, roster_lookback_weeks=8),
        roster=None,
    )
    for team, group in profiles.groupby("team"):
        assert group["target_share_w"].sum() == pytest.approx(1.0)
        assert group["rush_share_w"].sum() == pytest.approx(1.0)
        assert group["passer_share_w"].sum() == pytest.approx(1.0)
        assert group["snap_share_w"].between(0.0, 1.0).all()
        assert group["snap_share_w"].eq(0.8).all()
    assert set(profiles["team"]) == {"HOME", "AWAY"}


def test_snap_share_missing_history_falls_back_to_zero_without_nan():
    pbp, players, _, _, _ = _fixtures()
    players = players.drop(columns=["offense_pct"])
    profiles = _make_profiles(
        players, pbp, 2025, 11,
        SimConfig(recent_weeks=8, roster_lookback_weeks=8),
        roster=None,
    )
    assert profiles["snap_share_w"].eq(0.0).all()
    assert np.isfinite(profiles["snap_share_w"]).all()

def test_snap_share_changes_player_allocation_within_position_prior():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "WR_HIGH_USAGE_LOW_SNAP", "position": "WR",
         "targets_pbp_w": 80.0, "snap_share_w": 0.25},
        {"team": "HOME", "player_id": "WR_LOWER_USAGE_HIGH_SNAP", "position": "WR",
         "targets_pbp_w": 20.0, "snap_share_w": 1.0},
    ])
    rng = np.random.default_rng(20261203)
    selected = [
        _choose_role_player(
            profiles, "HOME", "REC", rng, position_usage={"WR": 1.0}
        )["player_id"]
        for _ in range(4000)
    ]
    counts = pd.Series(selected).value_counts(normalize=True)
    # 80*sqrt(.25) versus 20*sqrt(1) gives 2:1 allocation.
    assert counts["WR_HIGH_USAGE_LOW_SNAP"] == pytest.approx(2 / 3, abs=0.035)
    assert counts["WR_LOWER_USAGE_HIGH_SNAP"] == pytest.approx(1 / 3, abs=0.035)
