"""Unit tests for the isolated DriveSim2 research adapter."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

import drivesim2_engine as engine

from research_adapter import (
    AdapterGateError,
    EmpiricalPlaySampler,
    PregameCutoff,
    UnsupportedSpecialTeams,
    build_pregame_simulator,
    install_clock_and_empirical_play_adapter,
    prepare_pregame_frames,
    special_teams_column_audit,
)


def _engine_stub():
    return SimpleNamespace(
        RULES={"touchback_start_yardline": 25},
        bucket_down=lambda x: str(int(x)),
        bucket_distance=lambda x: "long",
        bucket_field=lambda x: "midfield",
        clock_hurry_factor=lambda s: 1.0,
        score_hurry_factor=lambda s: 1.0,
    )


class _FakeSim:
    def __init__(self, quarter=1, qclock=2, gameclock=2702, halfclock=902):
        self.state = SimpleNamespace(
            quarter=quarter, quarter_seconds_remaining=qclock,
            game_seconds_remaining=gameclock, half_seconds_remaining=halfclock,
            half=1, two_minute_warning_used=False, possession="AWAY",
            home_team="HOME", away_team="AWAY", game_over=False, overtime=False,
        )
        self.play_completed = False
        self.period_transition_saw_completed_play = False

    def advance_clock(self, seconds, stoppage=False):
        self.state.quarter_seconds_remaining -= int(seconds)

    def execute_play(self):
        self.play_completed = True
        self.advance_clock(5)
        return "resolved"

    def kickoff(self, receiving_team):
        return None

    def end_drive(self, reason, turnover=False, kickoff=False):
        return None

    def end_quarter(self):
        assert self.play_completed
        self.period_transition_saw_completed_play = True
        self.state.quarter += 1
        self.state.quarter_seconds_remaining = 900
        if self.state.quarter == 3:
            self.state.half = 2
            self.state.half_seconds_remaining = 1800
            self.state.possession = self.state.home_team


class _ScoreSim(_FakeSim):
    def __init__(self):
        super().__init__()
        self.player_box = {}
        self.scored = 0

    def score(self, team, points):
        self.scored += points

    def record_player(self, player, field_name, value=1):
        if player is not None:
            self.player_box[(player["player_id"], field_name)] = (
                self.player_box.get((player["player_id"], field_name), 0) + value
            )

    def choose_qb(self, team):
        return {"player_id": "QB1"}

    def choose_receiver(self, team):
        return {"player_id": "WR1"}

    def choose_rusher(self, team):
        return {"player_id": "RB1"}


def _sampler_frame(n=80):
    rows = []
    for i in range(n):
        rows.append({
            "season": 2025, "week": 10 if i % 2 else 9,
            "posteam": "AWAY", "action": "run" if i % 2 else "pass",
            "down": 1, "ydstogo": 10, "down_bucket": "1",
            "distance_bucket": "long", "field_bucket": "midfield",
            "yards_gained": 4 if i % 2 else 8, "elapsed_seconds": 27,
            "complete_pass": int(i % 2 == 0), "incomplete_pass": 0,
            "sack": 0, "interception": 0, "fumble_lost": 0,
            "first_down": 0, "touchdown": 0,
        })
    # Conversion attempt: must never enter ordinary run/pass pools.
    rows.append({
        "season": 2025, "week": 10, "posteam": "AWAY", "action": "pass",
        "down": np.nan, "ydstogo": 0, "down_bucket": "none",
        "distance_bucket": "short", "field_bucket": "goal",
        "yards_gained": 2, "elapsed_seconds": 5,
    })
    return pd.DataFrame(rows)


def test_pregame_cutoff_excludes_target_week_and_same_date():
    pbp = pd.DataFrame([
        {"season": 2025, "week": 10, "game_id": "prior", "game_date": "2025-11-08",
         "posteam": "AWAY", "action": "run", "down_bucket": "1",
         "distance_bucket": "long", "field_bucket": "midfield", "yards_gained": 4,
         "qtr": 1, "game_seconds_remaining": 3500, "quarter_seconds_remaining": 800},
        {"season": 2025, "week": 10, "game_id": "same_day", "game_date": "2025-11-15",
         "posteam": "AWAY", "action": "run", "down_bucket": "1",
         "distance_bucket": "long", "field_bucket": "midfield", "yards_gained": 4,
         "qtr": 1, "game_seconds_remaining": 3500, "quarter_seconds_remaining": 800},
        {"season": 2025, "week": 11, "game_id": "target", "game_date": "2025-11-15",
         "posteam": "AWAY", "action": "run", "down_bucket": "1",
         "distance_bucket": "long", "field_bucket": "midfield", "yards_gained": 4,
         "qtr": 1, "game_seconds_remaining": 3500, "quarter_seconds_remaining": 800},
    ])
    players = pd.DataFrame([
        {"season": 2025, "week": 10, "team": "AWAY", "player_id": "1",
         "player_name": "QB", "position_clean": "QB", "carries": 0,
         "targets": 0, "receptions": 0, "rushing_yards": 0, "receiving_yards": 0,
         "passing_yards": 100, "passing_tds": 1, "rushing_tds": 0,
         "receiving_tds": 0, "target_share": 0.0, "offense_snaps": 50,
         "offense_pct": 1.0},
        {"season": 2025, "week": 11, "team": "AWAY", "player_id": "1",
         "player_name": "QB", "position_clean": "QB", "carries": 0,
         "targets": 0, "receptions": 0, "rushing_yards": 0, "receiving_yards": 0,
         "passing_yards": 120, "passing_tds": 1, "rushing_tds": 0,
         "receiving_tds": 0, "target_share": 0.0, "offense_snaps": 55,
         "offense_pct": 1.0},
    ])
    p, pg = prepare_pregame_frames(
        pbp, players, PregameCutoff(2025, 11, "2025-11-15")
    )
    assert p["game_id"].tolist() == ["prior"]
    assert pg["week"].tolist() == [10]
    assert p["elapsed_seconds"].between(5, 45).all()


def test_empirical_sampler_uses_play_rows_and_excludes_conversion_attempts():
    frame = _sampler_frame()
    sampler = EmpiricalPlaySampler(frame, 2025, 11, recent_weeks=2, min_sample=30)
    probs, source, n = sampler.action_probabilities("AWAY", "1", "long", "midfield")
    assert source == "team_recent"
    assert n == 80
    assert probs["run"] == pytest.approx(0.5)
    assert probs["pass"] == pytest.approx(0.5)
    sampled = sampler.sample(
        "AWAY", "pass", "1", "long", "midfield",
        np.random.default_rng(7), distance_yards=10, yardline_100=50,
    )
    assert sampled["_adapter_n"] >= 30
    assert sampled["down"] == 1
    assert sampled["ydstogo"] == 10
    assert sampled["first_down"] == 0
    assert sampled["touchdown"] == 0


def test_sampler_fails_closed_when_empirical_support_is_too_small():
    sampler = EmpiricalPlaySampler(_sampler_frame(10), 2025, 11, 2, min_sample=30)
    with pytest.raises(AdapterGateError):
        sampler.sample(
            "AWAY", "run", "1", "long", "midfield",
            np.random.default_rng(1), distance_yards=10, yardline_100=50,
        )


def test_period_transition_occurs_after_play_and_discards_excess_time():
    sim = _FakeSim(quarter=1, qclock=2, gameclock=2702, halfclock=902)
    sampler = EmpiricalPlaySampler(_sampler_frame(), 2025, 11, 2, min_sample=30)
    install_clock_and_empirical_play_adapter(sim, _engine_stub(), sampler)
    assert sim.execute_play() == "resolved"
    assert sim.period_transition_saw_completed_play
    assert sim.state.quarter == 2
    assert sim.state.quarter_seconds_remaining == 900
    assert sim.state.game_seconds_remaining == 2700
    assert sim._adapter_clock_audit == [{
        "quarter": 1, "requested_seconds": 5, "consumed_seconds": 2,
        "discarded_after_period_zero": 3,
    }]


def test_halftime_possession_changes_only_after_completed_play():
    sim = _FakeSim(quarter=2, qclock=1, gameclock=1801, halfclock=1)
    sampler = EmpiricalPlaySampler(_sampler_frame(), 2025, 11, 2, min_sample=30)
    install_clock_and_empirical_play_adapter(sim, _engine_stub(), sampler)
    sim.execute_play()
    assert sim.period_transition_saw_completed_play
    assert sim.state.quarter == 3
    assert sim.state.half == 2
    assert sim.state.possession == "HOME"


def test_kickoff_is_blocked_until_empirical_special_teams_exist():
    sim = _FakeSim()
    sampler = EmpiricalPlaySampler(_sampler_frame(), 2025, 11, 2, min_sample=30)
    install_clock_and_empirical_play_adapter(sim, _engine_stub(), sampler)
    with pytest.raises(UnsupportedSpecialTeams):
        sim.kickoff("HOME")



def test_touchdown_player_stats_follow_simulated_score_not_historical_flag():
    sim = _ScoreSim()
    sampler = EmpiricalPlaySampler(_sampler_frame(), 2025, 11, 2, min_sample=30)
    install_clock_and_empirical_play_adapter(sim, _engine_stub(), sampler)
    sim.choose_qb("AWAY")
    sim.choose_receiver("AWAY")
    sim._adapter_current_action = "pass"
    sim.score("AWAY", 6)
    assert sim.scored == 6
    assert sim.player_box[("QB1", "passing_tds")] == 1
    assert sim.player_box[("WR1", "receiving_tds")] == 1



@pytest.mark.parametrize(
    "quarter,qclock,gameclock,halfclock,expected_quarter,expected_possession",
    [
        (1, 1, 2701, 901, 2, "AWAY"),
        (2, 1, 1801, 1, 3, "HOME"),
        (3, 1, 901, 901, 4, "AWAY"),
    ],
)
def test_real_engine_period_boundary_resolves_play_before_transition(
    quarter, qclock, gameclock, halfclock, expected_quarter, expected_possession
):
    sim = engine.DriveSim2("HOME", "AWAY", seed=11)
    sim.state.quarter = quarter
    sim.state.half = 1 if quarter <= 2 else 2
    sim.state.quarter_seconds_remaining = qclock
    sim.state.game_seconds_remaining = gameclock
    sim.state.half_seconds_remaining = halfclock
    sim.state.possession = "AWAY"
    sim.state.defense = "HOME"
    sim.state.second_half_kickoff_team = "HOME"

    sampler = EmpiricalPlaySampler(_sampler_frame(), 2025, 11, 2, min_sample=30)
    install_clock_and_empirical_play_adapter(sim, engine, sampler)

    # Keep this integration test focused on play/clock ordering. Full-game event
    # models remain fail-closed in the adapter.
    sim.maybe_penalty = lambda: None
    sim.model_action = lambda: "run"
    sim.sample_outcome = lambda action: {
        "action": "run", "yards_gained": 1, "elapsed_seconds": 5,
        "first_down": 0, "touchdown": 0, "interception": 0, "fumble_lost": 0,
    }
    sim.execute_play()

    assert sim.state.quarter == expected_quarter
    assert sim.state.possession == expected_possession
    assert sim.state.quarter_seconds_remaining == 900
    assert sim.state.game_seconds_remaining == gameclock - 1
    assert sim.state.play_log[-1]["quarter"] == quarter
    assert sim.state.play_log[-1]["clock"] == 0
    assert sim._adapter_clock_audit[-1]["discarded_after_period_zero"] == 4



def test_roster_builder_uses_target_season_instead_of_engine_default_2025():
    rows = []
    for team in ("HOME", "AWAY"):
        for player_id, position, offense_pct in (
            (f"{team}_QB", "QB", 0.95),
            (f"{team}_RB", "RB", 0.35),
        ):
            rows.append({
                "season": 2026, "week": 1, "team": team,
                "player_id": player_id, "player_name": player_id,
                "position_clean": position, "carries": 8, "targets": 3,
                "receptions": 2, "rushing_yards": 35, "receiving_yards": 15,
                "passing_yards": 180 if position == "QB" else 0,
                "passing_tds": 1 if position == "QB" else 0,
                "rushing_tds": 0, "receiving_tds": 0, "target_share": 0.2,
                "offense_snaps": 50, "offense_pct": offense_pct,
            })
    frame = pd.DataFrame(rows)
    sim = build_pregame_simulator(engine, "HOME", "AWAY", frame, season=2026, seed=19)
    assert sim.rosters["HOME"]["qb_id"] == "HOME_QB"
    assert sim.rosters["AWAY"]["qb_id"] == "AWAY_QB"



def test_raw_event_schema_audit_reports_available_special_team_and_penalty_fields():
    raw = pd.DataFrame({
        "play_type": ["field_goal", "punt", "kickoff"],
        "field_goal_attempt": [1, 0, 0],
        "field_goal_result": ["made", None, None],
        "punt_blocked": [0, 1, 0],
        "kickoff_touchback": [0, 0, 1],
        "penalty_yards": [0, 10, 0],
        "two_point_conv_result": [None, None, "success"],
    })
    report = special_teams_column_audit(raw)
    assert report["rows"] == 3
    assert "field_goal_result" in report["found_semantics"]["field_goal"]
    assert "punt_blocked" in report["found_semantics"]["punt"]
    assert "kickoff_touchback" in report["found_semantics"]["kickoff"]
    assert "penalty_yards" in report["found_semantics"]["penalty"]
    assert report["play_type_counts"]["punt"] == 1



def test_overtime_clock_expiry_ends_single_regular_season_overtime_period():
    sim = engine.DriveSim2("HOME", "AWAY", seed=23)
    sim.state.quarter = 5
    sim.state.half = 3
    sim.state.overtime = True
    sim.state.quarter_seconds_remaining = 1
    sim.state.half_seconds_remaining = 1
    sim.state.game_seconds_remaining = 1
    sim.state.possession = "AWAY"
    sim.state.defense = "HOME"

    sampler = EmpiricalPlaySampler(_sampler_frame(), 2025, 11, 2, min_sample=30)
    install_clock_and_empirical_play_adapter(sim, engine, sampler)
    sim.maybe_penalty = lambda: None
    sim.model_action = lambda: "run"
    sim.sample_outcome = lambda action: {
        "action": "run", "yards_gained": 1, "elapsed_seconds": 5,
        "first_down": 0, "touchdown": 0, "interception": 0, "fumble_lost": 0,
    }
    sim.execute_play()

    assert sim.state.game_over is True
    assert sim.state.overtime is True
    assert sim.state.quarter == 5
    assert sim.state.game_seconds_remaining == 0
    assert sim.state.quarter_seconds_remaining == 0
