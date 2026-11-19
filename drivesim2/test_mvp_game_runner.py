import numpy as np
import pandas as pd

import drivesim2_engine as engine
from research_adapter import EmpiricalPlaySampler
from mvp_game_runner import install_mvp_event_bridge


class FakeEventSampler:
    def __init__(self):
        self.audit = []
        self.rows = {
            "kickoff": {"kick_distance": 65, "touchback": 1, "return_yards": 0},
            "field_goal": {"field_goal_result": "made", "kick_distance": 35},
            "punt": {
                "punt_blocked": 0, "kick_distance": 45, "punt_in_endzone": 0,
                "punt_fair_catch": 1, "punt_downed": 0,
                "punt_out_of_bounds": 0, "return_yards": 0,
            },
            "extra_point": {"extra_point_result": "good"},
            "two_point": {"two_point_conv_result": "success"},
        }

    def sample(self, event, team, rng):
        self.audit.append({"event": event, "team": team, "source": "team_full", "n": 40})
        return {"event": event, "team": team, "source": "team_full",
                "n": 40, "row": dict(self.rows[event])}


def _play_frame():
    rows = []
    for i in range(80):
        action = "run" if i % 2 else "pass"
        rows.append({
            "season": 2025, "week": 10 if i % 2 else 9,
            "posteam": "AWAY", "action": action, "down": 1, "ydstogo": 10,
            "down_bucket": "1", "distance_bucket": "long",
            "field_bucket": "midfield", "yards_gained": 4 if action == "run" else 8,
            "elapsed_seconds": 27, "complete_pass": int(action == "pass"),
            "incomplete_pass": 0, "sack": 0, "interception": 0,
            "fumble_lost": 0, "first_down": 0, "touchdown": 0,
        })
    return pd.DataFrame(rows)


def _players():
    rows = []
    for team in ("HOME", "AWAY"):
        for pid, pos, carries, targets, pct in (
            (f"{team}_QB", "QB", 0, 0, 1.0),
            (f"{team}_RB", "RB", 8, 2, 0.5),
            (f"{team}_WR", "WR", 0, 8, 0.9),
            (f"{team}_K", "K", 0, 0, 0.1),
        ):
            rows.append({
                "season": 2025, "week": 10, "team": team,
                "player_id": pid, "player_name": pid, "position_clean": pos,
                "carries": carries, "targets": targets, "receptions": 5,
                "rushing_yards": 30, "receiving_yards": 50,
                "passing_yards": 200 if pos == "QB" else 0,
                "passing_tds": 1 if pos == "QB" else 0,
                "rushing_tds": 0, "receiving_tds": 0,
                "target_share": 0.3 if pos in ("WR", "RB") else 0,
                "offense_snaps": 50, "offense_pct": pct,
            })
    return pd.DataFrame(rows)


def _sim():
    sim = engine.DriveSim2("HOME", "AWAY", seed=17)
    sampler = EmpiricalPlaySampler(
        _play_frame(), 2025, 11, recent_weeks=2, min_sample=30,
        allow_turnovers=True, exclude_penalties=True,
    )
    events = FakeEventSampler()
    install_mvp_event_bridge(sim, engine, sampler, events)
    return sim, events


def test_mvp_kickoff_uses_empirical_touchback_and_changes_possession():
    sim, events = _sim()
    sim.kickoff("HOME")
    assert sim.state.possession == "HOME"
    assert sim.state.yardline_100 == 75
    assert events.audit[-1]["event"] == "kickoff"


def test_mvp_pat_and_two_point_scores_follow_empirical_result():
    sim, events = _sim()
    sim.record_pat("HOME")
    assert sim.state.home_score == 1
    sim.record_two_point("HOME")
    assert sim.state.home_score == 3
    assert [x["event"] for x in events.audit] == ["extra_point", "two_point"]


def test_mvp_field_goal_and_punt_paths_use_empirical_rows():
    sim, events = _sim()
    sim.state.possession, sim.state.defense = "HOME", "AWAY"
    sim.state.yardline_100 = 40
    assert sim.attempt_fg() == "fg_made"
    assert sim.state.home_score == 3
    assert sim.state.possession == "AWAY"  # empirical kickoff after made FG

    sim.state.possession, sim.state.defense = "HOME", "AWAY"
    sim.state.yardline_100 = 60
    assert sim.execute_punt() == "punt"
    assert sim.state.possession == "AWAY"
    assert sim.state.yardline_100 == 85


def test_mvp_penalties_are_explicitly_disabled_not_synthetically_drawn():
    sim, _ = _sim()
    assert sim.maybe_penalty() is None


def test_empirical_turnover_rows_can_be_sampled_for_mvp_return_handling():
    frame = _play_frame()
    frame.loc[frame["action"].eq("pass"), "interception"] = 1
    sampler = EmpiricalPlaySampler(
        frame, 2025, 11, recent_weeks=2, min_sample=30,
        allow_turnovers=True, exclude_penalties=True,
    )
    row = sampler.sample(
        "AWAY", "pass", "1", "long", "midfield",
        np.random.default_rng(5), distance_yards=10, yardline_100=50,
    )
    assert row["interception"] == 1
    assert "return_yards" not in row or pd.isna(row["return_yards"])
