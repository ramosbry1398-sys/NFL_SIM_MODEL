"""DriveSim 2 MVP event bridge.

Connects the existing game engine to pregame empirical scrimmage and event
samplers. This is an explicitly simplified research mode: penalties are
excluded, two-point decisions retain the engine's small situational attempt
rate, and rare edge-case enforcement remains approximate. No synthetic
scrimmage or special-teams outcome fallback is used.
"""
from __future__ import annotations

from types import MethodType
from typing import Any

import numpy as np
import pandas as pd

from research_adapter import (
    EmpiricalPlaySampler,
    build_pregame_simulator,
    install_clock_and_empirical_play_adapter,
)
from special_event_sampler import EmpiricalEventSampler


class MVPGateError(RuntimeError):
    """Raised when empirical support or required event semantics are absent."""


def _num(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _flag(row: dict[str, Any], *names: str) -> bool:
    for name in names:
        value = _num(row.get(name), 0)
        if value == 1:
            return True
    return False


def _good_result(value: Any) -> bool:
    return str(value).strip().lower() in {"good", "made", "success", "successful", "made_fg"}


def _failed_result(value: Any) -> bool:
    return str(value).strip().lower() in {"failed", "missed", "blocked", "failure", "no_good"}


def _clamp_yardline(value: float) -> int:
    return int(max(1, min(99, round(value))))


def install_mvp_event_bridge(
    sim,
    engine_module,
    play_sampler: EmpiricalPlaySampler,
    event_sampler: EmpiricalEventSampler,
) -> dict[str, Any]:
    """Install empirical special-event paths on one simulator instance.

    All event draws are sampled from data strictly before the target game's
    week/date. The canonical engine module is not edited.
    """
    base = install_clock_and_empirical_play_adapter(sim, engine_module, play_sampler)
    original_execute = sim.execute_play
    original_end_drive = base["original_end_drive"]
    original_score = sim.score
    sim._mvp_event_audit = []
    sim._mvp_last_play_outcome = None

    def draw(self, event: str, team: str) -> dict[str, Any]:
        sampled = event_sampler.sample(event, str(team), self.rng)
        self._mvp_event_audit.append({
            "event": event, "team": str(team),
            "source": sampled["source"], "n": sampled["n"],
        })
        return sampled["row"]

    def score(self, team, points):
        # The legacy engine awards 2 points before asking record_two_point().
        # Suppress that award so the empirical conversion result controls it.
        if int(points) == 2:
            return None
        return original_score(team, points)

    def record_pat(self, team):
        row = draw(self, "extra_point", team)
        result = row.get("extra_point_result")
        if _good_result(result):
            original_score(team, 1)
            self.record_kicking(made=True, attempt=True)
            return "good"
        self.record_kicking(made=False, attempt=True)
        return "failed"

    def record_two_point(self, team):
        row = draw(self, "two_point", team)
        result = row.get("two_point_conv_result")
        if _good_result(result):
            original_score(team, 2)
            if self.rng.random() < 0.55:
                player = self.choose_receiver(team)
            else:
                player = self.choose_rusher(team)
            self.record_player(player, "two_point_conversions", 1)
            return "success"
        return "failure"

    def record_kicking(self, made, attempt=True):
        roster = self.roster(self.state.possession)
        if roster.empty:
            return
        kickers = roster[roster["position_clean"].astype(str).str.upper().isin(["K", "PK"])]
        if kickers.empty:
            return
        kicker = kickers.sort_values(
            [c for c in ("offense_pct", "offense_snaps") if c in kickers.columns],
            ascending=False,
        ).iloc[0]
        self.record_player(kicker, "fg_attempts", 1 if attempt else 0)
        self.record_player(kicker, "fg_made", 1 if made else 0)

    def kickoff(self, receiving_team):
        kicking_team = self.state.home_team if receiving_team == self.state.away_team else self.state.away_team
        row = draw(self, "kickoff", kicking_team)
        if "kick_distance" not in row or _num(row.get("kick_distance")) is None:
            raise MVPGateError("kickoff sample missing kick_distance")
        if _flag(row, "touchback", "kickoff_touchback"):
            start = 75
        elif _flag(row, "kickoff_out_of_bounds"):
            start = 60  # simplified enforcement spot; explicitly audited as an approximation
        else:
            distance = _num(row.get("kick_distance"), 65)
            return_yards = _num(row.get("kickoff_return_yards", row.get("return_yards")), 0)
            start = _clamp_yardline(35 + distance - max(0, return_yards or 0))
        self.state.possession = receiving_team
        self.state.defense = kicking_team
        self.advance_clock(5, stoppage=True)
        self.start_drive(start_yardline=start)
        if _flag(row, "return_touchdown"):
            self.state.set_score(receiving_team, 6)
            self.record_pat(receiving_team)
            self.end_drive(reason="kickoff_return_touchdown", turnover=False, kickoff=True)
        return row

    def end_drive(self, reason, turnover=False, kickoff=False):
        receiving_team = self.state.defense
        result = original_end_drive(reason=reason, turnover=turnover, kickoff=False)
        if kickoff:
            self.kickoff(receiving_team)
        return result

    def attempt_fg(self):
        team = self.state.possession
        row = draw(self, "field_goal", team)
        result = str(row.get("field_goal_result", "")).strip().lower()
        self.advance_clock(6, stoppage=True)
        made = result in {"made", "good"}
        blocked = result == "blocked"
        self.record_kicking(made=made, attempt=True)
        if made:
            self.score(team, 3)
            self.end_drive(reason="field_goal", turnover=False, kickoff=True)
            return "fg_made"
        original_end_drive(reason="field_goal_blocked" if blocked else "field_goal_missed",
                           turnover=True, kickoff=False)
        self.swap_possession()
        self.start_drive(start_yardline=_clamp_yardline(100 - self.state.yardline_100))
        return "fg_blocked" if blocked else "fg_missed"

    def execute_punt(self):
        kicking_team = self.state.possession
        row = draw(self, "punt", kicking_team)
        distance = _num(row.get("kick_distance"))
        if distance is None:
            raise MVPGateError("punt sample missing kick_distance")
        elapsed = int(max(5, min(45, _num(row.get("elapsed_seconds"), 40) or 40)))
        self.advance_clock(elapsed, stoppage=True)
        blocked = _flag(row, "punt_blocked")
        if blocked:
            new_start = _clamp_yardline(100 - self.state.yardline_100 + max(0, _num(row.get("return_yards"), 0) or 0))
        else:
            landing = self.state.yardline_100 - distance
            if _flag(row, "punt_in_endzone") or landing <= 0:
                new_start = 80
            else:
                return_yards = 0 if _flag(row, "punt_fair_catch", "punt_downed", "punt_out_of_bounds") else max(0, _num(row.get("return_yards"), 0) or 0)
                new_start = _clamp_yardline(100 - landing - return_yards)
        original_end_drive(reason="blocked_punt" if blocked else "punt",
                           turnover=True, kickoff=False)
        self.swap_possession()
        self.start_drive(start_yardline=new_start)
        if _flag(row, "return_touchdown"):
            scoring_team = self.state.possession
            self.state.set_score(scoring_team, 6)
            self.record_pat(scoring_team)
            self.end_drive(reason="punt_return_touchdown", turnover=False, kickoff=True)
            return "punt_return_touchdown"
        return "blocked_punt" if blocked else "punt"

    def execute_play(self):
        before_yardline = int(self.state.yardline_100)
        old_offense = self.state.possession
        result = original_execute()
        row = getattr(self, "_adapter_last_outcome", None)
        if result == "turnover" and isinstance(row, dict):
            return_yards = _num(row.get("return_yards"))
            if return_yards is None:
                raise MVPGateError("turnover play sample missing return_yards")
            new_start = _clamp_yardline(100 - before_yardline + max(0, return_yards))
            self.state.yardline_100 = new_start
            self.state.drive_start_yardline = new_start
            if _flag(row, "return_touchdown"):
                scoring_team = self.state.possession
                self.state.set_score(scoring_team, 6)
                self.record_pat(scoring_team)
                self.kickoff(old_offense)
                return "turnover_return_touchdown"
        return result

    # Penalties are intentionally excluded from the first working skeleton.
    # Their historical plays were removed from EmpiricalPlaySampler pools.
    def no_penalty(self):
        return None

    sim.score = MethodType(score, sim)
    sim.record_pat = MethodType(record_pat, sim)
    sim.record_two_point = MethodType(record_two_point, sim)
    sim.record_kicking = MethodType(record_kicking, sim)
    sim.kickoff = MethodType(kickoff, sim)
    sim.end_drive = MethodType(end_drive, sim)
    sim.attempt_fg = MethodType(attempt_fg, sim)
    sim.execute_punt = MethodType(execute_punt, sim)
    sim.execute_play = MethodType(execute_play, sim)
    sim.maybe_penalty = MethodType(no_penalty, sim)
    # The current engine's two-point attempt propensity remains a provisional
    # policy; conversion success/failure itself is sampled empirically.
    return {"simulator": sim, "play_sampler": play_sampler,
            "event_sampler": event_sampler, "base_adapter": base}


def run_mvp_game(
    engine_module,
    home_team: str,
    away_team: str,
    pbp_pregame: pd.DataFrame,
    raw_pbp: pd.DataFrame,
    player_games_pregame: pd.DataFrame,
    season: int,
    week: int,
    game_date: str,
    recent_weeks: int = 8,
    min_sample: int = 30,
    seed: int = 1,
    **sim_kwargs,
) -> dict[str, Any]:
    """Run one seeded MVP game and return player box score plus source audit."""
    play_sampler = EmpiricalPlaySampler(
        pbp_pregame, season=season, week=week,
        recent_weeks=recent_weeks, min_sample=min_sample,
        allow_turnovers=True, exclude_penalties=True,
    )
    event_sampler = EmpiricalEventSampler(
        raw_pbp, season=season, week=week, recent_weeks=recent_weeks,
        min_sample=min_sample, game_date=game_date,
    )
    sim = build_pregame_simulator(
        engine_module, home_team, away_team, player_games_pregame,
        season=season, seed=seed, **sim_kwargs,
    )
    install_mvp_event_bridge(sim, engine_module, play_sampler, event_sampler)

    # Opening receiver is a pregame coin-toss draw, not copied from target-game PBP.
    receiver = home_team if sim.rng.random() < 0.5 else away_team
    kicking = away_team if receiver == home_team else home_team
    sim.state.possession = receiver
    sim.state.defense = kicking
    sim.state.first_half_kickoff_team = kicking
    sim.state.second_half_kickoff_team = receiver

    result = sim.run()
    result["adapter_audit"] = {
        "play_draws": int(len(play_sampler.audit)),
        "event_draws": int(len(event_sampler.audit)),
        "play_sources": pd.Series([x["source"] for x in play_sampler.audit]).value_counts().to_dict(),
        "event_sources": pd.Series([x["source"] for x in event_sampler.audit]).value_counts().to_dict(),
        "events": list(event_sampler.audit),
        "penalty_policy": "excluded_from_empirical_play_pool_and_disabled_in_simulation",
        "two_point_policy": "legacy situational attempt propensity; empirical conversion result",
        "mode": "research_mvp_simplified_empirical",
    }
    return result
