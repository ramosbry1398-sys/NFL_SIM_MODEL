"""Research-only DriveSim2 adapter utilities. Canonical engine is never modified."""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType
from typing import Any

import numpy as np
import pandas as pd


class AdapterGateError(RuntimeError):
    pass


class UnsupportedSpecialTeams(AdapterGateError):
    pass


@dataclass(frozen=True)
class PregameCutoff:
    season: int
    week: int
    game_date: str | None = None


def _week_key(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["season"], errors="coerce") * 100 + pd.to_numeric(
        df["week"], errors="coerce"
    )


def prepare_pregame_frames(
    pbp: pd.DataFrame,
    player_games: pd.DataFrame,
    cutoff: PregameCutoff,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conservative strict cutoff: exclude the entire target week and all later data."""
    required_pbp = {
        "season", "week", "game_id", "game_date", "posteam", "action",
        "down_bucket", "distance_bucket", "field_bucket", "yards_gained",
        "qtr", "game_seconds_remaining", "quarter_seconds_remaining",
    }
    required_players = {
        "season", "week", "team", "player_id", "player_name", "position_clean",
    }
    missing_pbp = required_pbp - set(pbp.columns)
    missing_players = required_players - set(player_games.columns)
    if missing_pbp or missing_players:
        raise AdapterGateError(
            f"missing columns: pbp={sorted(missing_pbp)} players={sorted(missing_players)}"
        )

    p = pbp.copy()
    pg = player_games.copy()
    p["season"] = pd.to_numeric(p["season"], errors="coerce")
    p["week"] = pd.to_numeric(p["week"], errors="coerce")
    pg["season"] = pd.to_numeric(pg["season"], errors="coerce")
    pg["week"] = pd.to_numeric(pg["week"], errors="coerce")

    p = p[(p["season"] < cutoff.season) |
          ((p["season"] == cutoff.season) & (p["week"] < cutoff.week))].copy()
    pg = pg[(pg["season"] < cutoff.season) |
            ((pg["season"] == cutoff.season) & (pg["week"] < cutoff.week))].copy()

    # Additional same-date exclusion is deliberate: archive dates do not contain kickoff times.
    if cutoff.game_date is not None:
        target_date = pd.Timestamp(cutoff.game_date).date()
        p_dates = pd.to_datetime(p["game_date"], errors="coerce").dt.date
        p = p[p_dates < target_date].copy()

    # Derive empirical elapsed time between successive snaps. At a period boundary,
    # the remaining clock in the current period is the maximum observed duration.
    p["_adapter_order"] = np.arange(len(p))
    p = p.sort_values(["game_id", "qtr", "quarter_seconds_remaining", "_adapter_order"],
                      ascending=[True, True, False, True])
    next_qtr = p.groupby("game_id")["qtr"].shift(-1)
    next_clock = p.groupby("game_id")["game_seconds_remaining"].shift(-1)
    same_period = pd.to_numeric(next_qtr, errors="coerce").eq(pd.to_numeric(p["qtr"], errors="coerce"))
    delta = pd.to_numeric(p["game_seconds_remaining"], errors="coerce") - pd.to_numeric(next_clock, errors="coerce")
    period_left = pd.to_numeric(p["quarter_seconds_remaining"], errors="coerce")
    elapsed = np.where(same_period & delta.gt(0), delta, period_left)
    p["elapsed_seconds"] = np.clip(pd.Series(elapsed, index=p.index).fillna(25), 5, 45).astype(int)
    p = p.drop(columns=["_adapter_order"]).sort_index()

    if not p.empty and ((p["season"] > cutoff.season) |
                        ((p["season"] == cutoff.season) & (p["week"] >= cutoff.week))).any():
        raise AdapterGateError("PBP cutoff leakage")
    if not pg.empty and ((pg["season"] > cutoff.season) |
                         ((pg["season"] == cutoff.season) & (pg["week"] >= cutoff.week))).any():
        raise AdapterGateError("player-games cutoff leakage")
    return p.reset_index(drop=True), pg.reset_index(drop=True)


def _recent_mask(df: pd.DataFrame, season: int, week: int, recent_weeks: int) -> pd.Series:
    if recent_weeks < 1:
        raise ValueError("recent_weeks must be a positive integer from the validated audit config")
    keys = _week_key(df)
    target = season * 100 + week
    prior = np.sort(keys.loc[keys.lt(target)].dropna().unique())
    selected = prior[-recent_weeks:]
    return keys.isin(selected)


def _valid_action_rows(df: pd.DataFrame, action: str) -> pd.DataFrame:
    x = df[df["action"].astype(str).str.lower().eq(action)].copy()
    # Missing-down conversion plays are not ordinary scrimmage plays.
    if "down" in x.columns:
        x = x[pd.to_numeric(x["down"], errors="coerce").between(1, 4)]
    if "ydstogo" in x.columns:
        x = x[pd.to_numeric(x["ydstogo"], errors="coerce").gt(0)]
    return x


def distance_to_yards(bucket: str) -> float:
    return {"short": 2.0, "medium": 5.0, "long": 8.0, "very_long": 15.0}.get(str(bucket), 10.0)


def field_to_yardline(bucket: str) -> float:
    return {"goal": 5.0, "red_zone": 15.0, "plus": 30.0,
            "midfield": 50.0, "backed_up": 75.0}.get(str(bucket), 50.0)


def special_teams_column_audit(pbp: pd.DataFrame) -> dict[str, list[str]]:
    """Return candidate raw-PBP columns without assuming archive-specific names."""
    terms = {
        "field_goal": ("field_goal", "kick_distance", "fg_"),
        "punt": ("punt", "return_yards", "kick_distance"),
        "kickoff": ("kickoff", "kickoff_return", "return_yards"),
        "conversion": ("extra_point", "two_point", "conversion"),
        "penalty": ("penalty", "penalty_yards", "penalty_team"),
    }
    columns = [str(c) for c in pbp.columns]
    return {
        group: sorted({c for c in columns if any(token in c.lower() for token in tokens)})
        for group, tokens in terms.items()
    }


class EmpiricalPlaySampler:
    """Play-level sampler with audited team/league recent/full backoff."""

    def __init__(self, pbp: pd.DataFrame, season: int, week: int,
                 recent_weeks: int, min_sample: int = 30):
        self.pbp = pbp.copy()
        self.season = int(season)
        self.week = int(week)
        self.recent_weeks = int(recent_weeks)
        self.min_sample = int(min_sample)
        if self.min_sample < 1:
            raise ValueError("min_sample must be >= 1")
        required = {"posteam", "action", "down_bucket", "distance_bucket",
                    "field_bucket", "yards_gained", "season", "week", "down", "ydstogo", "elapsed_seconds"}
        missing = required - set(self.pbp.columns)
        if missing:
            raise AdapterGateError(f"sampler missing columns: {sorted(missing)}")
        self.recent = _recent_mask(self.pbp, self.season, self.week, self.recent_weeks)
        self.audit = []

    def _candidates(self, team: str, action: str, down: str,
                    distance: str, field: str):
        base = self.pbp["action"].astype(str).str.lower().eq(action)
        base &= self.pbp["down_bucket"].astype(str).eq(str(down))
        base &= self.pbp["distance_bucket"].astype(str).eq(str(distance))
        base &= pd.to_numeric(self.pbp.get("down", pd.Series(index=self.pbp.index, dtype=float)),
                              errors="coerce").between(1, 4)
        base &= pd.to_numeric(self.pbp.get("ydstogo", pd.Series(index=self.pbp.index, dtype=float)),
                              errors="coerce").gt(0)
        team_mask = self.pbp["posteam"].astype(str).eq(str(team))
        recent = self.recent
        return [
            ("team_recent", team_mask & recent & base & self.pbp["field_bucket"].astype(str).eq(str(field))),
            ("team_recent_drop_field", team_mask & recent & base),
            ("team_full", team_mask & base & self.pbp["field_bucket"].astype(str).eq(str(field))),
            ("team_full_drop_field", team_mask & base),
            ("league_recent", recent & base & self.pbp["field_bucket"].astype(str).eq(str(field))),
            ("league_recent_drop_field", recent & base),
            ("league_full", base & self.pbp["field_bucket"].astype(str).eq(str(field))),
            ("league_full_drop_field", base),
        ]

    def sample(self, team: str, action: str, down: str, distance: str,
               field: str, rng: np.random.Generator,
               distance_yards: float, yardline_100: float) -> dict[str, Any]:
        if action not in {"run", "pass"}:
            raise UnsupportedSpecialTeams(f"no empirical {action!r} sampler is installed")
        self._sample_distance = float(distance_yards)
        self._sample_yardline = float(yardline_100)
        for source, mask in self._candidates(team, action, down, distance, field):
            pool = self.pbp.loc[mask]
            if len(pool) >= self.min_sample:
                row = pool.iloc[int(rng.integers(0, len(pool)))].to_dict()
                row["_adapter_source"] = source
                row["_adapter_n"] = int(len(pool))
                # Historical flags describe the source game, not this simulated state.
                yards = float(pd.to_numeric(pd.Series([row.get("yards_gained", 0)]),
                                             errors="coerce").fillna(0).iloc[0])
                # Engine recomputes these against the post-penalty simulated state.
                row["first_down"] = 0
                row["touchdown"] = 0
                self.audit.append({"team": team, "action": action, "source": source,
                                   "n": int(len(pool))})
                return row
        counts = [(name, int(mask.sum())) for name, mask in
                  self._candidates(team, action, down, distance, field)]
        raise AdapterGateError(
            f"empirical pool below min_sample={self.min_sample}: "
            f"team={team} action={action} bucket={(down, distance, field)} counts={counts}"
        )

    def action_probabilities(self, team: str, down: str, distance: str,
                             field: str) -> tuple[dict[str, float], str, int]:
        # Action proportions use play counts, not an average of weekly percentages.
        base = self.pbp["down_bucket"].astype(str).eq(str(down))
        base &= self.pbp["distance_bucket"].astype(str).eq(str(distance))
        valid = pd.to_numeric(self.pbp.get("down", pd.Series(index=self.pbp.index, dtype=float)),
                              errors="coerce").between(1, 4)
        valid &= pd.to_numeric(self.pbp.get("ydstogo", pd.Series(index=self.pbp.index, dtype=float)),
                               errors="coerce").gt(0)
        field_mask = self.pbp["field_bucket"].astype(str).eq(str(field))
        team_mask = self.pbp["posteam"].astype(str).eq(str(team))
        tiers = [
            ("team_recent", team_mask & self.recent & base & valid & field_mask),
            ("team_recent_drop_field", team_mask & self.recent & base & valid),
            ("team_full", team_mask & base & valid & field_mask),
            ("team_full_drop_field", team_mask & base & valid),
            ("league_recent", self.recent & base & valid & field_mask),
            ("league_recent_drop_field", self.recent & base & valid),
            ("league_full", base & valid & field_mask),
            ("league_full_drop_field", base & valid),
        ]
        for source, mask in tiers:
            rows = self.pbp.loc[mask]
            rows = rows[rows["action"].astype(str).str.lower().isin(["run", "pass"])]
            n = len(rows)
            if n >= self.min_sample:
                counts = rows["action"].astype(str).str.lower().value_counts()
                run = int(counts.get("run", 0))
                pas = int(counts.get("pass", 0))
                total = run + pas
                if total:
                    return {"run": run / total, "pass": pas / total}, source, total
        raise AdapterGateError(
            f"no supported action probabilities team={team} bucket={(down, distance, field)}"
        )


def install_clock_and_empirical_play_adapter(sim, engine_module,
                                              sampler: EmpiricalPlaySampler):
    """Attach instance-only behavior; caller must still gate special teams."""
    original_advance = sim.advance_clock
    original_execute = sim.execute_play
    original_kickoff = sim.kickoff
    original_end_drive = sim.end_drive

    sim._adapter_pending_period_end = False
    sim._adapter_clock_audit = []

    def advance_clock(self, seconds, stoppage=False):
        state = self.state
        seconds = int(max(0, seconds))
        before = int(state.quarter_seconds_remaining)
        consumed = min(seconds, before)
        state.quarter_seconds_remaining = max(0, before - consumed)
        state.half_seconds_remaining = max(0, state.half_seconds_remaining - consumed)
        state.game_seconds_remaining = max(0, state.game_seconds_remaining - consumed)
        if state.quarter_seconds_remaining == 0 and before > 0:
            self._adapter_pending_period_end = True
            self._adapter_clock_audit.append({
                "quarter": int(state.quarter), "requested_seconds": seconds,
                "consumed_seconds": consumed, "discarded_after_period_zero": max(0, seconds-consumed)
            })
        if state.half in (1, 2) and state.half_seconds_remaining <= 120:
            state.two_minute_warning_used = True

    def execute_play(self):
        try:
            return original_execute()
        finally:
            # Resolve the live play, score, turnover, and PAT before changing periods.
            if self._adapter_pending_period_end:
                self._adapter_pending_period_end = False
                self.end_quarter()

    def kickoff(self, receiving_team):
        raise UnsupportedSpecialTeams(
            "full-game simulation blocked: empirical kickoff/return adapter not installed"
        )

    def sample_outcome(self, action):
        state = self.state
        return sampler.sample(
            team=state.possession,
            action=str(action).lower(),
            down=engine_module.bucket_down(state.down),
            distance=engine_module.bucket_distance(state.distance),
            field=engine_module.bucket_field(state.yardline_100),
            rng=self.rng,
            distance_yards=state.distance,
            yardline_100=state.yardline_100,
        )

    def fallback_outcome(self, action):
        raise AdapterGateError(f"synthetic fallback blocked for action={action}")

    def maybe_penalty(self):
        raise UnsupportedSpecialTeams(
            "play blocked: empirical penalty/declined/offsetting-penalty model not installed"
        )

    def end_drive(self, reason, turnover=False, kickoff=False):
        if kickoff:
            raise UnsupportedSpecialTeams(
                "drive-ending kickoff blocked until empirical kickoff/return model is installed"
            )
        return original_end_drive(reason=reason, turnover=turnover, kickoff=False)

    def record_pat(self, team):
        raise UnsupportedSpecialTeams("PAT outcome model not installed")

    def record_two_point(self, team):
        raise UnsupportedSpecialTeams("two-point conversion outcome model not installed")

    def model_action(self):
        state = self.state
        probs, source, n = sampler.action_probabilities(
            state.possession,
            engine_module.bucket_down(state.down),
            engine_module.bucket_distance(state.distance),
            engine_module.bucket_field(state.yardline_100),
        )
        self._adapter_last_action_source = {"source": source, "n": n}
        if state.down == 4:
            # Preserve existing field-goal/punt/decision policy; the go decision
            # below is team-specific rather than the engine's hardcoded 50/50.
            return self.fourth_down_decision({
                "run": probs["run"], "pass": probs["pass"],
                "punt": 0.0, "field_goal": 0.0
            })
        weights = np.array([probs["run"], probs["pass"]], dtype=float)
        hurry = engine_module.clock_hurry_factor(state) * engine_module.score_hurry_factor(state)
        if hurry > 1.15:
            weights[1] *= hurry
        if state.yardline_100 <= 10:
            weights[0] *= 1.15
        if state.down == 3 and state.distance >= 8:
            weights[1] *= 1.2
        weights /= weights.sum()
        return self.rng.choice(["run", "pass"], p=weights)

    def go_play_action(self):
        state = self.state
        probs, source, n = sampler.action_probabilities(
            state.possession,
            engine_module.bucket_down(state.down),
            engine_module.bucket_distance(state.distance),
            engine_module.bucket_field(state.yardline_100),
        )
        self._adapter_last_go_source = {"source": source, "n": n}
        return self.rng.choice(["run", "pass"], p=[probs["run"], probs["pass"]])

    def block_synthetic_special_teams(self, *args, **kwargs):
        raise UnsupportedSpecialTeams(
            "full-game simulation blocked: empirical FG/punt/kickoff/PAT adapter not installed"
        )

    sim.advance_clock = MethodType(advance_clock, sim)
    sim.execute_play = MethodType(execute_play, sim)
    sim.kickoff = MethodType(kickoff, sim)
    sim.sample_outcome = MethodType(sample_outcome, sim)
    sim.fallback_outcome = MethodType(fallback_outcome, sim)
    sim.maybe_penalty = MethodType(maybe_penalty, sim)
    sim.end_drive = MethodType(end_drive, sim)
    sim.record_pat = MethodType(record_pat, sim)
    sim.record_two_point = MethodType(record_two_point, sim)
    sim.model_action = MethodType(model_action, sim)
    sim.go_play_action = MethodType(go_play_action, sim)
    sim.attempt_fg = MethodType(block_synthetic_special_teams, sim)
    sim.execute_punt = MethodType(block_synthetic_special_teams, sim)
    sim.execute_punt_block = MethodType(block_synthetic_special_teams, sim)
    return {
        "original_advance_clock": original_advance,
        "original_execute_play": original_execute,
        "original_kickoff": original_kickoff,
        "original_end_drive": original_end_drive,
        "sampler": sampler,
    }


def build_pregame_simulator(engine_module, home_team: str, away_team: str,
                            player_games_pregame: pd.DataFrame, season: int,
                            seed: int = 1, **kwargs):
    """Build rosters from strict pregame rows, then restore engine module globals."""
    required = {"team", "season", "week", "player_id", "player_name", "position_clean"}
    missing = required - set(player_games_pregame.columns)
    if missing:
        raise AdapterGateError(f"roster frame missing columns: {sorted(missing)}")
    old_players = engine_module.players_df
    old_builder = engine_module.build_roster
    try:
        engine_module.players_df = player_games_pregame.copy()
        # Constructor calls build_roster(team) without passing season; bind target season.
        target_season = int(season)
        engine_module.build_roster = lambda team, season=2025: old_builder(team, season=target_season)
        sim = engine_module.DriveSim2(home_team, away_team, seed=seed, **kwargs)
    finally:
        engine_module.players_df = old_players
        engine_module.build_roster = old_builder
    for team in (home_team, away_team):
        roster = sim.rosters.get(team)
        if not isinstance(roster, dict) or roster.get("players", pd.DataFrame()).empty or roster.get("qb_id") is None:
            raise AdapterGateError(f"missing usable roster/QB for {team}")
    return sim
