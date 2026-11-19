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
        "carries", "targets", "receptions", "rushing_yards", "receiving_yards",
        "passing_yards", "passing_tds", "rushing_tds", "receiving_tds",
        "target_share", "offense_snaps", "offense_pct",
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
    next_exists = next_qtr.notna()
    same_period_elapsed = delta.where(delta.gt(0), 5)
    elapsed = np.where(same_period, same_period_elapsed,
                       np.where(next_exists, period_left, 5))
    p["elapsed_seconds"] = np.clip(pd.Series(elapsed, index=p.index).fillna(5), 5, 45).astype(int)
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


def special_teams_column_audit(pbp: pd.DataFrame) -> dict[str, Any]:
    """Discover raw PBP event fields and report coverage without guessing schema."""
    semantic_candidates = {
        "field_goal": ("field_goal_attempt", "field_goal_result", "kick_distance", "fg_prob"),
        "punt": ("punt_attempt", "punt_blocked", "punt_inside_twenty", "punt_in_endzone",
                 "punt_out_of_bounds", "punt_downed", "punt_fair_catch", "kick_distance"),
        "kickoff": ("kickoff_attempt", "kickoff_returner_player_id", "kickoff_return_yards",
                    "kickoff_touchback", "kickoff_in_endzone", "kickoff_out_of_bounds",
                    "kickoff_downed", "kickoff_fair_catch", "kick_distance"),
        "conversion": ("extra_point_attempt", "extra_point_result", "two_point_attempt",
                       "two_point_conv_result"),
        "penalty": ("penalty", "penalty_type", "penalty_yards", "penalty_team",
                    "penalty_declined", "penalty_offsetting", "penalty_no_play",
                    "penalty_first_down"),
        "turnover_return": ("interception", "interception_player_id", "fumble_lost",
                            "fumble_recovery_1_team", "fumble_recovery_1_yards",
                            "return_yards"),
    }
    columns = set(map(str, pbp.columns))
    found = {
        group: [name for name in names if name in columns]
        for group, names in semantic_candidates.items()
    }
    pattern_hits = {
        group: sorted(c for c in columns if any(token in c.lower() for token in tokens))
        for group, tokens in {
            "field_goal": ("field_goal", "fg_", "kick_distance"),
            "punt": ("punt", "return_yards", "kick_distance"),
            "kickoff": ("kickoff", "return_yards", "kick_distance"),
            "conversion": ("extra_point", "two_point", "conversion"),
            "penalty": ("penalty",),
            "turnover_return": ("interception", "fumble", "return_yards"),
        }.items()
    }
    coverage = {}
    for group, names in found.items():
        coverage[group] = {}
        for name in names:
            col = pbp[name]
            non_null = int(col.notna().sum())
            if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                nonzero = int((pd.to_numeric(col, errors="coerce").fillna(0) != 0).sum())
            else:
                nonzero = int((col.notna() & col.astype(str).ne("")).sum())
            coverage[group][name] = {
                "non_null": non_null,
                "nonzero_or_nonempty": nonzero,
                "examples": col.dropna().astype(str).drop_duplicates().head(8).tolist(),
            }
    play_types = {}
    if "play_type" in pbp.columns:
        play_types = pbp["play_type"].fillna("<NA>").astype(str).value_counts().to_dict()
    return {
        "rows": int(len(pbp)),
        "columns": int(len(pbp.columns)),
        "found_semantics": found,
        "pattern_hits": pattern_hits,
        "coverage": coverage,
        "play_type_counts": play_types,
    }

class EmpiricalPlaySampler:
    """Indexed play-level sampler with audited team/league recent/full backoff."""

    def __init__(self, pbp: pd.DataFrame, season: int, week: int,
                 recent_weeks: int, min_sample: int = 30,
                 allow_turnovers: bool = False, exclude_penalties: bool = True):
        self.pbp = pbp.copy().reset_index(drop=True)
        self.season = int(season)
        self.week = int(week)
        self.recent_weeks = int(recent_weeks)
        self.min_sample = int(min_sample)
        self.allow_turnovers = bool(allow_turnovers)
        self.exclude_penalties = bool(exclude_penalties)
        if self.min_sample < 1:
            raise ValueError("min_sample must be >= 1")
        required = {"posteam", "action", "down_bucket", "distance_bucket",
                    "field_bucket", "yards_gained", "season", "week", "down",
                    "ydstogo", "elapsed_seconds"}
        missing = required - set(self.pbp.columns)
        if missing:
            raise AdapterGateError(f"sampler missing columns: {sorted(missing)}")

        self.pbp["_team_key"] = self.pbp["posteam"].astype(str)
        self.pbp["_action_key"] = self.pbp["action"].astype(str).str.lower()
        self.pbp["_down_key"] = self.pbp["down_bucket"].astype(str)
        self.pbp["_distance_key"] = self.pbp["distance_bucket"].astype(str)
        self.pbp["_field_key"] = self.pbp["field_bucket"].astype(str)
        valid = pd.to_numeric(self.pbp["down"], errors="coerce").between(1, 4)
        valid &= pd.to_numeric(self.pbp["ydstogo"], errors="coerce").gt(0)
        valid &= self.pbp["_action_key"].isin(["run", "pass", "punt", "field_goal"])
        if self.exclude_penalties and "penalty" in self.pbp.columns:
            valid &= pd.to_numeric(self.pbp["penalty"], errors="coerce").fillna(0).ne(1)
        if "play_type" in self.pbp.columns:
            valid &= self.pbp["play_type"].astype("string").str.lower().ne("no_play").fillna(True)
        self.pbp = self.pbp.loc[valid].reset_index(drop=True)

        recent_mask = _recent_mask(self.pbp, self.season, self.week, self.recent_weeks)
        self._indices = {}
        self._build_indices("team_recent", self.pbp.loc[recent_mask],
                            ["_team_key", "_action_key", "_down_key", "_distance_key", "_field_key"])
        self._build_indices("team_recent_drop_field", self.pbp.loc[recent_mask],
                            ["_team_key", "_action_key", "_down_key", "_distance_key"])
        self._build_indices("team_full", self.pbp,
                            ["_team_key", "_action_key", "_down_key", "_distance_key", "_field_key"])
        self._build_indices("team_full_drop_field", self.pbp,
                            ["_team_key", "_action_key", "_down_key", "_distance_key"])
        self._build_indices("league_recent", self.pbp.loc[recent_mask],
                            ["_action_key", "_down_key", "_distance_key", "_field_key"])
        self._build_indices("league_recent_drop_field", self.pbp.loc[recent_mask],
                            ["_action_key", "_down_key", "_distance_key"])
        self._build_indices("league_full", self.pbp,
                            ["_action_key", "_down_key", "_distance_key", "_field_key"])
        self._build_indices("league_full_drop_field", self.pbp,
                            ["_action_key", "_down_key", "_distance_key"])
        self.audit = []

    def _build_indices(self, source: str, frame: pd.DataFrame, columns: list[str]):
        index = {}
        if not frame.empty:
            for key, positions in frame.groupby(columns, sort=False).indices.items():
                if not isinstance(key, tuple):
                    key = (key,)
                index[key] = frame.index.to_numpy()[positions]
        self._indices[source] = index

    def _candidate_indices(self, source: str, team: str, action: str,
                           down: str, distance: str, field: str):
        team_prefix = (str(team), action, str(down), str(distance))
        league_prefix = (action, str(down), str(distance))
        if source.startswith("team_"):
            if source.endswith("drop_field"):
                key = team_prefix
            else:
                key = team_prefix + (str(field),)
        else:
            if source.endswith("drop_field"):
                key = league_prefix
            else:
                key = league_prefix + (str(field),)
        return self._indices[source].get(key, np.array([], dtype=int))

    def sample(self, team: str, action: str, down: str, distance: str,
               field: str, rng: np.random.Generator,
               distance_yards: float, yardline_100: float) -> dict[str, Any]:
        if action not in {"run", "pass"}:
            raise UnsupportedSpecialTeams(f"no empirical {action!r} sampler is installed")
        for source in ("team_recent", "team_recent_drop_field", "team_full",
                       "team_full_drop_field", "league_recent",
                       "league_recent_drop_field", "league_full",
                       "league_full_drop_field"):
            indices = self._candidate_indices(source, team, action, down, distance, field)
            if len(indices) >= self.min_sample:
                pos = int(indices[int(rng.integers(0, len(indices)))])
                row = self.pbp.iloc[pos].to_dict()
                row["_adapter_source"] = source
                row["_adapter_n"] = int(len(indices))
                if not self.allow_turnovers:
                    if int(pd.to_numeric(pd.Series([row.get("interception", 0)]),
                                         errors="coerce").fillna(0).iloc[0]) > 0:
                        raise UnsupportedSpecialTeams("empirical interception-return model not installed")
                    if int(pd.to_numeric(pd.Series([row.get("fumble_lost", 0)]),
                                         errors="coerce").fillna(0).iloc[0]) > 0:
                        raise UnsupportedSpecialTeams("empirical fumble-return model not installed")
                # Source-game flags are never reused; engine recomputes from simulated state.
                row["first_down"] = 0
                row["touchdown"] = 0
                self.audit.append({"team": team, "action": action, "source": source,
                                   "n": int(len(indices))})
                return row
        counts = [(name, len(self._candidate_indices(name, team, action, down, distance, field)))
                  for name in ("team_recent", "team_recent_drop_field", "team_full",
                               "team_full_drop_field", "league_recent",
                               "league_recent_drop_field", "league_full",
                               "league_full_drop_field")]
        raise AdapterGateError(
            f"empirical pool below min_sample={self.min_sample}: "
            f"team={team} action={action} bucket={(down, distance, field)} counts={counts}"
        )

    def action_probabilities(self, team: str, down: str, distance: str,
                             field: str) -> tuple[dict[str, float], str, int]:
        tiers = (
            ("team_recent", "team_recent_drop_field", "team"),
            ("team_full", "team_full_drop_field", "team"),
            ("league_recent", "league_recent_drop_field", "league"),
            ("league_full", "league_full_drop_field", "league"),
        )
        for exact_source, relaxed_source, scope in tiers:
            for source in (exact_source, relaxed_source):
                run_idx = self._candidate_indices(source, team, "run", down, distance, field)
                pass_idx = self._candidate_indices(source, team, "pass", down, distance, field)
                run_n, pass_n = len(run_idx), len(pass_idx)
                total = run_n + pass_n
                if total >= self.min_sample and total:
                    return {"run": run_n / total, "pass": pass_n / total}, source, total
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
    original_score = getattr(sim, "score", None)

    sim._adapter_pending_period_end = False
    sim._adapter_clock_audit = []
    sim._adapter_selected_players = {}
    sim._adapter_current_action = None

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
        self._adapter_selected_players = {}
        self._adapter_current_action = None
        try:
            return original_execute()
        finally:
            # Resolve the live play, score, turnover, and PAT before changing periods.
            if self._adapter_pending_period_end:
                self._adapter_pending_period_end = False
                if self.state.overtime:
                    # Regular-season OT is one 10-minute period; a tied expiry is a final tie.
                    self.state.game_over = True
                else:
                    self.end_quarter()

    def kickoff(self, receiving_team):
        raise UnsupportedSpecialTeams(
            "full-game simulation blocked: empirical kickoff/return adapter not installed"
        )

    def sample_outcome(self, action):
        state = self.state
        row = sampler.sample(
            team=state.possession,
            action=str(action).lower(),
            down=engine_module.bucket_down(state.down),
            distance=engine_module.bucket_distance(state.distance),
            field=engine_module.bucket_field(state.yardline_100),
            rng=self.rng,
            distance_yards=state.distance,
            yardline_100=state.yardline_100,
        )
        self._adapter_last_outcome = row
        return row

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
            # Preserve existing field-goal/punt decision policy; go-play selection is empirical.
            action = self.fourth_down_decision({
                "run": probs["run"], "pass": probs["pass"],
                "punt": 0.0, "field_goal": 0.0
            })
            self._adapter_current_action = action
            return action
        weights = np.array([probs["run"], probs["pass"]], dtype=float)
        hurry = engine_module.clock_hurry_factor(state) * engine_module.score_hurry_factor(state)
        if hurry > 1.15:
            weights[1] *= hurry
        if state.yardline_100 <= 10:
            weights[0] *= 1.15
        if state.down == 3 and state.distance >= 8:
            weights[1] *= 1.2
        weights /= weights.sum()
        action = self.rng.choice(["run", "pass"], p=weights)
        self._adapter_current_action = action
        return action

    def go_play_action(self):
        state = self.state
        probs, source, n = sampler.action_probabilities(
            state.possession,
            engine_module.bucket_down(state.down),
            engine_module.bucket_distance(state.distance),
            engine_module.bucket_field(state.yardline_100),
        )
        self._adapter_last_go_source = {"source": source, "n": n}
        action = self.rng.choice(["run", "pass"], p=[probs["run"], probs["pass"]])
        self._adapter_current_action = action
        return action

    def capture_player(method_name, role):
        original = getattr(sim, method_name, None)
        if original is None:
            return
        def wrapped(self, *args, **kwargs):
            player = original(*args, **kwargs)
            if player is not None:
                self._adapter_selected_players.setdefault(role, player)
            return player
        setattr(sim, method_name, MethodType(wrapped, sim))

    def score(self, team, points):
        original_score(team, points)
        if int(points) == 6:
            action = self._adapter_current_action
            selected = self._adapter_selected_players
            if action == "run":
                self.record_player(selected.get("rusher"), "rushing_tds", 1)
            elif action == "pass":
                self.record_player(selected.get("qb"), "passing_tds", 1)
                self.record_player(selected.get("receiver"), "receiving_tds", 1)

    def block_synthetic_special_teams(self, *args, **kwargs):
        raise UnsupportedSpecialTeams(
            "full-game simulation blocked: empirical FG/punt/kickoff/PAT adapter not installed"
        )

    if original_score is not None:
        sim.score = MethodType(score, sim)
    capture_player("choose_qb", "qb")
    capture_player("choose_rusher", "rusher")
    capture_player("choose_receiver", "receiver")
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
        "original_score": original_score,
        "sampler": sampler,
    }


def build_pregame_simulator(engine_module, home_team: str, away_team: str,
                            player_games_pregame: pd.DataFrame, season: int,
                            seed: int = 1, **kwargs):
    """Build rosters from strict pregame rows, then restore engine module globals."""
    required = {
        "team", "season", "week", "player_id", "player_name", "position_clean",
        "carries", "targets", "receptions", "rushing_yards", "receiving_yards",
        "passing_yards", "passing_tds", "rushing_tds", "receiving_tds",
        "target_share", "offense_snaps", "offense_pct",
    }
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
