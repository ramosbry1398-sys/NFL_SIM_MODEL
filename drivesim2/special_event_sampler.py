"""Research-only empirical special-event sampler for raw nflverse PBP.

Event rows are sampled intact; this module does not execute NFL rules or patch
the canonical engine. Event execution remains gated until callers validate
field semantics, penalty enforcement, return logic, and scoring transitions.
"""
from __future__ import annotations
from typing import Any, Callable
import numpy as np
import pandas as pd

try:
    from drive_decision_index import _project_pbp
except ImportError:
    from .drive_decision_index import _project_pbp


class EventSamplerError(RuntimeError):
    """Raised when an event schema or empirical pool is unsupported."""


def _flag(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0).eq(1)


def _play_type(frame: pd.DataFrame, value: str) -> pd.Series:
    if "play_type" not in frame:
        return pd.Series(False, index=frame.index)
    return frame["play_type"].astype("string").str.lower().eq(value)


_EVENT_SPECS: dict[str, dict[str, Any]] = {
    "field_goal": {
        "mask_columns": ("field_goal_attempt",),
        "mask": lambda d: _flag(d, "field_goal_attempt") | _play_type(d, "field_goal"),
        "team_col": "posteam",
        "required": ("field_goal_result", "kick_distance"),
        "nonnull": ("field_goal_result", "kick_distance"),
        "outcomes": ("field_goal_result", "kick_distance", "kicker_player_id"),
    },
    "punt": {
        "mask_columns": ("punt_attempt",),
        "mask": lambda d: _flag(d, "punt_attempt") | _play_type(d, "punt"),
        "team_col": "posteam",
        "required": ("punt_blocked", "kick_distance"),
        "nonnull": ("kick_distance",),
        "outcomes": ("punt_blocked", "kick_distance", "punt_inside_twenty",
                     "punt_in_endzone", "punt_out_of_bounds", "punt_downed",
                     "punt_fair_catch", "punt_returner_player_id", "punter_player_id", "return_yards"),
    },
    "kickoff": {
        "mask_columns": ("kickoff_attempt",),
        "mask": lambda d: _flag(d, "kickoff_attempt") | _play_type(d, "kickoff"),
        "team_col": "posteam",
        "required": ("kick_distance",),
        "nonnull": ("kick_distance",),
        "outcomes": ("kick_distance", "kickoff_returner_player_id",
                     "return_yards", "kickoff_touchback",
                     "kickoff_in_endzone", "kickoff_out_of_bounds",
                     "kickoff_downed", "kickoff_fair_catch"),
    },
    "extra_point": {
        "mask_columns": ("extra_point_attempt",),
        "mask": lambda d: _flag(d, "extra_point_attempt") | _play_type(d, "extra_point"),
        "team_col": "posteam",
        "required": ("extra_point_result",),
        "nonnull": ("extra_point_result",),
        "outcomes": ("extra_point_result",),
    },
    "two_point": {
        "mask_columns": ("two_point_attempt",),
        "mask": lambda d: _flag(d, "two_point_attempt"),
        "team_col": "posteam",
        "required": ("two_point_conv_result",),
        "nonnull": ("two_point_conv_result",),
        "outcomes": ("two_point_conv_result",),
    },
    "penalty": {
        "mask_columns": ("penalty",),
        "mask": lambda d: _flag(d, "penalty"),
        "team_col": "penalty_team",
        "required": ("penalty_type", "penalty_yards", "penalty_team"),
        "nonnull": ("penalty_type", "penalty_team"),
        "outcomes": ("penalty_type", "penalty_yards", "penalty_team",
                     "penalty_declined", "penalty_offsetting", "penalty_no_play",
                     "penalty_first_down"),
    },
    "interception": {
        "mask_columns": ("interception",),
        "mask": lambda d: _flag(d, "interception"),
        "team_col": "posteam",
        "required": ("interception_player_id",),
        "nonnull": (),
        "outcomes": ("interception_player_id", "return_yards"),
    },
    "fumble_lost": {
        "mask_columns": ("fumble_lost",),
        "mask": lambda d: _flag(d, "fumble_lost"),
        "team_col": "posteam",
        "required": ("fumble_recovery_1_team", "fumble_recovery_1_yards"),
        "nonnull": ("fumble_recovery_1_team",),
        "outcomes": ("fumble_recovery_1_team", "fumble_recovery_1_yards",
                     "return_yards"),
    },
}



def audit_event_outcomes(raw_pbp: pd.DataFrame) -> dict[str, Any]:
    """Profile raw event rows without imposing a recent-window or target-game cutoff.

    This is a schema/coverage audit only. It never samples or executes events.
    """
    report: dict[str, Any] = {"rows": int(len(raw_pbp)), "events": {}}
    for event, spec in _EVENT_SPECS.items():
        missing = {"play_type", spec["team_col"], *spec["required"],
                   *spec["mask_columns"]} - set(raw_pbp.columns)
        if missing:
            report["events"][event] = {
                "schema_ready": False, "missing_columns": sorted(missing)
            }
            continue
        mask = spec["mask"](raw_pbp).fillna(False)
        rows = raw_pbp.loc[mask].copy()
        if spec["nonnull"]:
            complete = rows.dropna(subset=list(spec["nonnull"]))
        else:
            complete = rows
        outcomes: dict[str, Any] = {}
        for column in spec["outcomes"]:
            if column not in rows:
                continue
            series = rows[column]
            item: dict[str, Any] = {
                "non_null": int(series.notna().sum()),
                "non_null_rate": float(series.notna().mean()) if len(rows) else 0.0,
                "examples": series.dropna().astype(str).drop_duplicates().head(10).tolist(),
            }
            if pd.api.types.is_numeric_dtype(series):
                numeric = pd.to_numeric(series, errors="coerce").dropna()
                if len(numeric):
                    item["numeric_summary"] = {
                        "min": float(numeric.min()),
                        "median": float(numeric.median()),
                        "p90": float(numeric.quantile(0.90)),
                        "max": float(numeric.max()),
                    }
                    if numeric.nunique() <= 20:
                        counts = series.dropna().astype(str).value_counts()
                        item["value_counts"] = {str(k): int(v) for k, v in counts.items()}
            else:
                counts = series.dropna().astype(str).value_counts().head(20)
                if len(counts):
                    item["value_counts"] = {str(k): int(v) for k, v in counts.items()}
            outcomes[column] = item
        team_counts = rows[spec["team_col"]].dropna().astype(str).value_counts()
        report["events"][event] = {
            "schema_ready": True,
            "event_rows": int(len(rows)),
            "complete_required_rows": int(len(complete)),
            "team_field": spec["team_col"],
            "team_counts": {str(k): int(v) for k, v in team_counts.items()},
            "outcomes": outcomes,
        }
    return report

class EmpiricalEventSampler:
    """Samples event rows with pregame cutoff and auditable team/league backoff.

    The team key is the offense responsible for the event (posteam), except
    penalties, which are conditioned on the penalized team (penalty_team).
    """

    def __init__(self, raw_pbp: pd.DataFrame, season: int, week: int,
                 recent_weeks: int, min_sample: int = 30,
                 game_date: str | None = None):
        if recent_weeks < 1 or min_sample < 1:
            raise ValueError("recent_weeks and min_sample must be positive")
        missing = {"season", "week", "game_date"} - set(raw_pbp.columns)
        if missing:
            raise EventSamplerError(f"raw PBP missing cutoff columns: {sorted(missing)}")
        needed_columns = {
            "season", "week", "game_date", "game_id", "play_id",
            "season_type", "play_type", "posteam", "defteam",
            "yardline_100", "qtr", "game_seconds_remaining",
            "return_touchdown", "down", "ydstogo", "punt_blocked",
            "return_team", "yrdln", "return_yards",
            "kickoff_touchback", "kickoff_in_endzone",
            "kickoff_out_of_bounds", "kickoff_downed",
            "kickoff_fair_catch", "kickoff_returner_player_id",
        }
        for spec in _EVENT_SPECS.values():
            needed_columns.add(spec["team_col"])
            needed_columns.update(spec["required"])
            needed_columns.update(spec["mask_columns"])
            needed_columns.update(spec["outcomes"])
        frame = _project_pbp(raw_pbp, needed_columns)
        frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
        frame["week"] = pd.to_numeric(frame["week"], errors="coerce")
        week_key = frame["season"] * 100 + frame["week"]
        frame = frame.loc[week_key.lt(int(season) * 100 + int(week))].copy()
        if game_date is not None:
            dates = pd.to_datetime(frame["game_date"], errors="coerce").dt.date
            frame = frame.loc[dates < pd.Timestamp(game_date).date()].copy()
        if "season_type" in frame:
            frame = frame.loc[
                frame["season_type"].astype("string").str.upper().eq("REG")
            ].copy()
        if frame.empty:
            raise EventSamplerError("no pregame regular-season raw PBP rows remain after cutoff")
        self.season, self.week = int(season), int(week)
        self.recent_weeks, self.min_sample = int(recent_weeks), int(min_sample)
        self.frame = frame.reset_index(drop=True)
        keys = self.frame["season"] * 100 + self.frame["week"]
        distinct = np.sort(keys.dropna().unique())
        self.frame["_event_recent"] = keys.isin(set(distinct[-self.recent_weeks:])).to_numpy()
        self.audit: list[dict[str, Any]] = []

    def _event_frame(self, event: str) -> pd.DataFrame:
        if event not in _EVENT_SPECS:
            raise EventSamplerError(f"unknown empirical event: {event}")
        spec = _EVENT_SPECS[event]
        missing = {"play_type", spec["team_col"], *spec["required"],
                   *spec["mask_columns"]} - set(self.frame.columns)
        if missing:
            raise EventSamplerError(
                f"{event} event schema incomplete; missing columns={sorted(missing)}"
            )
        mask = spec["mask"](self.frame).fillna(False)
        rows = self.frame.loc[mask].copy()
        # Keep null optional result fields: null can encode a valid no-return/no-flag state.
        if spec["nonnull"]:
            rows = rows.dropna(subset=list(spec["nonnull"]))
        return rows

    def coverage(self) -> dict[str, Any]:
        report: dict[str, Any] = {}
        for event, spec in _EVENT_SPECS.items():
            missing = {"play_type", spec["team_col"], *spec["required"]} - set(self.frame.columns)
            if missing:
                report[event] = {"schema_ready": False, "missing_columns": sorted(missing)}
                continue
            rows = self._event_frame(event)
            outcome_fields = [c for c in spec["outcomes"] if c in rows.columns]
            report[event] = {
                "schema_ready": True,
                "event_rows": int(len(rows)),
                "team_count": int(rows[spec["team_col"]].nunique(dropna=True)),
                "outcome_fields": {
                    c: {
                        "non_null": int(rows[c].notna().sum()),
                        "non_null_rate": float(rows[c].notna().mean()) if len(rows) else 0.0,
                        "examples": rows[c].dropna().astype(str).drop_duplicates().head(8).tolist(),
                    } for c in outcome_fields
                },
            }
        return report

    def support(self, event: str, team: str) -> dict[str, Any]:
        """Return cutoff-specific backoff counts without drawing an event row."""
        spec = _EVENT_SPECS.get(event)
        if spec is None:
            raise EventSamplerError(f"unknown empirical event: {event}")
        candidates = self._event_frame(event)
        team_values = candidates[spec["team_col"]].astype("string")
        team_rows = candidates.loc[team_values.eq(str(team))]
        recent = candidates["_event_recent"]
        team_recent = team_rows.loc[team_rows["_event_recent"]]
        league_recent = candidates.loc[recent]
        counts = {
            "team_recent": int(len(team_recent)),
            "team_full": int(len(team_rows)),
            "league_recent": int(len(league_recent)),
            "league_full": int(len(candidates)),
        }
        selected = next((name for name in
                         ("team_recent", "team_full", "league_recent", "league_full")
                         if counts[name] >= self.min_sample), None)
        return {
            "event": event, "team": str(team), "min_sample": self.min_sample,
            "event_rows_after_cutoff": int(len(candidates)),
            "team_rows_after_cutoff": int(len(team_rows)),
            "tier_counts": counts, "selected_source": selected,
            "supported": selected is not None,
        }

    def sample(self, event: str, team: str,
               rng: np.random.Generator,
               row_filter: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
        spec = _EVENT_SPECS.get(event)
        if spec is None:
            raise EventSamplerError(f"unknown empirical event: {event}")
        candidates = self._event_frame(event)
        if row_filter is not None:
            keep = candidates.apply(lambda row: bool(row_filter(row)), axis=1)
            candidates = candidates.loc[keep].copy()
        candidates["_event_team"] = candidates[spec["team_col"]].astype("string")
        tiers = (("team_recent", True, True), ("team_full", True, False),
                 ("league_recent", False, True), ("league_full", False, False))
        counts: dict[str, int] = {}
        for source, team_only, recent_only in tiers:
            pool = candidates
            if team_only:
                pool = pool.loc[pool["_event_team"].eq(str(team))]
            if recent_only:
                pool = pool.loc[pool["_event_recent"]]
            counts[source] = int(len(pool))
            if len(pool) >= self.min_sample:
                row = pool.iloc[int(rng.integers(0, len(pool)))].drop(
                    labels=["_event_team", "_event_recent"], errors="ignore"
                ).to_dict()
                audit = {"event": event, "team": str(team),
                         "source": source, "n": int(len(pool))}
                self.audit.append(audit)
                return {**audit, "row": row}
        raise EventSamplerError(
            f"empirical {event} pool below min_sample={self.min_sample}; "
            f"team={team}; tier_counts={counts}"
        )


def audit_event_support(raw_pbp: pd.DataFrame, target_games: pd.DataFrame,
                       recent_weeks: int = 8, min_sample: int = 30,
                       events: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Audit empirical event backoff support for both teams at target-game cutoffs.

    target_games must contain game_id, season, week, game_date, home_team,
    and away_team. One sampler is reused for games sharing a cutoff, avoiding
    repeated full-dataframe indexing for same-date games.
    """
    required_targets = {"game_id", "season", "week", "game_date",
                        "home_team", "away_team"}
    missing_targets = required_targets - set(target_games.columns)
    if missing_targets:
        raise EventSamplerError(
            f"target game table missing columns: {sorted(missing_targets)}"
        )
    selected_events = tuple(events or _EVENT_SPECS.keys())
    unknown = set(selected_events) - set(_EVENT_SPECS)
    if unknown:
        raise EventSamplerError(f"unknown event types: {sorted(unknown)}")

    # Keep only fields needed by the sampler. This materially reduces the
    # repeated memory footprint versus copying the 372-column raw PBP table.
    needed = {"season", "week", "game_date", "play_type"}
    for event in selected_events:
        spec = _EVENT_SPECS[event]
        needed.add(spec["team_col"])
        needed.update(spec["required"])
        needed.update(spec["mask_columns"])
    missing_raw = needed - set(raw_pbp.columns)
    if missing_raw:
        raise EventSamplerError(
            f"raw PBP missing event audit columns: {sorted(missing_raw)}"
        )
    compact = raw_pbp.loc[:, sorted(needed)].copy()
    cache: dict[tuple[int, int, str], EmpiricalEventSampler] = {}
    output: list[dict[str, Any]] = []
    games = target_games.copy()
    for col in ("season", "week"):
        games[col] = pd.to_numeric(games[col], errors="raise").astype(int)
    games["game_date"] = pd.to_datetime(games["game_date"], errors="raise").dt.strftime("%Y-%m-%d")
    for game in games.sort_values(["season", "week", "game_date", "game_id"]).itertuples(index=False):
        cache_key = (int(game.season), int(game.week), str(game.game_date))
        sampler = cache.get(cache_key)
        if sampler is None:
            sampler = EmpiricalEventSampler(
                compact, season=cache_key[0], week=cache_key[1],
                recent_weeks=recent_weeks, min_sample=min_sample,
                game_date=cache_key[2],
            )
            cache[cache_key] = sampler
        for team_role, team in (("home", game.home_team), ("away", game.away_team)):
            for event in selected_events:
                result = sampler.support(event, str(team))
                output.append({
                    "game_id": str(game.game_id), "season": cache_key[0],
                    "week": cache_key[1], "game_date": cache_key[2],
                    "team_role": team_role, "team": str(team),
                    **result,
                })
    return pd.DataFrame(output)
