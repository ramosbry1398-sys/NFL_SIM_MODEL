"""Research-only empirical special-event sampler.

Samples observed raw nflverse PBP event rows. It does not patch the canonical
engine or claim that event rows are ready to execute; callers must apply NFL
rules/state transitions and validate event semantics separately.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd


class EventSamplerError(RuntimeError):
    """Raised when an empirical event pool is unsupported or undersized."""


_EVENT_SPECS = {
    "field_goal": {
        "mask": lambda d: (d["play_type"].astype(str).eq("field_goal") |
            pd.to_numeric(d["field_goal_attempt"], errors="coerce").fillna(0).eq(1)),
        "team_col": "posteam", "required": ("field_goal_result", "kick_distance"),
    },
    "punt": {
        "mask": lambda d: (d["play_type"].astype(str).eq("punt") |
            pd.to_numeric(d["punt_attempt"], errors="coerce").fillna(0).eq(1)),
        "team_col": "posteam", "required": ("punt_blocked", "kick_distance", "return_yards"),
    },
    "kickoff": {
        "mask": lambda d: (d["play_type"].astype(str).eq("kickoff") |
            pd.to_numeric(d["kickoff_attempt"], errors="coerce").fillna(0).eq(1)),
        "team_col": "posteam", "required": ("kick_distance",),
    },
    "extra_point": {
        "mask": lambda d: (d["play_type"].astype(str).eq("extra_point") |
            pd.to_numeric(d["extra_point_attempt"], errors="coerce").fillna(0).eq(1)),
        "team_col": "posteam", "required": ("extra_point_result",),
    },
    "two_point": {
        "mask": lambda d: pd.to_numeric(d["two_point_attempt"], errors="coerce").fillna(0).eq(1),
        "team_col": "posteam", "required": ("two_point_conv_result",),
    },
    "penalty": {
        "mask": lambda d: pd.to_numeric(d["penalty"], errors="coerce").fillna(0).eq(1),
        "team_col": "penalty_team", "required": ("penalty_type", "penalty_yards", "penalty_team"),
    },
    "interception": {
        "mask": lambda d: pd.to_numeric(d["interception"], errors="coerce").fillna(0).eq(1),
        "team_col": "defteam", "required": ("interception_player_id",),
    },
    "fumble_lost": {
        "mask": lambda d: pd.to_numeric(d["fumble_lost"], errors="coerce").fillna(0).eq(1),
        "team_col": "fumble_recovery_1_team", "required": ("fumble_recovery_1_team",),
    },
}


class EmpiricalEventSampler:
    """Team/recent/full empirical event-row sampler with strict pregame cutoff."""

    def __init__(self, raw_pbp: pd.DataFrame, season: int, week: int,
                 recent_weeks: int, min_sample: int = 10,
                 game_date: str | None = None):
        if recent_weeks < 1 or min_sample < 1:
            raise ValueError("recent_weeks and min_sample must be positive")
        required = {"season", "week", "game_date"}
        missing = required - set(raw_pbp.columns)
        if missing:
            raise EventSamplerError(f"raw PBP missing cutoff columns: {sorted(missing)}")
        frame = raw_pbp.copy()
        frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
        frame["week"] = pd.to_numeric(frame["week"], errors="coerce")
        keys = frame["season"] * 100 + frame["week"]
        frame = frame.loc[keys.lt(int(season) * 100 + int(week))].copy()
        if game_date is not None:
            dates = pd.to_datetime(frame["game_date"], errors="coerce").dt.date
            frame = frame.loc[dates < pd.Timestamp(game_date).date()].copy()
        if frame.empty:
            raise EventSamplerError("no pregame raw PBP rows remain after cutoff")
        self.season, self.week = int(season), int(week)
        self.recent_weeks, self.min_sample = int(recent_weeks), int(min_sample)
        self.frame = frame.reset_index(drop=True)
        week_keys = self.frame["season"] * 100 + self.frame["week"]
        prior = np.sort(week_keys.dropna().unique())
        self.frame["_event_recent"] = week_keys.isin(set(prior[-self.recent_weeks:])).to_numpy()
        self.audit: list[dict[str, Any]] = []

    def coverage(self) -> dict[str, Any]:
        report = {}
        for event, spec in _EVENT_SPECS.items():
            required = set(spec["required"]) | {"play_type", spec["team_col"]}
            present = required.intersection(self.frame.columns)
            if "play_type" not in self.frame or not set(spec["required"]).issubset(self.frame.columns):
                n = 0
            else:
                n = int(spec["mask"](self.frame).fillna(False).sum())
            report[event] = {
                "rows": n, "team_field_available": spec["team_col"] in self.frame,
                "required_fields_available": sorted(set(spec["required"]).intersection(self.frame.columns)),
                "required_fields_missing": sorted(set(spec["required"]) - set(self.frame.columns)),
            }
        return report

    def sample(self, event: str, team: str, rng: np.random.Generator) -> dict[str, Any]:
        if event not in _EVENT_SPECS:
            raise EventSamplerError(f"unknown empirical event: {event}")
        spec = _EVENT_SPECS[event]
        needed = {"play_type", spec["team_col"], *spec["required"]}
        missing = needed - set(self.frame.columns)
        if missing:
            raise EventSamplerError(f"{event} event schema incomplete; missing columns={sorted(missing)}")
        candidates = self.frame.loc[spec["mask"](self.frame).fillna(False)].dropna(
            subset=list(spec["required"])
        ).copy()
        candidates["_event_team"] = candidates[spec["team_col"]].astype("string")
        tiers = (("team_recent", True, True), ("team_full", True, False),
                 ("league_recent", False, True), ("league_full", False, False))
        counts = {}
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
                self.audit.append({"event": event, "team": str(team),
                                   "source": source, "n": int(len(pool))})
                return {"event": event, "team": str(team), "source": source,
                        "n": int(len(pool)), "row": row}
        raise EventSamplerError(
            f"empirical {event} pool below min_sample={self.min_sample}; "
            f"team={team}; tier_counts={counts}"
        )
