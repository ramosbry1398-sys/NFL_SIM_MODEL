"""Pregame empirical conversion-choice model for DriveSim 2."""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from drive_decision_index import _project_pbp
except ImportError:
    from .drive_decision_index import _project_pbp


class TryDecisionError(RuntimeError):
    """Raised when conversion-choice history is unsupported or ambiguous."""


class EmpiricalTryDecisionIndex:
    def __init__(
        self,
        raw_pbp: pd.DataFrame,
        target_season: int,
        target_week: int,
        recent_weeks: int = 8,
        min_sample: int = 20,
        recency_decay: float = 0.88,
    ) -> None:
        if type(target_season) is not int or type(target_week) is not int:
            raise ValueError("target_season and target_week must be integers")
        if type(recent_weeks) is not int or recent_weeks < 1:
            raise ValueError("recent_weeks must be a positive integer")
        if type(min_sample) is not int or min_sample < 1:
            raise ValueError("min_sample must be a positive integer")
        if isinstance(recency_decay, bool) or not np.isfinite(recency_decay) or not 0 < recency_decay <= 1:
            raise ValueError("recency_decay must be finite and in (0, 1]")

        required = {
            "season", "week", "game_id", "play_id", "posteam", "qtr",
            "extra_point_attempt", "two_point_attempt",
        }
        missing = required - set(raw_pbp.columns)
        if missing:
            raise TryDecisionError(f"raw_pbp missing try-decision columns: {sorted(missing)}")

        frame = _project_pbp(raw_pbp, required)
        frame["_season"] = pd.to_numeric(frame["season"], errors="coerce")
        frame["_week"] = pd.to_numeric(frame["week"], errors="coerce")
        frame = frame.loc[
            (frame["_season"] * 100 + frame["_week"])
            < (target_season * 100 + target_week)
        ].copy()
        if "season_type" in frame:
            frame = frame.loc[
                frame["season_type"].astype("string").str.upper().eq("REG")
            ].copy()
        if frame.empty:
            raise TryDecisionError("no pregame regular-season try rows remain")

        xp = pd.to_numeric(frame["extra_point_attempt"], errors="coerce").fillna(0).eq(1)
        two = pd.to_numeric(frame["two_point_attempt"], errors="coerce").fillna(0).eq(1)
        if (xp & two).any():
            raise TryDecisionError("row cannot be both an extra-point and two-point attempt")
        frame = frame.loc[xp | two].copy()
        if frame.empty:
            raise TryDecisionError("no pregame extra-point or two-point attempts remain")
        frame["_try_type"] = np.where(xp.loc[frame.index], "extra_point", "two_point")
        frame["_period"] = pd.to_numeric(frame["qtr"], errors="coerce")
        frame = frame.dropna(subset=["_period", "posteam"]).copy()
        frame["_period"] = frame["_period"].astype(int)
        frame["posteam"] = frame["posteam"].astype("string")
        week_key = frame["_season"] * 100 + frame["_week"]
        weeks = sorted(int(v) for v in week_key.dropna().unique())
        age_map = {key: len(weeks) - 1 - i for i, key in enumerate(weeks)}
        frame["_age"] = week_key.astype(int).map(age_map).astype(float)
        frame["_weight"] = np.power(recency_decay, frame["_age"])
        self.frame = frame.reset_index(drop=True)
        self.recent_weeks = recent_weeks
        self.min_sample = min_sample
        self.maps = {}
        for period, part in (
            ("recent", self.frame.loc[self.frame["_age"] < recent_weeks]),
            ("full", self.frame),
        ):
            self.maps[("team_period", period)] = self._group(part, ["posteam", "_period"])
            self.maps[("league_period", period)] = self._group(part, ["_period"])
            self.maps[("team_all", period)] = self._group(part, ["posteam"])
            self.maps[("league_all", period)] = self._group(part, [])

    @staticmethod
    def _group(frame: pd.DataFrame, columns: list[str]):
        if columns:
            groups = frame.groupby(columns, sort=False, dropna=False)
        else:
            groups = [((), frame)]
        result = {}
        for key, group in groups:
            if not isinstance(key, tuple):
                key = (key,)
            counts = group.groupby("_try_type")["_weight"].sum()
            result[tuple(str(v) for v in key)] = (
                counts.index.astype(str).to_numpy(),
                counts.to_numpy(dtype=float),
                int(len(group)),
            )
        return result

    def choose(
        self,
        team: str,
        period: int,
        rng: np.random.Generator,
    ) -> tuple[str, str, int]:
        if type(period) is not int or period < 1:
            raise ValueError("period must be a positive integer")
        checks = [
            ("team_period_recent", "team_period", "recent", (str(team), str(period))),
            ("league_period_recent", "league_period", "recent", (str(period),)),
            ("team_recent", "team_all", "recent", (str(team),)),
            ("league_recent", "league_all", "recent", ()),
            ("team_period_full", "team_period", "full", (str(team), str(period))),
            ("league_period_full", "league_period", "full", (str(period),)),
            ("team_full", "team_all", "full", (str(team),)),
            ("league_full", "league_all", "full", ()),
        ]
        for label, name, window, key in checks:
            item = self.maps[(name, window)].get(key)
            if item is None:
                continue
            choices, weights, count = item
            if count >= self.min_sample and len(choices) and weights.sum() > 0:
                probabilities = weights / weights.sum()
                return str(rng.choice(choices, p=probabilities)), label, count
        available = {
            label: self.maps[(name, window)].get(key, ([], [], 0))[2]
            for label, name, window, key in checks
        }
        raise TryDecisionError(
            f"no try-decision pool meets min_sample={self.min_sample}; available={available}"
        )
