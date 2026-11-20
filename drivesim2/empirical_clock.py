"""Pregame empirical play-cycle clock model for DriveSim 2.

Elapsed time is measured between successive live pass/run/punt/field-goal
decisions in the same game period. Period-boundary transitions are excluded
and must be handled by the game-state loop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from drive_decision_index import _classify, _project_pbp
except ImportError:
    from .drive_decision_index import _classify, _project_pbp


class EmpiricalClockError(RuntimeError):
    """Raised when pregame clock support is missing or insufficient."""


class EmpiricalPlayClock:
    def __init__(
        self,
        raw_pbp: pd.DataFrame,
        target_season: int,
        target_week: int,
        recent_weeks: int = 8,
        min_sample: int = 20,
        recency_decay: float = 0.88,
        max_elapsed_seconds: int = 900,
    ) -> None:
        if type(target_season) is not int or type(target_week) is not int:
            raise ValueError("target_season and target_week must be integers")
        if type(recent_weeks) is not int or recent_weeks < 1:
            raise ValueError("recent_weeks must be a positive integer")
        if type(min_sample) is not int or min_sample < 1:
            raise ValueError("min_sample must be a positive integer")
        if isinstance(recency_decay, bool) or not np.isfinite(recency_decay) or not 0 < recency_decay <= 1:
            raise ValueError("recency_decay must be finite and in (0, 1]")
        if type(max_elapsed_seconds) is not int or not 1 <= max_elapsed_seconds <= 900:
            raise ValueError("max_elapsed_seconds must be an integer from 1 through 900")

        required = {
            "season", "week", "game_id", "play_id", "qtr",
            "game_seconds_remaining", "posteam", "play_type",
        }
        missing = required - set(raw_pbp.columns)
        if missing:
            raise EmpiricalClockError(f"raw_pbp missing clock columns: {sorted(missing)}")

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
            raise EmpiricalClockError("no pregame regular-season rows remain after cutoff")
        frame["_action"] = _classify(frame)
        frame = frame.loc[frame["_action"].isin(
            ["pass", "run", "punt", "field_goal"]
        )].copy()
        frame["_qtr"] = pd.to_numeric(frame["qtr"], errors="coerce")
        frame["_clock"] = pd.to_numeric(
            frame["game_seconds_remaining"], errors="coerce"
        )
        frame["_play_id"] = pd.to_numeric(frame["play_id"], errors="coerce")
        frame = frame.dropna(
            subset=["game_id", "_qtr", "_clock", "_play_id"]
        ).copy()
        if frame.empty:
            raise EmpiricalClockError("no classifiable pregame clock rows remain")

        frame = frame.sort_values(
            ["game_id", "_play_id"], kind="stable"
        ).copy()
        grouped = frame.groupby("game_id", sort=False)
        frame["_next_qtr"] = grouped["_qtr"].shift(-1)
        frame["_next_clock"] = grouped["_clock"].shift(-1)
        frame["_elapsed"] = frame["_clock"] - frame["_next_clock"]
        frame = frame.loc[
            frame["_next_qtr"].eq(frame["_qtr"])
            & frame["_elapsed"].between(0, max_elapsed_seconds, inclusive="both")
        ].copy()
        if frame.empty:
            raise EmpiricalClockError(
                "no same-period successive live-play clock intervals remain"
            )

        week_key = frame["_season"] * 100 + frame["_week"]
        weeks = sorted(int(v) for v in week_key.dropna().unique())
        age_map = {key: len(weeks) - 1 - i for i, key in enumerate(weeks)}
        frame["_age"] = week_key.astype(int).map(age_map).astype(float)
        frame["_weight"] = np.power(recency_decay, frame["_age"])
        self.frame = frame.reset_index(drop=True)
        self.min_sample = min_sample
        self.recent_weeks = recent_weeks
        self.maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray, int]]] = {}
        for period, part in (
            ("recent", self.frame.loc[self.frame["_age"] < recent_weeks]),
            ("full", self.frame),
        ):
            self.maps[period] = {}
            for action, group in part.groupby("_action", sort=False):
                self.maps[period][str(action)] = (
                    group["_elapsed"].round().astype(int).to_numpy(),
                    group["_weight"].to_numpy(dtype=float),
                    int(len(group)),
                )

    def sample(
        self,
        action: str,
        rng: np.random.Generator,
    ) -> tuple[int, str, int]:
        for period in ("recent", "full"):
            item = self.maps[period].get(str(action))
            if item is None:
                continue
            values, weights, count = item
            if count >= self.min_sample and weights.sum() > 0:
                elapsed = int(rng.choice(values, p=weights / weights.sum()))
                return elapsed, f"{period}_{action}_clock", count
        available = {
            period: self.maps[period].get(str(action), ([], [], 0))[2]
            for period in ("recent", "full")
        }
        raise EmpiricalClockError(
            f"no clock pool meets min_sample={self.min_sample} "
            f"for action={action}; available={available}"
        )
