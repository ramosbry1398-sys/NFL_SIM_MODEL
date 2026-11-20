"""Pregame empirical drive-decision model for DriveSim 2.

Classifies historical team decisions as pass, run, punt, or field goal and
samples a decision conditional on game situation. This module does not sample
the result of a kick or resolve the resulting possession/field position.
"""
from __future__ import annotations

import numpy as np
import pandas as pd



_CLASSIFICATION_COLUMNS = {
    "play_type", "no_play", "penalty_no_play", "extra_point_attempt",
    "two_point_attempt", "field_goal_attempt", "punt_attempt",
    "pass_attempt", "sack", "rush_attempt", "rusher_player_id",
}


def _project_pbp(
    frame: pd.DataFrame,
    required_columns: set[str],
    extra_columns: set[str] | None = None,
) -> pd.DataFrame:
    """Copy only index-relevant PBP columns, avoiding full-schema duplication."""
    wanted = (
        set(required_columns)
        | set(extra_columns or ())
        | _CLASSIFICATION_COLUMNS
        | {"season_type", "game_date"}
    )
    columns = [column for column in frame.columns if column in wanted]
    return frame.loc[:, columns].copy()


class DriveDecisionError(RuntimeError):
    """Raised when historical decision support is missing or insufficient."""


def _numeric(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _bucket_down(value: object) -> str:
    try:
        down = int(float(value))
    except (TypeError, ValueError):
        return "none"
    return str(down) if down in (1, 2, 3, 4) else "none"


def _bucket_distance(value: object) -> str:
    try:
        yards = float(value)
    except (TypeError, ValueError):
        return "none"
    if not np.isfinite(yards):
        return "none"
    if yards <= 2:
        return "short"
    if yards <= 5:
        return "medium"
    if yards <= 10:
        return "long"
    return "very_long"


def _bucket_field(value: object) -> str:
    try:
        yards = float(value)
    except (TypeError, ValueError):
        return "none"
    if not np.isfinite(yards):
        return "none"
    if yards <= 10:
        return "goal"
    if yards <= 20:
        return "red_zone"
    if yards <= 40:
        return "plus"
    if yards <= 60:
        return "midfield"
    return "backed_up"


def _classify(frame: pd.DataFrame) -> pd.Series:
    play_type = (
        frame["play_type"].astype("string").str.lower()
        if "play_type" in frame
        else pd.Series("", index=frame.index, dtype="string")
    )
    flag = lambda col: _numeric(frame, col, 0).fillna(0).eq(1)
    result = pd.Series(index=frame.index, dtype="string")
    no_play = (
        flag("no_play")
        | flag("penalty_no_play")
        | flag("extra_point_attempt")
        | flag("two_point_attempt")
        | play_type.isin([
            "no_play", "penalty", "timeout", "kickoff", "extra_point",
            "two_point", "conversion", "try",
        ])
    )
    result.loc[no_play] = pd.NA
    result.loc[~no_play & (play_type.eq("field_goal") | flag("field_goal_attempt"))] = "field_goal"
    result.loc[~no_play & (play_type.eq("punt") | flag("punt_attempt"))] = "punt"
    result.loc[
        result.isna()
        & ~no_play
        & (play_type.eq("pass") | flag("pass_attempt") | flag("sack"))
    ] = "pass"
    result.loc[
        result.isna()
        & ~no_play
        & (
            play_type.eq("run")
            | flag("rush_attempt")
            | (
                frame.get("rusher_player_id", pd.Series(index=frame.index, dtype=object)).notna()
                & ~play_type.isin(["kickoff", "extra_point", "no_play", "penalty"])
            )
        )
    ] = "run"
    return result


class EmpiricalDriveDecisionIndex:
    """Situation-conditioned action probabilities using strictly pregame PBP."""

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
        required = {"season", "week", "posteam", "play_type"}
        missing = required - set(raw_pbp.columns)
        if missing:
            raise DriveDecisionError(f"raw_pbp missing columns: {sorted(missing)}")

        frame = _project_pbp(
            raw_pbp, required,
            {"game_id", "down", "down_bucket", "ydstogo", "distance_bucket",
             "yardline_100", "field_bucket"},
        )
        frame["_season"] = _numeric(frame, "season")
        frame["_week"] = _numeric(frame, "week")
        frame = frame.loc[
            (frame["_season"] * 100 + frame["_week"])
            < (target_season * 100 + target_week)
        ].copy()
        if "season_type" in frame:
            frame = frame.loc[
                frame["season_type"].astype("string").str.upper().eq("REG")
            ].copy()
        if frame.empty:
            raise DriveDecisionError("no pregame regular-season play rows remain")
        frame["posteam"] = frame["posteam"].astype("string")
        frame = frame.loc[frame["posteam"].notna()].copy()
        frame["_action"] = _classify(frame)
        frame = frame.loc[frame["_action"].notna()].copy()
        if frame.empty:
            raise DriveDecisionError("no classifiable pregame drive decisions remain")

        down = _numeric(frame, "down")
        if "down_bucket" in frame:
            down = down.fillna(_numeric(frame, "down_bucket"))
        distance = _numeric(frame, "ydstogo")
        if "distance_bucket" in frame:
            frame["_distance"] = frame["distance_bucket"].astype("string")
            missing_distance = frame["_distance"].isna()
            frame.loc[missing_distance, "_distance"] = distance.loc[missing_distance].map(_bucket_distance)
        else:
            frame["_distance"] = distance.map(_bucket_distance)
        field = _numeric(frame, "yardline_100")
        if "field_bucket" in frame:
            frame["_field"] = frame["field_bucket"].astype("string")
            missing_field = frame["_field"].isna()
            frame.loc[missing_field, "_field"] = field.loc[missing_field].map(_bucket_field)
        else:
            frame["_field"] = field.map(_bucket_field)
        frame["_down"] = down.map(_bucket_down)
        frame["_week_key"] = frame["_season"] * 100 + frame["_week"]
        weeks = sorted(int(v) for v in frame["_week_key"].dropna().unique())
        age = {key: len(weeks) - 1 - i for i, key in enumerate(weeks)}
        frame["_age"] = frame["_week_key"].astype(int).map(age).astype(float)
        frame["_weight"] = np.power(recency_decay, frame["_age"])
        self.frame = frame.reset_index(drop=True)
        self.min_sample = min_sample
        self.maps: dict[tuple[str, str], dict[tuple[str, ...], tuple[np.ndarray, np.ndarray, int]]] = {}

        for scope, columns in (
            ("team_situation", ["posteam", "_down", "_distance", "_field"]),
            ("league_situation", ["_down", "_distance", "_field"]),
            ("team_week", ["posteam"]),
            ("league_week", []),
        ):
            for period, part in (
                ("recent", self.frame.loc[self.frame["_age"] < recent_weeks]),
                ("full", self.frame),
            ):
                grouped = part.groupby(columns + ["_action"], dropna=False)["_weight"].agg(["sum", "count"]).reset_index()
                maps = {}
                if columns:
                    for key, group in grouped.groupby(columns, sort=False, dropna=False):
                        if not isinstance(key, tuple):
                            key = (key,)
                        weights = group.groupby("_action")["sum"].sum()
                        counts = group.groupby("_action")["count"].sum()
                        maps[tuple(str(v) for v in key)] = (
                            weights.index.astype(str).to_numpy(),
                            weights.to_numpy(dtype=float),
                            int(counts.sum()),
                        )
                else:
                    weights = grouped.groupby("_action")["sum"].sum()
                    counts = grouped.groupby("_action")["count"].sum()
                    maps[()] = (
                        weights.index.astype(str).to_numpy(),
                        weights.to_numpy(dtype=float),
                        int(counts.sum()),
                    )
                self.maps[(scope, period)] = maps

    def choose(
        self,
        team: str,
        down: int,
        distance: int,
        yardline_100: int,
        rng: np.random.Generator,
    ) -> tuple[str, str, int]:
        situation = (
            str(team),
            _bucket_down(down),
            _bucket_distance(distance),
            _bucket_field(yardline_100),
        )
        league_situation = situation[1:]
        checks = (
            ("team_situation_recent", "team_situation", "recent", situation),
            ("team_week_recent", "team_week", "recent", (str(team),)),
            ("league_situation_recent", "league_situation", "recent", league_situation),
            ("league_week_recent", "league_week", "recent", ()),
            ("team_situation_full", "team_situation", "full", situation),
            ("team_week_full", "team_week", "full", (str(team),)),
            ("league_situation_full", "league_situation", "full", league_situation),
            ("league_week_full", "league_week", "full", ()),
        )
        support = {}
        for label, scope, period, key in checks:
            item = self.maps[(scope, period)].get(key)
            if item is None:
                support[label] = 0
                continue
            actions, weights, count = item
            support[label] = count
            if count >= self.min_sample and weights.sum() > 0:
                action = str(rng.choice(actions, p=weights / weights.sum()))
                return action, label, count
        raise DriveDecisionError(
            f"no decision pool meets min_sample={self.min_sample} for "
            f"{team} at {situation[1:]}; available={support}"
        )
