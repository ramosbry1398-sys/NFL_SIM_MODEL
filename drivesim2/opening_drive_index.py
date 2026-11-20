"""Empirical opening-drive initialization for DriveSim 2.

Samples the first live scrimmage row from strictly pregame historical games.
This jointly estimates which side receives the first offensive possession and
the offense-relative field position after the opening kickoff. It avoids
interpreting ambiguous kickoff team-label fields.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from drive_decision_index import _classify, _project_pbp
    from game_state import GameState
except ImportError:
    from .drive_decision_index import _classify, _project_pbp
    from .game_state import GameState


class OpeningDriveError(RuntimeError):
    """Raised when historical opening-drive support is insufficient."""


class EmpiricalOpeningDriveIndex:
    def __init__(
        self,
        raw_pbp: pd.DataFrame,
        target_season: int,
        target_week: int,
        recent_weeks: int = 8,
        min_sample: int = 30,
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
            "season", "week", "game_id", "play_id", "posteam",
            "home_team", "away_team", "yardline_100", "play_type",
        }
        missing = required - set(raw_pbp.columns)
        if missing:
            raise OpeningDriveError(f"raw_pbp missing opening-drive columns: {sorted(missing)}")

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
            raise OpeningDriveError("no pregame regular-season play rows remain after cutoff")

        frame["_action"] = _classify(frame)
        frame = frame.loc[frame["_action"].isin(["pass", "run"])].copy()
        frame["_play_id"] = pd.to_numeric(frame["play_id"], errors="coerce")
        frame["_yardline"] = pd.to_numeric(frame["yardline_100"], errors="coerce")
        frame["posteam"] = frame["posteam"].astype("string")
        frame["home_team"] = frame["home_team"].astype("string")
        frame["away_team"] = frame["away_team"].astype("string")
        frame = frame.dropna(
            subset=["game_id", "_play_id", "_yardline", "posteam", "home_team", "away_team"]
        ).copy()
        frame = frame.loc[frame["_yardline"].between(1, 100)].copy()
        frame = frame.loc[
            frame["posteam"].eq(frame["home_team"])
            | frame["posteam"].eq(frame["away_team"])
        ].copy()
        if frame.empty:
            raise OpeningDriveError("no valid pregame opening scrimmage rows remain")

        frame = frame.sort_values(
            ["game_id", "_play_id"], kind="stable"
        ).drop_duplicates("game_id", keep="first").copy()
        frame["_role"] = np.where(
            frame["posteam"].eq(frame["home_team"]), "home", "away"
        )
        week_key = frame["_season"] * 100 + frame["_week"]
        weeks = sorted(int(v) for v in week_key.dropna().unique())
        age_map = {key: len(weeks) - 1 - i for i, key in enumerate(weeks)}
        frame["_age"] = week_key.astype(int).map(age_map).astype(float)
        frame["_weight"] = np.power(recency_decay, frame["_age"])
        self.frame = frame.reset_index(drop=True)
        self.min_sample = min_sample
        self.recent_weeks = recent_weeks

    def sample(
        self,
        home_team: str,
        away_team: str,
        rng: np.random.Generator,
    ) -> tuple[str, int, str, int]:
        if not home_team or not away_team or home_team == away_team:
            raise ValueError("home_team and away_team must be distinct non-empty values")
        recent = self.frame.loc[self.frame["_age"] < self.recent_weeks]
        if len(recent) >= self.min_sample:
            pool, source = recent, "recent_opening_drive"
        elif len(self.frame) >= self.min_sample:
            pool, source = self.frame, "full_opening_drive"
        else:
            raise OpeningDriveError(
                f"opening-drive sample below min_sample={self.min_sample}; "
                f"recent={len(recent)}, full={len(self.frame)}"
            )
        weights = pool["_weight"].to_numpy(dtype=float)
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            raise OpeningDriveError("opening-drive sample has zero or invalid weights")
        selected = pool.iloc[int(rng.choice(len(pool), p=weights / weights.sum()))]
        possession = home_team if selected["_role"] == "home" else away_team
        return possession, int(selected["_yardline"]), source, int(len(pool))

    def initialize_state(
        self,
        home_team: str,
        away_team: str,
        rng: np.random.Generator,
    ) -> tuple[GameState, dict[str, int | str]]:
        possession, yardline, source, n = self.sample(home_team, away_team, rng)
        state = GameState(
            home_team=home_team,
            away_team=away_team,
            possession=possession,
            down=1,
            distance=min(10, yardline),
            yardline_100=yardline,
        )
        audit: dict[str, int | str] = {
            "opening_possession": possession,
            "opening_yardline_100": yardline,
            "opening_source": source,
            "opening_sample_n": n,
        }
        return state, audit
