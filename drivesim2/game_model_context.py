"""Shared pregame model context for a coupled DriveSim 2 game loop.

This binds opening-drive initialization, situation-conditioned decisions, and
empirical play-cycle clock sampling to one target-game cutoff and one set of
regular-season/recency rules. Outcome sampling and normalized state resolution
are deliberately separate dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from drive_decision_index import EmpiricalDriveDecisionIndex
    from empirical_clock import EmpiricalPlayClock
    from opening_drive_index import EmpiricalOpeningDriveIndex
    from try_decision_index import EmpiricalTryDecisionIndex
    from game_state import GameState
except ImportError:
    from .drive_decision_index import EmpiricalDriveDecisionIndex
    from .empirical_clock import EmpiricalPlayClock
    from .opening_drive_index import EmpiricalOpeningDriveIndex
    from .try_decision_index import EmpiricalTryDecisionIndex
    from .game_state import GameState


@dataclass(frozen=True)
class GameModelConfig:
    recent_weeks: int = 8
    recency_decay: float = 0.88
    min_opening_sample: int = 30
    min_decision_sample: int = 20
    min_clock_sample: int = 20
    min_try_sample: int = 20
    max_elapsed_seconds: int = 900

    def __post_init__(self) -> None:
        for name in (
            "recent_weeks", "min_opening_sample", "min_decision_sample",
            "min_clock_sample", "min_try_sample",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.recency_decay, bool)
            or not np.isfinite(self.recency_decay)
            or not 0 < self.recency_decay <= 1
        ):
            raise ValueError("recency_decay must be finite and in (0, 1]")
        if (
            type(self.max_elapsed_seconds) is not int
            or not 1 <= self.max_elapsed_seconds <= 900
        ):
            raise ValueError("max_elapsed_seconds must be an integer from 1 through 900")


class EmpiricalGameContext:
    """One matchup's shared pregame initialization, decision, and clock indexes."""

    def __init__(
        self,
        raw_pbp: pd.DataFrame,
        target_season: int,
        target_week: int,
        config: GameModelConfig | None = None,
    ) -> None:
        if type(target_season) is not int or type(target_week) is not int:
            raise ValueError("target_season and target_week must be integers")
        self.target_season = target_season
        self.target_week = target_week
        self.config = config or GameModelConfig()
        self.opening = EmpiricalOpeningDriveIndex(
            raw_pbp,
            target_season,
            target_week,
            recent_weeks=self.config.recent_weeks,
            min_sample=self.config.min_opening_sample,
            recency_decay=self.config.recency_decay,
        )
        self.decisions = EmpiricalDriveDecisionIndex(
            raw_pbp,
            target_season,
            target_week,
            recent_weeks=self.config.recent_weeks,
            min_sample=self.config.min_decision_sample,
            recency_decay=self.config.recency_decay,
        )
        self.tries = EmpiricalTryDecisionIndex(
            raw_pbp,
            target_season,
            target_week,
            recent_weeks=self.config.recent_weeks,
            min_sample=self.config.min_try_sample,
            recency_decay=self.config.recency_decay,
        )
        self.clock = EmpiricalPlayClock(
            raw_pbp,
            target_season,
            target_week,
            recent_weeks=self.config.recent_weeks,
            min_sample=self.config.min_clock_sample,
            recency_decay=self.config.recency_decay,
            max_elapsed_seconds=self.config.max_elapsed_seconds,
        )

    def initialize_game(
        self,
        home_team: str,
        away_team: str,
        rng: np.random.Generator,
    ) -> tuple[GameState, dict[str, int | str]]:
        """Sample opening offense and field spot, then construct shared state."""
        return self.opening.initialize_state(home_team, away_team, rng)

    def choose_decision(
        self,
        state: GameState,
        rng: np.random.Generator,
    ) -> tuple[str, str, int]:
        """Choose pass/run/punt/field-goal from the current shared situation."""
        return self.decisions.choose(
            state.possession,
            state.down,
            state.distance,
            state.yardline_100,
            rng,
        )

    def choose_try(
        self,
        state: GameState,
        rng: np.random.Generator,
    ) -> tuple[str, str, int]:
        """Choose extra-point versus two-point attempt for the current offense."""
        return self.tries.choose(state.possession, state.period, rng)

    def sample_elapsed(
        self,
        action: str,
        rng: np.random.Generator,
    ) -> tuple[int, str, int]:
        """Sample time to the next live scrimmage start for the selected action."""
        return self.clock.sample(action, rng)
