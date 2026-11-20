"""Build one coherent pregame empirical DriveSim 2 game bundle."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

try:
    from drivesim2_empirical import SimConfig, _EmpiricalOutcomeIndex, _pregame, _regular_season
    from empirical_phase_resolver import EmpiricalPhaseResolver
    from empirical_scrimmage_resolver import EmpiricalScrimmageResolver
    from game_loop import EmpiricalGameLoop, GameSimulationResult
    from game_model_context import EmpiricalGameContext, GameModelConfig
    from special_event_sampler import EmpiricalEventSampler
    from turnover_transition_index import EmpiricalTurnoverTransitionIndex
    from kickoff_transition_index import EmpiricalKickoffTransitionIndex
except ImportError:
    from .drivesim2_empirical import SimConfig, _EmpiricalOutcomeIndex, _pregame, _regular_season
    from .empirical_phase_resolver import EmpiricalPhaseResolver
    from .empirical_scrimmage_resolver import EmpiricalScrimmageResolver
    from .game_loop import EmpiricalGameLoop, GameSimulationResult
    from .game_model_context import EmpiricalGameContext, GameModelConfig
    from .special_event_sampler import EmpiricalEventSampler
    from .turnover_transition_index import EmpiricalTurnoverTransitionIndex
    from .kickoff_transition_index import EmpiricalKickoffTransitionIndex


@dataclass
class EmpiricalGameBundle:
    """All pregame indexes and resolvers for one target matchup cutoff."""

    context: EmpiricalGameContext
    loop: EmpiricalGameLoop
    resolver: EmpiricalPhaseResolver
    scrimmage_resolver: EmpiricalScrimmageResolver
    outcome_index: Any
    turnover_index: EmpiricalTurnoverTransitionIndex
    kickoff_index: EmpiricalKickoffTransitionIndex
    event_sampler: EmpiricalEventSampler

    def run(self, home_team: str, away_team: str, seed: int) -> GameSimulationResult:
        """Run one seeded game until completion or a fail-closed unsupported event."""
        return self.loop.run(home_team, away_team, seed, self.resolver)


def build_empirical_game_bundle(
    raw_pbp: pd.DataFrame,
    player_profiles: pd.DataFrame,
    target_season: int,
    target_week: int,
    sim_config: SimConfig | None = None,
    game_config: GameModelConfig | None = None,
    position_usage: dict[str, dict[str, dict[str, float]]] | None = None,
    simulation_id: int = 0,
    min_event_sample: int = 30,
    game_date: str | None = None,
) -> EmpiricalGameBundle:
    """Build the connected empirical path from pregame source data.

    The builder does not fill missing data or relax support thresholds. The
    resulting resolver supports scrimmage, conversions, and paired ordinary
    turnovers. Punt/field-goal and kickoff/free-kick phases remain explicitly
    unsupported until their source transitions are validated.
    """
    sim_cfg = sim_config or SimConfig()
    game_cfg = game_config or GameModelConfig(
        recent_weeks=sim_cfg.recent_weeks,
        recency_decay=sim_cfg.recency_decay,
    )
    if (
        game_cfg.recent_weeks != sim_cfg.recent_weeks
        or game_cfg.recency_decay != sim_cfg.recency_decay
    ):
        raise ValueError(
            "game_config and sim_config must share recent_weeks and recency_decay"
        )
    if type(min_event_sample) is not int or min_event_sample < 1:
        raise ValueError("min_event_sample must be a positive integer")
    if type(target_season) is not int or type(target_week) is not int:
        raise ValueError("target_season and target_week must be integers")

    context = EmpiricalGameContext(
        raw_pbp, target_season, target_week, game_cfg
    )
    pbp_pre = _regular_season(
        _pregame(raw_pbp, target_season, target_week)
    )
    outcome_index = _EmpiricalOutcomeIndex(pbp_pre, sim_cfg)
    turnover_index = EmpiricalTurnoverTransitionIndex(
        raw_pbp, target_season, target_week, game_date=game_date
    )
    kickoff_index = EmpiricalKickoffTransitionIndex(
        raw_pbp, target_season, target_week, game_date=game_date
    )
    event_sampler = EmpiricalEventSampler(
        raw_pbp,
        target_season,
        target_week,
        recent_weeks=sim_cfg.recent_weeks,
        min_sample=min_event_sample,
        game_date=game_date,
    )
    scrimmage_resolver = EmpiricalScrimmageResolver(
        context,
        outcome_index,
        player_profiles,
        position_usage=position_usage,
        simulation_id=simulation_id,
        receiver_efficiency_shrinkage=sim_cfg.receiver_efficiency_shrinkage,
        turnover_index=turnover_index,
    )
    resolver = EmpiricalPhaseResolver(
        context, scrimmage_resolver, event_sampler,
        kickoff_index=kickoff_index,
    )
    loop = EmpiricalGameLoop(context)
    return EmpiricalGameBundle(
        context=context,
        loop=loop,
        resolver=resolver,
        scrimmage_resolver=scrimmage_resolver,
        outcome_index=outcome_index,
        turnover_index=turnover_index,
        kickoff_index=kickoff_index,
        event_sampler=event_sampler,
    )
