"""Route shared game-loop phases to empirical scrimmage and try resolvers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from event_transitions import EventResolution
    from game_model_context import EmpiricalGameContext
    from game_state import GameState
    from try_outcome_adapter import resolve_try_outcome
except ImportError:
    from .game_model_context import EmpiricalGameContext
    from .game_state import GameState
    from .event_transitions import EventResolution
    from .try_outcome_adapter import resolve_try_outcome


class EmpiricalPhaseResolverError(RuntimeError):
    """Raised when a game phase has no validated empirical resolver."""


@dataclass(frozen=True)
class TrySampleAudit:
    event_index: int
    try_type: str
    team: str
    decision_source: str
    decision_n: int
    outcome_source: str
    outcome_n: int


@dataclass(frozen=True)
class KickoffSampleAudit:
    event_index: int
    phase: str
    kicking_team: str
    next_possession: str
    outcome_source: str
    outcome_n: int
    rejected_unsupported: int = 0


class EmpiricalPhaseResolver:
    """Composite resolver for validated scrimmage and conversion phases."""

    def __init__(
        self,
        context: EmpiricalGameContext,
        scrimmage_resolver: Any,
        event_sampler: Any,
        kickoff_index: Any | None = None,
    ) -> None:
        self.context = context
        self.scrimmage_resolver = scrimmage_resolver
        self.event_sampler = event_sampler
        self.kickoff_index = kickoff_index
        self.try_audit: list[TrySampleAudit] = []
        self.kickoff_audit: list[KickoffSampleAudit] = []
        self.kickoff_rejections = 0

    def reset(self) -> None:
        """Clear per-game conversion and kickoff audit records."""
        self.try_audit.clear()
        self.kickoff_audit.clear()
        self.kickoff_rejections = 0

    def __call__(
        self,
        state: GameState,
        phase: str,
        rng: np.random.Generator,
        context: EmpiricalGameContext,
    ) -> EventResolution:
        if phase == "scrimmage":
            return self.scrimmage_resolver(state, phase, rng, context)
        if phase in {"kickoff", "free_kick"}:
            is_free_kick = phase == "free_kick"
            if is_free_kick and not state.pending_free_kick:
                raise EmpiricalPhaseResolverError("free_kick phase requires pending_free_kick=True")
            if phase == "kickoff" and state.pending_free_kick:
                raise EmpiricalPhaseResolverError("pending safety free kick must use the free_kick phase")
            if self.kickoff_index is None:
                raise EmpiricalPhaseResolverError(
                    "kickoff phase requires an empirical kickoff transition index"
                )
            # Kickoff source-team labels are ambiguous in the historical pool;
            # force league backoff, but filter to rows with a validated paired
            # continuation before drawing. This preserves the minimum support
            # threshold and avoids rejection sampling from unsupported events.
            supports = getattr(
                self.kickoff_index,
                "supports_free_kick" if is_free_kick else "supports",
                None,
            )
            if not callable(supports):
                method = "supports_free_kick" if is_free_kick else "supports"
                raise EmpiricalPhaseResolverError(
                    f"kickoff transition index must expose {method}(row)"
                )
            try:
                sampled = self.event_sampler.sample(
                    "kickoff", "__DRIVESIM2_LEAGUE__", rng,
                    row_filter=supports,
                )
            except Exception as exc:
                raise EmpiricalPhaseResolverError(
                    f"no sufficiently supported validated kickoff pool: {exc}"
                ) from exc
            rejected = 0
            row = sampled["row"]
            resolution = self.kickoff_index.resolve(
                state, row, event_type="free_kick" if is_free_kick else "kickoff"
            )
            record_return = getattr(
                self.scrimmage_resolver, "record_special_teams_return", None
            )
            if callable(record_return):
                record_return(row, "kickoff", resolution.next_possession)
            self.kickoff_audit.append(KickoffSampleAudit(
                event_index=len(self.kickoff_audit),
                phase=phase,
                kicking_team=state.possession,
                next_possession=resolution.next_possession,
                outcome_source=str(sampled.get("source", "unknown")),
                outcome_n=int(sampled.get("n", 0)),
                rejected_unsupported=rejected,
            ))
            return resolution
        if phase == "try":
            try_type, decision_source, decision_n = context.choose_try(state, rng)
            sampled = self.event_sampler.sample(try_type, state.possession, rng)
            row = sampled.get("row")
            if row is None:
                raise EmpiricalPhaseResolverError(
                    f"empirical {try_type} sample did not contain a result row"
                )
            resolution = resolve_try_outcome(state, row, try_type)
            self.try_audit.append(TrySampleAudit(
                event_index=len(self.try_audit),
                try_type=try_type,
                team=state.possession,
                decision_source=decision_source,
                decision_n=int(decision_n),
                outcome_source=str(sampled.get("source", "unknown")),
                outcome_n=int(sampled.get("n", 0)),
            ))
            return resolution
        raise EmpiricalPhaseResolverError(
            f"no validated empirical resolver for phase {phase!r}"
        )
