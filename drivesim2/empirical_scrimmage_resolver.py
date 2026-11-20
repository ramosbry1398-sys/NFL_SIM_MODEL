"""Bridge empirical situation decisions and player outcome pools to game state."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

try:
    from drivesim2_empirical import _choose_role_player
    from game_model_context import EmpiricalGameContext
    from game_state import GameState
    from scrimmage_outcome_adapter import resolve_scrimmage_outcome
except ImportError:
    from .drivesim2_empirical import _choose_role_player
    from .game_model_context import EmpiricalGameContext
    from .game_state import GameState
    from .scrimmage_outcome_adapter import resolve_scrimmage_outcome


class EmpiricalResolverError(RuntimeError):
    """Raised when the shared loop requests an unsupported resolver phase/action."""


@dataclass(frozen=True)
class ScrimmageSampleAudit:
    event_index: int
    team: str
    opponent: str
    action: str
    player_id: str
    decision_source: str
    decision_n: int
    outcome_source: str
    outcome_n: int
    clock_source: str
    clock_n: int
    elapsed_seconds: int


class EmpiricalScrimmageResolver:
    """Resolve pass/run decisions using the same pregame empirical indexes.

    Special-team actions and non-scrimmage phases deliberately remain separate
    until their field-position and possession semantics are validated.
    """

    def __init__(
        self,
        context: EmpiricalGameContext,
        outcome_index: Any,
        player_profiles: pd.DataFrame,
        position_usage: dict[str, dict[str, dict[str, float]]] | None = None,
    ) -> None:
        required = {"team", "player_id", "position"}
        missing = required - set(player_profiles.columns)
        if missing:
            raise ValueError(f"player_profiles missing columns: {sorted(missing)}")
        self.context = context
        self.outcome_index = outcome_index
        self.player_profiles = player_profiles.copy()
        self.position_usage = position_usage or {}
        self.audit: list[ScrimmageSampleAudit] = []
        self.sampled_rows: list[dict[str, Any]] = []

    def __call__(
        self,
        state: GameState,
        phase: str,
        rng: np.random.Generator,
        context: EmpiricalGameContext,
    ):
        if phase != "scrimmage":
            raise EmpiricalResolverError(
                f"scrimmage resolver cannot handle phase {phase!r}"
            )
        action, decision_source, decision_n = context.choose_decision(state, rng)
        if action not in {"pass", "run"}:
            raise EmpiricalResolverError(
                f"decision selected {action!r}; special-event resolver is not yet integrated"
            )
        team = state.possession
        defense = (
            state.away_team if team == state.home_team else state.home_team
        )
        team_profiles = self.player_profiles.loc[
            self.player_profiles["team"].astype("string").eq(str(team))
        ]
        if team_profiles.empty:
            raise EmpiricalResolverError(f"no pregame player profiles for {team}")
        role = "QB" if action == "pass" else "RB"
        usage_key = "QB" if action == "pass" else "RB"
        player = _choose_role_player(
            team_profiles,
            team,
            role,
            rng,
            self.position_usage.get(str(team), {}).get(usage_key, {}),
        )
        player_id = str(player["player_id"])
        row, outcome_source, outcome_n = self.outcome_index.sample(
            team, defense, action, state.down, state.distance,
            state.yardline_100, player_id, rng,
        )
        elapsed, clock_source, clock_n = context.sample_elapsed(action, rng)
        resolution = resolve_scrimmage_outcome(
            state, row, action, elapsed
        )
        self.sampled_rows.append({
            "team": team,
            "opponent": defense,
            "action": action,
            "player_id": player_id,
            "decision_source": decision_source,
            "decision_n": decision_n,
            "outcome_source": outcome_source,
            "outcome_n": outcome_n,
            "clock_source": clock_source,
            "clock_n": clock_n,
            "row": row.to_dict() if hasattr(row, "to_dict") else dict(row),
        })
        self.audit.append(ScrimmageSampleAudit(
            event_index=len(self.audit),
            team=team,
            opponent=defense,
            action=action,
            player_id=player_id,
            decision_source=decision_source,
            decision_n=int(decision_n),
            outcome_source=outcome_source,
            outcome_n=int(outcome_n),
            clock_source=clock_source,
            clock_n=int(clock_n),
            elapsed_seconds=int(resolution.elapsed_seconds),
        ))
        return resolution
