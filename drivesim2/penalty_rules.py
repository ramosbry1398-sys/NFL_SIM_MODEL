"""Fail-closed penalty event normalization for DriveSim 2.

Resolves only enforcement facts explicitly carried by a sampled nflverse row.
It does not infer accept/decline or offsetting decisions from penalty yards.
"""
from __future__ import annotations

from typing import Any
import pandas as pd

try:
    from event_transitions import EventResolution
    from game_state import GameState
except ImportError:
    from .event_transitions import EventResolution
    from .game_state import GameState


class PenaltyResolutionError(ValueError):
    """Raised when a penalty row lacks enough explicit enforcement data."""


def _flag(row: Any, name: str) -> bool:
    value = row.get(name)
    if value is None or pd.isna(value):
        return False
    if value in (True, 1, 1.0, "1", "Y", "y", "true", "True"):
        return True
    if value in (False, 0, 0.0, "0", "N", "n", "false", "False"):
        return False
    raise PenaltyResolutionError(f"{name} must be boolean-like, got {value!r}")


def _integer(row: Any, name: str) -> int:
    value = row.get(name)
    if value is None or pd.isna(value):
        raise PenaltyResolutionError(f"{name} is required for penalty enforcement")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise PenaltyResolutionError(f"{name} must be numeric") from None
    if not number.is_integer() or number < 0:
        raise PenaltyResolutionError(f"{name} must be a non-negative integer")
    return int(number)


def resolve_penalty(state: GameState, row: Any, elapsed_seconds: int) -> EventResolution:
    """Normalize an explicitly resolved penalty sample into an EventResolution.

    The sampled enforcement flags are used as recorded outcomes. This is not a
    counterfactual rules engine: historical PBP cannot tell us what officials
    would decide in a different simulated play context.
    """
    if type(elapsed_seconds) is not int or elapsed_seconds < 0:
        raise PenaltyResolutionError("elapsed_seconds must be a non-negative integer")
    team = row.get("penalty_team")
    if team not in (state.home_team, state.away_team):
        raise PenaltyResolutionError("penalty_team must identify a team in this game")

    declined = _flag(row, "penalty_declined")
    offsetting = _flag(row, "penalty_offsetting")
    no_play = _flag(row, "penalty_no_play")
    first_down = _flag(row, "penalty_first_down")
    if declined and offsetting:
        raise PenaltyResolutionError("penalty cannot be both declined and offsetting")
    if offsetting and first_down:
        raise PenaltyResolutionError("offsetting penalties cannot award a first down")

    if declined or offsetting:
        next_yardline = state.yardline_100
        next_down, next_distance = state.down, state.distance
    else:
        yards = _integer(row, "penalty_yards")
        if yards <= 0:
            raise PenaltyResolutionError("accepted penalty must have positive penalty_yards")
        if team == state.possession:
            # Offensive enforcement moves toward the offense's own goal.
            room = 100 - state.yardline_100
            if room <= 0:
                raise PenaltyResolutionError(
                    "offensive penalty at the goal line may result in a safety"
                )
            enforced = min(yards, max(1, room // 2))
            if state.yardline_100 + enforced >= 100:
                raise PenaltyResolutionError(
                    "offensive penalty enforcement may result in a safety"
                )
            next_yardline = state.yardline_100 + enforced
        else:
            # Defensive enforcement moves toward the opponent's goal.
            room = state.yardline_100
            if room <= 1:
                raise PenaltyResolutionError(
                    "defensive penalty at the goal line requires fractional-yard enforcement"
                )
            enforced = min(yards, room // 2)
            if enforced < 1 or state.yardline_100 - enforced < 1:
                raise PenaltyResolutionError(
                    "defensive penalty enforcement reaches the goal line"
                )
            next_yardline = state.yardline_100 - enforced
        if first_down:
            next_down, next_distance = 1, min(10, next_yardline)
        else:
            next_down = state.down
            next_distance = min(state.distance, next_yardline)

    return EventResolution(
        event_type="penalty",
        event_team=str(team),
        next_possession=state.possession,
        next_yardline_100=int(next_yardline),
        elapsed_seconds=elapsed_seconds,
        next_phase="scrimmage",
        next_down=int(next_down),
        next_distance=int(next_distance),
    )
