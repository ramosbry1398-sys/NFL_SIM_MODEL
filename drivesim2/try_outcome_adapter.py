"""Normalize extra-point and two-point result rows into game transitions."""
from __future__ import annotations

from typing import Any

try:
    from event_transitions import EventResolution
    from game_state import GameState
except ImportError:
    from .event_transitions import EventResolution
    from .game_state import GameState


class TryOutcomeError(ValueError):
    """Raised when a sampled try result cannot be interpreted safely."""


def _success(value: Any, try_type: str) -> bool:
    if value is None:
        raise TryOutcomeError(f"{try_type} result is missing")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value in (0, 1):
            return bool(value)
        raise TryOutcomeError(f"unsupported numeric {try_type} result: {value}")
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    successes = {"good", "made", "success", "successful", "converted"}
    failures = {
        "missed", "miss", "blocked", "no_good", "failed", "failure",
        "not_converted", "unsuccessful",
    }
    if normalized in successes:
        return True
    if normalized in failures:
        return False
    raise TryOutcomeError(f"unsupported {try_type} result: {value!r}")


def resolve_try_outcome(
    state: GameState,
    row: Any,
    try_type: str,
) -> EventResolution:
    """Resolve a conversion; the game clock does not run during a try."""
    if state.game_over:
        raise TryOutcomeError("cannot resolve a try after game_over")
    if try_type == "extra_point":
        result_column = "extra_point_result"
        points = 1
    elif try_type == "two_point":
        result_column = "two_point_conv_result"
        points = 2
    else:
        raise TryOutcomeError("try_type must be extra_point or two_point")
    if result_column not in row:
        raise TryOutcomeError(f"try row missing {result_column}")
    made = _success(row[result_column], try_type)
    awarded = points if made else 0
    return EventResolution(
        event_type=try_type,
        event_team=state.possession,
        next_possession=state.possession,
        next_yardline_100=state.yardline_100,
        elapsed_seconds=0,
        next_phase="kickoff",
        points_awarded=awarded,
        scoring_team=state.possession if awarded else None,
        overtime_opportunity_completed_by=(
            state.possession
            if state.period == 5 and not state.overtime_second_possession_complete
            else None
        ),
    )
