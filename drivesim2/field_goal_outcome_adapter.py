"""Normalize field-goal result rows into shared game-state transitions.

Made kicks are directly resolvable. Missed/blocked kicks require an explicit
next possession and field spot; the adapter never invents a spot from a
possibly ambiguous PBP yardline or kick-distance field.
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


class FieldGoalOutcomeError(ValueError):
    """Raised when a field-goal result lacks safe transition semantics."""


def _flag(row: Any, name: str) -> bool:
    value = row.get(name, 0)
    if value is None or pd.isna(value):
        return False
    try:
        return int(value) == 1
    except (TypeError, ValueError):
        return False


def _result(value: Any) -> str:
    if value is None or pd.isna(value):
        raise FieldGoalOutcomeError("field_goal_result is missing")
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"good", "made", "success", "successful"}:
        return "made"
    if normalized in {"missed", "miss", "no_good", "failed", "failure"}:
        return "missed"
    if normalized in {"blocked", "blocked_kick"}:
        return "blocked"
    raise FieldGoalOutcomeError(f"unsupported field_goal_result: {value!r}")


def resolve_field_goal_outcome(
    state: GameState,
    row: Any,
    elapsed_seconds: int,
    next_possession: str | None = None,
    next_yardline_100: int | None = None,
) -> EventResolution:
    if state.game_over:
        raise FieldGoalOutcomeError("cannot resolve a field goal after game_over")
    if "field_goal_result" not in row:
        raise FieldGoalOutcomeError("field-goal row missing field_goal_result")
    if type(elapsed_seconds) is not int or elapsed_seconds < 0:
        raise FieldGoalOutcomeError("elapsed_seconds must be a nonnegative integer")
    elapsed = min(elapsed_seconds, state.seconds_remaining)
    period_expired = elapsed >= state.seconds_remaining
    result = _result(row["field_goal_result"])
    if _flag(row, "return_touchdown") or _flag(row, "touchdown"):
        raise FieldGoalOutcomeError(
            "field-goal return touchdown requires explicit scoring-team and try resolution"
        )

    if result == "made":
        if next_possession not in (None, state.possession):
            raise FieldGoalOutcomeError("made field goal must retain pending kicker possession")
        if next_yardline_100 not in (None, state.yardline_100):
            raise FieldGoalOutcomeError("made field goal does not accept a new field spot")
        return EventResolution(
            event_type="field_goal",
            event_team=state.possession,
            next_possession=state.possession,
            next_yardline_100=state.yardline_100,
            elapsed_seconds=elapsed,
            next_phase="kickoff",
            points_awarded=3,
            scoring_team=state.possession,
            overtime_opportunity_completed_by=(
                state.possession
                if state.period == 5 and not state.overtime_second_possession_complete
                else None
            ),
        )

    opponent = state.away_team if state.possession == state.home_team else state.home_team
    if next_possession != opponent:
        raise FieldGoalOutcomeError(
            f"{result} field goal requires explicit opponent next_possession"
        )
    if type(next_yardline_100) is not int or not 1 <= next_yardline_100 <= 100:
        raise FieldGoalOutcomeError(
            f"{result} field goal requires explicit next_yardline_100 from 1 to 100"
        )
    return EventResolution(
        event_type="field_goal",
        event_team=state.possession,
        next_possession=opponent,
        next_yardline_100=next_yardline_100,
        elapsed_seconds=elapsed,
        next_phase="period_end" if period_expired else "scrimmage",
        overtime_opportunity_completed_by=(
            state.possession
            if state.period == 5 and not state.overtime_second_possession_complete
            else None
        ),
    )
