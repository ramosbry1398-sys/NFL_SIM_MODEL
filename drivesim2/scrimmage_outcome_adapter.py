"""Normalize sampled pass/run PBP rows into shared game-state events.

This adapter resolves ordinary yardage progression and fourth-down failures.
It deliberately refuses interceptions, lost fumbles, safeties, and unattributed
touchdown flags until their return/possession semantics are validated.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from event_transitions import EventResolution
    from game_state import GameState
except ImportError:
    from .event_transitions import EventResolution
    from .game_state import GameState


class ScrimmageOutcomeError(ValueError):
    """Raised when a sampled PBP row cannot be normalized safely."""


def _flag(row: Any, name: str) -> bool:
    value = row.get(name, 0)
    if pd.isna(value):
        return False
    try:
        return int(value) == 1
    except (TypeError, ValueError):
        return False


def _integer(value: Any, name: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ScrimmageOutcomeError(f"{name} must be numeric") from None
    if not np.isfinite(number) or number % 1 != 0:
        raise ScrimmageOutcomeError(f"{name} must be a finite integer")
    return int(number)


def resolve_scrimmage_outcome(
    state: GameState,
    row: Any,
    action: str,
    elapsed_seconds: int,
) -> EventResolution:
    """Convert one sampled pass/run row into a fully normalized transition."""
    if state.game_over:
        raise ScrimmageOutcomeError("cannot resolve a play after game_over")
    if state.seconds_remaining <= 0:
        raise ScrimmageOutcomeError("cannot start a scrimmage play after period expiry")
    if action not in {"pass", "run"}:
        raise ScrimmageOutcomeError("action must be pass or run")
    elapsed = _integer(elapsed_seconds, "elapsed_seconds")
    if elapsed < 0:
        raise ScrimmageOutcomeError("elapsed_seconds cannot be negative")

    interception = _flag(row, "interception")
    fumble_lost = _flag(row, "fumble_lost")
    if interception and fumble_lost:
        raise ScrimmageOutcomeError(
            "compound interception/fumble outcome requires sequence-level resolution"
        )
    if interception:
        raise ScrimmageOutcomeError(
            "interception return spot and final possession require sequence-level resolution"
        )
    if fumble_lost:
        raise ScrimmageOutcomeError(
            "fumble recovery team and return spot require sequence-level resolution"
        )
    if _flag(row, "safety"):
        raise ScrimmageOutcomeError(
            "safety spot and free-kick state require explicit rule resolution"
        )

    if action == "pass":
        if _flag(row, "rush_touchdown"):
            raise ScrimmageOutcomeError("passing play cannot carry a rushing touchdown flag")
        attempt = _flag(row, "pass_attempt")
        sack = _flag(row, "sack")
        completed = attempt and _flag(row, "complete_pass")
        if attempt and sack:
            raise ScrimmageOutcomeError("pass outcome cannot be both an attempt and a sack")
        if not attempt and not sack:
            raise ScrimmageOutcomeError("pass outcome must be an attempt or sack")
        if _flag(row, "pass_touchdown"):
            if not completed:
                raise ScrimmageOutcomeError(
                    "passing touchdown requires a completed pass attempt"
                )
            touchdown = True
        else:
            touchdown = False
    else:
        if _flag(row, "pass_touchdown"):
            raise ScrimmageOutcomeError("rushing play cannot carry a passing touchdown flag")
        if not _flag(row, "rush_attempt") or pd.isna(row.get("rusher_player_id")):
            raise ScrimmageOutcomeError(
                "run outcome lacks an explicitly credited rushing attempt and rusher"
            )
        touchdown = _flag(row, "rush_touchdown")

    if _flag(row, "touchdown") and not touchdown:
        raise ScrimmageOutcomeError(
            "generic touchdown flag lacks explicit offensive pass/rush attribution"
        )

    if elapsed > state.seconds_remaining:
        elapsed = state.seconds_remaining
    period_expired = elapsed >= state.seconds_remaining

    if touchdown:
        return EventResolution(
            event_type="touchdown",
            event_team=state.possession,
            next_possession=state.possession,
            next_yardline_100=85,
            elapsed_seconds=elapsed,
            next_phase="try",
            points_awarded=6,
            scoring_team=state.possession,
        )

    yards = _integer(row.get("yards_gained"), "yards_gained")
    next_spot = state.yardline_100 - yards
    if not 1 <= next_spot <= 100:
        source_identity = {
            key: row.get(key)
            for key in ("season", "week", "game_id", "play_id")
            if row.get(key) is not None and not pd.isna(row.get(key))
        }
        flags = {
            key: _flag(row, key)
            for key in (
                "pass_attempt", "sack", "complete_pass", "rush_attempt",
                "pass_touchdown", "rush_touchdown", "touchdown", "safety",
            )
        }
        raise ScrimmageOutcomeError(
            "play crossed a goal line without an explicitly attributed touchdown "
            "or safety; "
            f"action={action}, possession={state.possession}, "
            f"yardline_100={state.yardline_100}, yards_gained={yards}, "
            f"computed_next_spot={next_spot}, source={source_identity}, flags={flags}"
        )
    next_phase = "period_end" if period_expired else "scrimmage"

    if yards >= state.distance:
        next_down = 1
        next_distance = min(10, next_spot)
    elif state.down == 4:
        return EventResolution(
            event_type="turnover_on_downs",
            event_team=state.possession,
            next_possession=(
                state.away_team if state.possession == state.home_team else state.home_team
            ),
            next_yardline_100=max(1, 100 - next_spot),
            elapsed_seconds=elapsed,
            next_phase=next_phase,
            overtime_opportunity_completed_by=(
                state.possession
                if state.period == 5 and not state.overtime_second_possession_complete
                else None
            ),
        )
    else:
        next_down = state.down + 1
        next_distance = state.distance - yards

    if next_distance > next_spot:
        raise ScrimmageOutcomeError("resolved down-and-distance exceeds remaining field")
    return EventResolution(
        event_type="scrimmage",
        event_team=state.possession,
        next_possession=state.possession,
        next_yardline_100=next_spot,
        elapsed_seconds=elapsed,
        next_phase=next_phase,
        next_down=next_down,
        next_distance=next_distance,
    )
