"""Explicit, fail-closed event resolutions for DriveSim 2.

The empirical sampler returns historical source rows, not fully resolved NFL
rule outcomes. This module never converts kick distance, return yards, fumble
recovery yards, or penalty fields into possession/field position by itself.
A caller must provide the next possession, next spot, clock cost, score
attribution, and next event phase.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

try:
    from game_state import (
        GameState, advance_clock, award_points, finish_game,
        opponent_of, start_new_drive,
    )
except ImportError:  # Support package imports from the repository root.
    from .game_state import (
        GameState, advance_clock, award_points, finish_game,
        opponent_of, start_new_drive,
    )

EventType = Literal[
    "scrimmage", "field_goal", "punt", "kickoff", "free_kick", "extra_point", "two_point",
    "interception", "fumble_lost", "turnover_on_downs", "touchdown",
    "safety", "penalty",
]
NextPhase = Literal[
    "scrimmage", "kickoff", "free_kick", "try", "period_end", "game_over"
]

_EVENT_TYPES = {
    "scrimmage", "field_goal", "punt", "kickoff", "free_kick", "extra_point", "two_point",
    "interception", "fumble_lost", "turnover_on_downs", "touchdown",
    "safety", "penalty",
}
_NEXT_PHASES = {
    "scrimmage", "kickoff", "free_kick", "try", "period_end", "game_over"
}
_ALLOWED_POINTS = {
    "scrimmage": {0},
    "field_goal": {0, 3},
    "punt": {0, 6},
    "kickoff": {0, 6},
    "free_kick": {0, 6},
    "extra_point": {0, 1},
    "two_point": {0, 2},
    "interception": {0, 6},
    "fumble_lost": {0, 6},
    "turnover_on_downs": {0},
    "touchdown": {6},
    "safety": {2},
    "penalty": {0, 2},
}


class EventTransitionError(ValueError):
    """Raised when an event resolution is incomplete or contradictory."""


@dataclass(frozen=True)
class EventResolution:
    event_type: EventType
    event_team: str
    next_possession: str
    next_yardline_100: int
    elapsed_seconds: int
    next_phase: NextPhase
    points_awarded: int = 0
    scoring_team: str | None = None
    next_down: int | None = None
    next_distance: int | None = None
    overtime_opportunity_completed_by: str | None = None


@dataclass(frozen=True)
class EventTransition:
    state: GameState
    event_type: str
    next_phase: str
    possession_changed: bool
    points_awarded: int
    scoring_team: str | None


def apply_event_resolution(
    state: GameState,
    resolution: EventResolution,
) -> EventTransition:
    """Apply a fully normalized event result without inferring missing rules.

    next_yardline_100 is expressed from next_possession's perspective. If
    possession changes, a fresh drive is started. If it does not, the caller
    may provide explicit next_down/next_distance (required for a penalty);
    otherwise the existing down and distance are retained.

    next_phase tells the game loop what kind of event must execute next.
    This function does not itself sample that next event.
    """
    if state.game_over:
        raise EventTransitionError("cannot apply an event after game_over")
    if resolution.event_type not in _EVENT_TYPES:
        raise EventTransitionError(f"unsupported event_type: {resolution.event_type!r}")
    if resolution.event_team not in (state.home_team, state.away_team):
        raise EventTransitionError("event_team must belong to this game")
    if resolution.next_possession not in (state.home_team, state.away_team):
        raise EventTransitionError("next_possession must belong to this game")
    if resolution.next_phase not in _NEXT_PHASES:
        raise EventTransitionError(f"unsupported next_phase: {resolution.next_phase!r}")
    if type(resolution.next_yardline_100) is not int or not 1 <= resolution.next_yardline_100 <= 100:
        raise EventTransitionError("next_yardline_100 must be an integer from 1 through 100")
    if type(resolution.elapsed_seconds) is not int or resolution.elapsed_seconds < 0:
        raise EventTransitionError("elapsed_seconds must be a non-negative integer")
    if type(resolution.points_awarded) is not int or resolution.points_awarded not in _ALLOWED_POINTS[resolution.event_type]:
        raise EventTransitionError(
            f"invalid points_awarded for {resolution.event_type}: {resolution.points_awarded}"
        )
    if resolution.points_awarded:
        if resolution.scoring_team not in (state.home_team, state.away_team):
            raise EventTransitionError("scoring_team is required and must belong to this game")
    elif resolution.scoring_team is not None:
        raise EventTransitionError("scoring_team must be None when no points are awarded")

    opportunity_end_events = {
        "field_goal", "punt", "interception", "fumble_lost",
        "turnover_on_downs", "extra_point", "two_point",
    }
    if (
        state.period == 5
        and not state.overtime_second_possession_complete
        and resolution.event_type in opportunity_end_events
        and resolution.overtime_opportunity_completed_by is None
    ):
        raise EventTransitionError(
            "overtime possession-ending event requires explicit opportunity completion metadata"
        )
    if (
        state.period == 5
        and not state.overtime_second_possession_complete
        and resolution.event_type in {"kickoff", "free_kick"}
        and resolution.points_awarded == 6
        and resolution.next_phase == "try"
        and resolution.overtime_opportunity_completed_by is None
    ):
        raise EventTransitionError(
            "overtime kickoff/free-kick return touchdown requires explicit opportunity completion metadata"
        )
    if resolution.overtime_opportunity_completed_by is not None:
        if state.period != 5:
            raise EventTransitionError("overtime opportunity completion is only valid in period 5")
        if resolution.event_type not in opportunity_end_events | {"kickoff", "free_kick"}:
            raise EventTransitionError(
                f"{resolution.event_type} cannot explicitly complete an overtime opportunity"
            )
        if resolution.overtime_opportunity_completed_by not in (state.home_team, state.away_team):
            raise EventTransitionError("overtime opportunity team must belong to this game")
        return_td_opportunity = (
            resolution.event_type in {"kickoff", "free_kick"}
            and resolution.points_awarded == 6
            and resolution.next_phase == "try"
            and resolution.scoring_team == resolution.next_possession
            and resolution.overtime_opportunity_completed_by == resolution.next_possession
        )
        if (
            resolution.overtime_opportunity_completed_by != state.possession
            and not return_td_opportunity
        ):
            raise EventTransitionError(
                "overtime opportunity completion must identify the offense whose opportunity ended"
            )
    if resolution.event_type == "free_kick" and not state.pending_free_kick:
        raise EventTransitionError("free_kick requires a pending safety free kick")
    if resolution.event_type != "free_kick" and state.pending_free_kick:
        raise EventTransitionError("pending safety free kick must be resolved before another event")

    return_td_types = {"interception", "fumble_lost", "punt", "kickoff", "free_kick"}
    if resolution.event_type in return_td_types and resolution.points_awarded == 6:
        if resolution.next_possession == state.possession:
            raise EventTransitionError("return touchdown must transfer possession to the scoring team")
        if resolution.scoring_team != resolution.next_possession:
            raise EventTransitionError("return touchdown scorer must be the team gaining possession")
        if resolution.next_phase != "try":
            raise EventTransitionError("return touchdown must transition to the try phase")
    elif resolution.event_type in return_td_types and resolution.next_phase == "try":
        raise EventTransitionError("try phase after a return requires a six-point return touchdown")

    if resolution.event_type == "penalty":
        if resolution.next_down is None or resolution.next_distance is None:
            raise EventTransitionError(
                "penalty resolution requires explicitly enforced next_down and next_distance"
            )
    if resolution.next_down is not None and (
        type(resolution.next_down) is not int or not 1 <= resolution.next_down <= 4
    ):
        raise EventTransitionError("next_down must be an integer from 1 through 4")
    if resolution.next_distance is not None and (
        type(resolution.next_distance) is not int or not 1 <= resolution.next_distance <= 100
    ):
        raise EventTransitionError("next_distance must be an integer from 1 through 100")
    if (resolution.next_down is None) != (resolution.next_distance is None):
        raise EventTransitionError("next_down and next_distance must be supplied together")
    if resolution.next_distance is not None and resolution.next_distance > resolution.next_yardline_100:
        raise EventTransitionError("next_distance cannot exceed yards to the opponent goal line")

    if resolution.event_type == "scrimmage":
        if resolution.next_possession != state.possession:
            raise EventTransitionError("ordinary scrimmage play must retain possession")
        if resolution.next_phase not in {"scrimmage", "period_end", "game_over"}:
            raise EventTransitionError("ordinary scrimmage play has an invalid next phase")
        if resolution.next_down is None or resolution.next_distance is None:
            raise EventTransitionError(
                "ordinary scrimmage play requires explicit next down and distance"
            )

    # These terminal scrimmage results have fixed, explicit next phases and
    # possession relationships. Yardline and clock remain caller-resolved.
    if resolution.event_type == "touchdown":
        if resolution.points_awarded != 6 or resolution.scoring_team != state.possession:
            raise EventTransitionError("offensive touchdown must award 6 points to current possession")
        if resolution.next_possession != state.possession or resolution.next_phase != "try":
            raise EventTransitionError("touchdown must retain possession for the try phase")
    elif resolution.event_type == "safety":
        expected_scorer = opponent_of(state, state.possession)
        if resolution.points_awarded != 2 or resolution.scoring_team != expected_scorer:
            raise EventTransitionError("safety must award 2 points to the opponent of current possession")
        overtime_safety_ends_game = (
            state.period == 5
            and state.overtime_first_possession is not None
            and (
                (
                    not state.overtime_first_possession_complete
                    and state.possession == state.overtime_first_possession
                    and resolution.scoring_team == opponent_of(state, state.overtime_first_possession)
                )
                or (
                    state.overtime_first_possession_complete
                    and not state.overtime_second_possession_complete
                    and state.possession == opponent_of(state, state.overtime_first_possession)
                )
                or state.overtime_second_possession_complete
            )
        )
        expected_phase = "game_over" if overtime_safety_ends_game else "free_kick"
        if resolution.next_possession != state.possession or resolution.next_phase != expected_phase:
            raise EventTransitionError(
                "safety must lead to the pending free kick, except a safety by the kicking team "
                "on the receiving team's initial overtime possession, which ends the game"
            )
    elif resolution.event_type == "turnover_on_downs":
        if resolution.next_possession != opponent_of(state, state.possession):
            raise EventTransitionError("turnover on downs must transfer possession to the opponent")
        if resolution.next_phase not in {"scrimmage", "period_end", "game_over"}:
            raise EventTransitionError(
                "turnover on downs must transition to scrimmage or a terminal period phase"
            )

    if resolution.next_phase == "free_kick" and resolution.event_type != "safety":
        raise EventTransitionError("free_kick phase is only valid after a safety")
    if resolution.next_phase == "try" and resolution.event_type not in {
        "touchdown", "interception", "fumble_lost", "punt", "kickoff", "free_kick"
    }:
        raise EventTransitionError("try phase requires a touchdown or return-touchdown event")

    # Penalty rows are conditioned on penalty_team, which may be either side.
    if resolution.event_type != "penalty" and resolution.event_team != state.possession:
        raise EventTransitionError(
            "event_team must match current possession for this event type"
        )

    updated = advance_clock(state, resolution.elapsed_seconds)
    if resolution.event_type == "safety" and resolution.next_phase != "game_over":
        updated = replace(updated, pending_free_kick=True)
    elif resolution.event_type == "free_kick":
        updated = replace(updated, pending_free_kick=False)
    if resolution.points_awarded:
        updated = award_points(updated, resolution.scoring_team, resolution.points_awarded)

    if resolution.event_type in {
        "scrimmage", "field_goal", "punt", "touchdown", "safety",
        "interception", "fumble_lost", "turnover_on_downs",
    }:
        updated = replace(updated, plays_in_drive=updated.plays_in_drive + 1)

    changed = resolution.next_possession != state.possession
    if changed:
        if resolution.next_down is not None and (
            resolution.next_down != 1
            or resolution.next_distance != min(10, resolution.next_yardline_100)
        ):
            raise EventTransitionError(
                "a possession change starts a new first-down series; do not override down/distance"
            )
        updated = start_new_drive(
            updated,
            resolution.next_possession,
            resolution.next_yardline_100,
        )
    else:
        distance = (
            resolution.next_distance
            if resolution.next_distance is not None
            else updated.distance
        )
        down = resolution.next_down if resolution.next_down is not None else updated.down
        if distance > resolution.next_yardline_100:
            raise EventTransitionError("resolved distance exceeds remaining field")
        updated = replace(
            updated,
            yardline_100=resolution.next_yardline_100,
            down=down,
            distance=distance,
        )

    if resolution.next_phase == "game_over":
        updated = finish_game(updated)

    return EventTransition(
        state=updated,
        event_type=resolution.event_type,
        next_phase=resolution.next_phase,
        possession_changed=changed,
        points_awarded=resolution.points_awarded,
        scoring_team=resolution.scoring_team,
    )


def require_opponent_possession(state: GameState, team: str) -> str:
    """Return the opponent of team, validating team membership."""
    return opponent_of(state, team)
