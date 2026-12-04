"""Shared, phase-aware DriveSim 2 game loop.

The loop owns sequencing, phase validation, period advancement, and the event
trace. A supplied resolver owns empirical decision/outcome sampling and must
return a fully normalized EventResolution. This keeps uncertain PBP semantics
out of the state machine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

try:
    from event_transitions import (
        EventResolution, EventTransition, EventTransitionError,
        apply_event_resolution,
    )
    from game_model_context import EmpiricalGameContext
    from game_state import GameState, GameStateError, advance_period, complete_overtime_possession, finish_game, opponent_of, start_overtime_kickoff
except ImportError:
    from .event_transitions import (
        EventResolution, EventTransition, EventTransitionError,
        apply_event_resolution,
    )
    from .game_model_context import EmpiricalGameContext
    from .game_state import GameState, GameStateError, advance_period, complete_overtime_possession, finish_game, opponent_of, start_overtime_kickoff


class GameLoopError(RuntimeError):
    """Raised when a game resolver violates the loop contract."""


EventResolver = Callable[
    [GameState, str, np.random.Generator, EmpiricalGameContext],
    EventResolution,
]


@dataclass(frozen=True)
class GameStep:
    event_index: int
    phase_before: str
    event_type: str
    phase_after: str
    period: int
    seconds_remaining: int
    possession: str
    home_score: int
    away_score: int


@dataclass(frozen=True)
class GameSimulationResult:
    final_state: GameState
    opening_audit: dict[str, int | str]
    trace: tuple[GameStep, ...]


_PHASE_EVENTS = {
    "scrimmage": {
        "scrimmage", "touchdown", "safety", "turnover_on_downs",
        "interception", "fumble_lost", "punt", "field_goal", "penalty",
    },
    "try": {"extra_point", "two_point"},
    "kickoff": {"kickoff"},
    "free_kick": {"free_kick"},
}


class EmpiricalGameLoop:
    def __init__(
        self,
        context: EmpiricalGameContext,
        max_events: int = 400,
    ) -> None:
        if type(max_events) is not int or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self.context = context
        self.max_events = max_events

    def run(
        self,
        home_team: str,
        away_team: str,
        seed: int,
        resolver: EventResolver,
    ) -> GameSimulationResult:
        """Run a complete regulation game or fail explicitly on unresolved rules."""
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        rng = np.random.default_rng(seed)
        state, opening_audit = self.context.initialize_game(
            home_team, away_team, rng
        )
        phase = "scrimmage"
        pending_phase: str | None = None
        trace: list[GameStep] = []
        # Retain the last committed state/trace even if a resolver fails.
        self.last_trace: tuple[GameStep, ...] = ()
        self.last_state: GameState = state
        self.last_phase: str = phase
        self.last_event_index: int = -1

        for event_index in range(self.max_events):
            if phase == "kickoff" and state.period == 4 and state.seconds_remaining == 0:
                if state.home_score != state.away_score:
                    state = finish_game(state)
                    return GameSimulationResult(
                        final_state=state,
                        opening_audit=opening_audit,
                        trace=tuple(trace),
                    )
                state = advance_period(state)
                kicking_team = state.home_team if int(rng.integers(0, 2)) == 0 else state.away_team
                state = start_overtime_kickoff(state, kicking_team)

            if phase == "period_end":
                previous_period = state.period
                state = advance_period(state)
                if state.game_over:
                    return GameSimulationResult(
                        final_state=state,
                        opening_audit=opening_audit,
                        trace=tuple(trace),
                    )
                if previous_period == 4 and state.period == 5:
                    kicking_team = state.home_team if int(rng.integers(0, 2)) == 0 else state.away_team
                    state = start_overtime_kickoff(state, kicking_team)
                    phase = "kickoff"
                else:
                    phase = pending_phase or "scrimmage"
                pending_phase = None
                continue

            if phase == "game_over":
                if not state.game_over:
                    state = finish_game(state)
                return GameSimulationResult(
                    final_state=state,
                    opening_audit=opening_audit,
                    trace=tuple(trace),
                )

            if phase not in _PHASE_EVENTS:
                raise GameLoopError(f"unsupported game phase: {phase!r}")

            self.last_trace = tuple(trace)
            self.last_state = state
            self.last_phase = phase
            self.last_event_index = event_index
            try:
                resolution = resolver(state, phase, rng, self.context)
            except Exception:
                self.last_trace = tuple(trace)
                self.last_state = state
                self.last_phase = phase
                self.last_event_index = event_index
                raise
            if not isinstance(resolution, EventResolution):
                raise GameLoopError("resolver must return an EventResolution")
            if resolution.event_type not in _PHASE_EVENTS[phase]:
                raise GameLoopError(
                    f"event {resolution.event_type!r} is not valid in phase {phase!r}"
                )

            try:
                transition: EventTransition = apply_event_resolution(state, resolution)
            except EventTransitionError:
                self.last_trace = tuple(trace)
                self.last_state = state
                self.last_phase = phase
                self.last_event_index = event_index
                raise
            state = transition.state
            phase_after = transition.next_phase
            if resolution.overtime_possession_completed_by is not None:
                try:
                    state = complete_overtime_possession(
                        state, resolution.overtime_possession_completed_by
                    )
                except GameStateError as exc:
                    raise GameLoopError(
                        f"invalid overtime possession completion: {exc}"
                    ) from exc

            defensive_return_touchdown = (
                resolution.event_type in {
                    "interception", "fumble_lost", "punt", "free_kick"
                }
                and resolution.points_awarded == 6
                and resolution.scoring_team == resolution.next_possession
                and resolution.next_possession != resolution.event_team
            )
            # A kickoff return touchdown by the opening receiving team is
            # a touchdown on its initial overtime opportunity. Under the
            # regular-season OT rule, that score ends the game immediately;
            # do not run a try or a second kickoff.
            overtime_opening_kickoff_return_td = (
                state.period == 5
                and resolution.event_type == "kickoff"
                and resolution.points_awarded == 6
                and resolution.scoring_team == state.overtime_first_possession
                and not state.overtime_first_possession_complete
            )
            if overtime_opening_kickoff_return_td:
                try:
                    state = complete_overtime_possession(
                        state, resolution.scoring_team
                    )
                except GameStateError as exc:
                    raise GameLoopError(
                        f"invalid overtime kickoff-return touchdown completion: {exc}"
                    ) from exc
                state = finish_game(state)
                phase_after = "game_over"
            if (
                state.period == 5
                and defensive_return_touchdown
                and state.overtime_first_possession_complete
                and not state.overtime_second_possession_complete
            ):
                try:
                    state = complete_overtime_possession(
                        state, resolution.scoring_team
                    )
                except GameStateError as exc:
                    raise GameLoopError(
                        f"invalid defensive return-touchdown possession completion: {exc}"
                    ) from exc
                if state.home_score != state.away_score:
                    state = finish_game(state)
                    phase_after = "game_over"

            # Once both initial offensive possessions have ended, a tied game
            # is sudden death. A score that leaves a leader after the second
            # possession ends also ends the game immediately.
            if (
                state.period == 5
                and not state.game_over
                and state.overtime_second_possession_complete
                and state.home_score != state.away_score
                and (
                    resolution.points_awarded > 0
                    or resolution.overtime_possession_completed_by is not None
                )
            ):
                state = finish_game(state)
                phase_after = "game_over"
            if phase_after == "period_end" and state.seconds_remaining != 0:
                raise GameLoopError(
                    "resolver cannot end a period while game clock remains"
                )
            trace.append(GameStep(
                event_index=event_index,
                phase_before=phase,
                event_type=transition.event_type,
                phase_after=phase_after,
                period=state.period,
                seconds_remaining=state.seconds_remaining,
                possession=state.possession,
                home_score=state.home_score,
                away_score=state.away_score,
            ))
            self.last_trace = tuple(trace)
            self.last_state = state
            self.last_phase = phase_after
            self.last_event_index = event_index
            if state.seconds_remaining == 0 and phase_after in {
                "scrimmage", "kickoff", "free_kick"
            }:
                pending_phase = phase_after
                phase_after = "period_end"
                trace[-1] = GameStep(
                    event_index=event_index,
                    phase_before=phase,
                    event_type=transition.event_type,
                    phase_after=phase_after,
                    period=state.period,
                    seconds_remaining=state.seconds_remaining,
                    possession=state.possession,
                    home_score=state.home_score,
                    away_score=state.away_score,
                )
            phase = phase_after
            if state.game_over:
                return GameSimulationResult(
                    final_state=state,
                    opening_audit=opening_audit,
                    trace=tuple(trace),
                )

        raise GameLoopError(
            f"max_events={self.max_events} reached before game_over; "
            f"phase={phase}, period={state.period}, "
            f"seconds_remaining={state.seconds_remaining}"
        )
