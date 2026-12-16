"""Small run/pass/field-goal drive loop for the first runnable simulator layer."""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

try:
    from game_state import (
        GameState, award_points, opponent_of, start_new_drive,
    )
    from play_executor import PlayExecutor, PlayResult
except ImportError:
    from .game_state import (
        GameState, award_points, opponent_of, start_new_drive,
    )
    from .play_executor import PlayExecutor, PlayResult


@dataclass(frozen=True)
class DriveResult:
    initial_state: GameState
    final_state: GameState
    plays: tuple[PlayResult, ...]
    end_reason: str


class PlayCaller:
    """Choose run/pass, punt on fourth-and-long, or attempt a kick in range."""

    def __init__(self, seed: int = 1) -> None:
        self.rng = random.Random(seed)

    def choose(self, state: GameState) -> str:
        if state.down == 4 and state.yardline_100 <= 38:
            return "field_goal"
        if state.down == 4 and state.distance > 2:
            return "punt"
        return "run" if self.rng.random() < 0.48 else "pass"


class DriveSimulator:
    def __init__(
        self,
        seed: int = 1,
        max_plays: int = 20,
        executor: PlayExecutor | None = None,
        caller: PlayCaller | None = None,
    ) -> None:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(max_plays) is not int or max_plays < 1:
            raise ValueError("max_plays must be a positive integer")
        self.rng = random.Random(seed)
        self.max_plays = max_plays
        self.executor = executor or PlayExecutor(seed=seed)
        self.caller = caller or PlayCaller(seed=seed + 1)

    def run(self, state: GameState) -> DriveResult:
        if state.game_over:
            raise ValueError("cannot start a drive after game_over")
        initial = state
        plays: list[PlayResult] = []

        for _ in range(self.max_plays):
            if state.seconds_remaining == 0:
                return DriveResult(initial, state, tuple(plays), "clock_expired")

            action = self.caller.choose(state)
            if action == "punt":
                elapsed = min(6, state.seconds_remaining)
                next_spot = min(99, max(1, 100 - state.yardline_100 + 40))
                clocked = replace(
                    state,
                    seconds_remaining=state.seconds_remaining - elapsed,
                    plays_in_drive=state.plays_in_drive + 1,
                )
                state = start_new_drive(
                    clocked, opponent_of(state, state.possession), next_spot
                )
                return DriveResult(initial, state, tuple(plays), "punt")

            if action == "field_goal":
                elapsed = min(5, state.seconds_remaining)
                clocked = replace(
                    state,
                    seconds_remaining=state.seconds_remaining - elapsed,
                    plays_in_drive=state.plays_in_drive + 1,
                )
                kick_distance = state.yardline_100 + 17
                make_probability = max(
                    0.25, min(0.90, 0.95 - max(0, kick_distance - 30) * 0.02)
                )
                made = self.rng.random() < make_probability
                offense = state.possession
                if made:
                    clocked = award_points(clocked, offense, 3)
                    end_reason = "field_goal_made"
                else:
                    end_reason = "field_goal_missed"
                state = start_new_drive(
                    clocked,
                    opponent_of(clocked, offense),
                    max(1, min(99, 100 - clocked.yardline_100)),
                )
                return DriveResult(initial, state, tuple(plays), end_reason)

            result = self.executor.resolve(state, action)
            plays.append(result)
            state = result.state

            if result.yards_gained > 0 and result.state.yardline_100 == 1:
                state = award_points(state, initial.possession, 6)
                return DriveResult(initial, state, tuple(plays), "touchdown")

            if state.possession != initial.possession:
                return DriveResult(initial, state, tuple(plays), "turnover")
            if state.seconds_remaining == 0:
                return DriveResult(initial, state, tuple(plays), "clock_expired")

        return DriveResult(initial, state, tuple(plays), "play_limit")
