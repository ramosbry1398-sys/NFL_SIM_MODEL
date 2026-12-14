"""Small run/pass drive loop for the first runnable DriveSim 2 game layer."""
from __future__ import annotations

import random
from dataclasses import dataclass

try:
    from game_state import GameState, opponent_of, start_new_drive
    from play_executor import PlayExecutor, PlayResult
except ImportError:
    from .game_state import GameState, opponent_of, start_new_drive
    from .play_executor import PlayExecutor, PlayResult


@dataclass(frozen=True)
class DriveResult:
    initial_state: GameState
    final_state: GameState
    plays: tuple[PlayResult, ...]
    end_reason: str


class PlayCaller:
    """Choose a basic run/pass call, punting on fourth-and-long."""

    def __init__(self, seed: int = 1) -> None:
        self.rng = random.Random(seed)

    def choose(self, state: GameState) -> str:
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
                from dataclasses import replace
                clocked = replace(
                    state,
                    seconds_remaining=state.seconds_remaining - elapsed,
                    plays_in_drive=state.plays_in_drive + 1,
                )
                state = start_new_drive(
                    clocked,
                    opponent_of(state, state.possession),
                    next_spot,
                )
                return DriveResult(initial, state, tuple(plays), "punt")

            result = self.executor.resolve(state, action)
            plays.append(result)
            state = result.state

            # The first executor keeps the ball in bounds. Reaching the one-yard
            # line from inside the field is treated as this layer's simple TD.
            if result.yards_gained > 0 and result.state.yardline_100 == 1:
                from dataclasses import replace
                if initial.possession == state.home_team:
                    state = replace(state, home_score=state.home_score + 6)
                else:
                    state = replace(state, away_score=state.away_score + 6)
                return DriveResult(initial, state, tuple(plays), "touchdown")

            if state.possession != initial.possession:
                return DriveResult(initial, state, tuple(plays), "turnover")
            if state.seconds_remaining == 0:
                return DriveResult(initial, state, tuple(plays), "clock_expired")

        return DriveResult(initial, state, tuple(plays), "play_limit")
