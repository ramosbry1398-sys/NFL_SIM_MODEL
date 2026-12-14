"""Minimal run/pass play executor for the first runnable simulator layer."""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

try:
    from game_state import (
        GameState, consume_play_clock, opponent_of, start_new_drive,
    )
except ImportError:
    from .game_state import (
        GameState, consume_play_clock, opponent_of, start_new_drive,
    )


@dataclass(frozen=True)
class PlayResult:
    action: str
    outcome: str
    yards_gained: int
    elapsed_seconds: int
    state: GameState


class PlayExecutor:
    """Resolve one run or pass using simple fixed probabilities."""

    def __init__(self, seed: int = 1) -> None:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.rng = random.Random(seed)

    def resolve(
        self,
        state: GameState,
        action: str,
        elapsed_seconds: int | None = None,
    ) -> PlayResult:
        if state.game_over:
            raise ValueError("cannot resolve a play after game_over")
        if action not in {"run", "pass"}:
            raise ValueError("action must be 'run' or 'pass'")

        elapsed = (
            self.rng.randint(24, 38)
            if elapsed_seconds is None
            else elapsed_seconds
        )
        if type(elapsed) is not int or elapsed < 0:
            raise ValueError("elapsed_seconds must be a non-negative integer")

        turnover = False
        if action == "run":
            if self.rng.random() < 0.012:
                outcome = "fumble"
                turnover = True
                yards = max(-5, min(25, round(self.rng.gauss(4.0, 4.5))))
            else:
                outcome = "run"
                yards = max(-5, min(25, round(self.rng.gauss(4.0, 4.5))))
        else:
            roll = self.rng.random()
            if roll < 0.025:
                outcome = "interception"
                turnover = True
                yards = 0
            elif roll < 0.085:
                outcome = "sack"
                yards = -self.rng.randint(1, 10)
            elif roll < 0.425:
                outcome = "incomplete"
                yards = 0
            else:
                outcome = "complete"
                yards = max(1, min(40, round(self.rng.gauss(10.0, 6.0))))

        # Keep this first play layer inside the field; scoring is a later step.
        yards = min(yards, state.yardline_100 - 1)
        clocked, _ = consume_play_clock(state, elapsed)
        new_spot = max(1, min(100, state.yardline_100 - yards))
        moved = replace(
            clocked,
            yardline_100=new_spot,
            distance=max(1, min(state.distance, new_spot)),
            plays_in_drive=state.plays_in_drive + 1,
        )

        if turnover or (state.down == 4 and yards < state.distance):
            updated = start_new_drive(
                moved,
                opponent_of(state, state.possession),
                100 - new_spot,
            )
        elif yards >= state.distance:
            updated = replace(
                moved,
                down=1,
                distance=max(1, min(10, new_spot)),
            )
        else:
            updated = replace(
                moved,
                down=state.down + 1,
                distance=max(1, min(new_spot, state.distance - yards)),
            )

        return PlayResult(
            action=action,
            outcome=outcome,
            yards_gained=yards,
            elapsed_seconds=elapsed,
            state=updated,
        )
