"""Minimal seeded full-game runner built on the run/pass drive simulator."""
from __future__ import annotations

import random
from dataclasses import dataclass

try:
    from game_state import GameState, advance_period, finish_game, opponent_of, start_new_drive
    from drive_simulator import DriveSimulator
except ImportError:
    from .game_state import GameState, advance_period, finish_game, opponent_of, start_new_drive
    from .drive_simulator import DriveSimulator


@dataclass(frozen=True)
class GameResult:
    initial_state: GameState
    final_state: GameState
    play_by_play: tuple[str, ...]
    drives: int

    @property
    def home_score(self) -> int:
        return self.final_state.home_score

    @property
    def away_score(self) -> int:
        return self.final_state.away_score


class GameSimulator:
    """Run a complete seeded game using the simple DriveSim 2 play layer."""

    def __init__(self, seed: int = 1, max_drives: int = 200) -> None:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(max_drives) is not int or max_drives < 1:
            raise ValueError("max_drives must be a positive integer")
        self.seed = seed
        self.max_drives = max_drives

    def run(
        self,
        home_team: str,
        away_team: str,
        opening_possession: str | None = None,
    ) -> GameResult:
        rng = random.Random(self.seed)
        if opening_possession is None:
            opening_possession = home_team if rng.random() < 0.5 else away_team
        state = GameState(
            home_team=home_team,
            away_team=away_team,
            possession=opening_possession,
            period=1,
            seconds_remaining=900,
            yardline_100=75,
        )
        initial = state
        log: list[str] = []
        drives = 0

        while not state.game_over and drives < self.max_drives:
            if state.seconds_remaining == 0:
                state = advance_period(state)
                if state.game_over:
                    break
                log.append(f"End of period {state.period - 1}")
                continue

            drive_number = drives + 1
            offense = state.possession
            before_home = state.home_score
            before_away = state.away_score
            drive = DriveSimulator(seed=self.seed + drive_number).run(state)
            drives += 1
            state = drive.final_state

            for play in drive.plays:
                log.append(
                    f"Q{state.period} {offense} {play.action.upper()} "
                    f"{play.outcome} {play.yards_gained:+d} yd"
                )

            if drive.end_reason == "punt":
                log.append(f"Q{state.period} {offense} PUNT")
            elif drive.end_reason == "touchdown":
                scoring_team = offense
                log.append(f"Q{state.period} {scoring_team} TOUCHDOWN (+6)")
                if state.period == 5:
                    state = finish_game(state)
                    break
                receiving_team = opponent_of(state, scoring_team)
                state = start_new_drive(state, receiving_team, 75)
                log.append(f"{receiving_team} takes possession")
            elif drive.end_reason == "turnover":
                log.append(f"Q{state.period} TURNOVER")
            elif drive.end_reason == "clock_expired":
                log.append(f"Q{state.period} clock expired")
            elif drive.end_reason == "play_limit":
                log.append(f"Q{state.period} drive play limit")

            # A score during overtime ends this simplified overtime game.
            if state.period == 5 and (
                state.home_score != before_home or state.away_score != before_away
            ):
                state = finish_game(state)
                break

            if state.seconds_remaining == 0:
                state = advance_period(state)

        if not state.game_over:
            # Safety stop for a pathological run; do not return a live game.
            state = finish_game(state)
            log.append("Game stopped at drive limit")

        log.append(
            f"FINAL: {state.home_team} {state.home_score} - "
            f"{state.away_team} {state.away_score}"
        )
        return GameResult(initial, state, tuple(log), drives)
