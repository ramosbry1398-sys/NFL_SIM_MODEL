"""Minimal seeded full-game runner built on the run/pass/field-goal drive simulator."""
from __future__ import annotations

import random
from dataclasses import dataclass

try:
    from game_state import (
        GameState, advance_period, award_points, complete_overtime_possession, finish_game,
        opponent_of, start_new_drive,
    )
    from drive_simulator import DriveSimulator
except ImportError:
    from .game_state import (
        GameState, advance_period, award_points, complete_overtime_possession, finish_game,
        opponent_of, start_new_drive,
    )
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
            before_home, before_away = state.home_score, state.away_score
            overtime_sudden_death = (
                state.period == 5 and state.overtime_second_possession_complete
            )
            drive = DriveSimulator(seed=self.seed + drive_number).run(state)
            drives += 1
            state = drive.final_state

            for play in drive.plays:
                log.append(
                    f"Q{drive.initial_state.period} {offense} {play.action.upper()} "
                    f"{play.outcome} {play.yards_gained:+d} yd"
                )

            reason = drive.end_reason
            if reason == "punt":
                log.append(f"Q{drive.initial_state.period} {offense} PUNT")
            elif reason == "touchdown":
                log.append(f"Q{drive.initial_state.period} {offense} TOUCHDOWN (+6)")
                # Resolve a simple seeded one-point try after every touchdown.
                # This is intentionally a lightweight conversion model.
                if rng.random() < 0.94:
                    state = award_points(state, offense, 1)
                    log.append(
                        f"Q{drive.initial_state.period} {offense} EXTRA POINT GOOD (+1)"
                    )
                else:
                    log.append(
                        f"Q{drive.initial_state.period} {offense} EXTRA POINT MISSED"
                    )
            elif reason == "field_goal_made":
                log.append(f"Q{drive.initial_state.period} {offense} FIELD GOAL GOOD (+3)")
            elif reason == "field_goal_missed":
                log.append(f"Q{drive.initial_state.period} {offense} FIELD GOAL MISSED")
            elif reason == "turnover":
                log.append(f"Q{drive.initial_state.period} TURNOVER")
            elif reason == "clock_expired":
                log.append(f"Q{drive.initial_state.period} clock expired")
            elif reason == "play_limit":
                log.append(f"Q{drive.initial_state.period} drive play limit")

            if state.period == 5 and reason in {
                "punt", "touchdown", "field_goal_made",
                "field_goal_missed", "turnover",
            }:
                first_possession = state.overtime_first_possession
                if not state.overtime_first_possession_complete:
                    state = complete_overtime_possession(state, offense)
                    if reason == "touchdown" and offense == first_possession:
                        state = finish_game(state)
                        break
                elif not state.overtime_second_possession_complete:
                    state = complete_overtime_possession(state, offense)

                # A lead after the second opportunity ends the game. Once
                # both opportunities are complete, any later score is sudden death.
                if (
                    state.overtime_second_possession_complete
                    and state.home_score != state.away_score
                ) or (
                    overtime_sudden_death
                    and (
                        state.home_score != before_home
                        or state.away_score != before_away
                    )
                ):
                    state = finish_game(state)
                    break

            elif state.period < 5 and reason == "touchdown":
                receiving_team = opponent_of(state, offense)
                state = start_new_drive(state, receiving_team, 75)
                log.append(f"{receiving_team} takes possession")

            if state.seconds_remaining == 0:
                state = advance_period(state)

        if not state.game_over:
            state = finish_game(state)
            log.append("Game stopped at drive limit")

        log.append(
            f"FINAL: {state.home_team} {state.home_score} - "
            f"{state.away_team} {state.away_score}"
        )
        return GameResult(initial, state, tuple(log), drives)
