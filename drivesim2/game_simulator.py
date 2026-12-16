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

    def __init__(
        self,
        seed: int = 1,
        max_drives: int = 200,
        kicker_xp_rates: dict[str, float] | None = None,
        league_xp_rate: float = 0.94,
    ) -> None:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(max_drives) is not int or max_drives < 1:
            raise ValueError("max_drives must be a positive integer")
        if isinstance(league_xp_rate, bool) or not isinstance(league_xp_rate, (int, float)) or not 0 <= league_xp_rate <= 1:
            raise ValueError("league_xp_rate must be a number between 0 and 1")
        rates = dict(kicker_xp_rates or {})
        for team, rate in rates.items():
            if not isinstance(team, str) or not team:
                raise ValueError("kicker_xp_rates keys must be non-empty team strings")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
                raise ValueError(f"kicker XP rate for {team!r} must be between 0 and 1")
        self.seed = seed
        self.max_drives = max_drives
        self.kicker_xp_rates = {team: float(rate) for team, rate in rates.items()}
        self.league_xp_rate = float(league_xp_rate)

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
                # Use the current team's historical kicker rate when supplied;
                # otherwise back off to the pregame league conversion rate.
                kicker_rate = self.kicker_xp_rates.get(
                    offense, self.league_xp_rate
                )
                rate_source = (
                    "KICKER" if offense in self.kicker_xp_rates else "LEAGUE AVG"
                )
                rate_label = f"{kicker_rate:.1%} {rate_source}"
                if rng.random() < kicker_rate:
                    state = award_points(state, offense, 1)
                    log.append(
                        f"Q{drive.initial_state.period} {offense} EXTRA POINT GOOD (+1) [{rate_label}]"
                    )
                else:
                    log.append(
                        f"Q{drive.initial_state.period} {offense} EXTRA POINT MISSED [{rate_label}]"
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
