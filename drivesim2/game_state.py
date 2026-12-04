"""Pure shared game-state primitives for DriveSim 2.

This module deliberately does not sample events or infer NFL event semantics.
Callers must supply elapsed clock time and the post-event possession spot.
All yardline values are from the current offense's perspective:
100 = its own goal line; 0 = opponent goal line.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


class GameStateError(ValueError):
    """Raised when a proposed game-state transition is invalid."""


@dataclass(frozen=True)
class GameState:
    home_team: str
    away_team: str
    possession: str
    period: int = 1
    seconds_remaining: int = 900
    home_score: int = 0
    away_score: int = 0
    down: int = 1
    distance: int = 10
    yardline_100: int = 75
    drive_id: int = 1
    plays_in_drive: int = 0
    game_over: bool = False
    overtime_first_possession: str | None = None
    overtime_first_possession_complete: bool = False
    overtime_second_possession_complete: bool = False
    pending_free_kick: bool = False

    def __post_init__(self) -> None:
        integer_fields = (
            "period", "seconds_remaining", "home_score", "away_score",
            "down", "distance", "yardline_100", "drive_id", "plays_in_drive",
        )
        for field_name in integer_fields:
            if type(getattr(self, field_name)) is not int:
                raise GameStateError(f"{field_name} must be an integer")
        if type(self.game_over) is not bool:
            raise GameStateError("game_over must be a boolean")
        if type(self.pending_free_kick) is not bool:
            raise GameStateError("pending_free_kick must be a boolean")
        if type(self.overtime_first_possession_complete) is not bool or type(self.overtime_second_possession_complete) is not bool:
            raise GameStateError("overtime possession completion flags must be booleans")
        if self.overtime_first_possession is not None and self.overtime_first_possession not in (self.home_team, self.away_team):
            raise GameStateError("overtime_first_possession must be a game team or None")
        if not isinstance(self.home_team, str) or not isinstance(self.away_team, str):
            raise GameStateError("home_team and away_team must be strings")
        if not isinstance(self.possession, str):
            raise GameStateError("possession must be a string")
        if not self.home_team or not self.away_team or self.home_team == self.away_team:
            raise GameStateError("home_team and away_team must be distinct non-empty values")
        if self.possession not in (self.home_team, self.away_team):
            raise GameStateError("possession must be one of the two game teams")
        if not 1 <= self.period <= 5:
            raise GameStateError("period must be between regulation periods 1 through 4 and overtime period 5")
        period_limit = 600 if self.period == 5 else 900
        if not 0 <= self.seconds_remaining <= period_limit:
            raise GameStateError(f"seconds_remaining must be between 0 and {period_limit} for period {self.period}")
        if self.period < 5 and (self.overtime_first_possession is not None or self.overtime_first_possession_complete or self.overtime_second_possession_complete):
            raise GameStateError("overtime possession metadata is only valid in period 5")
        if self.overtime_second_possession_complete and not self.overtime_first_possession_complete:
            raise GameStateError("second overtime possession cannot complete before the first")
        if self.home_score < 0 or self.away_score < 0:
            raise GameStateError("scores cannot be negative")
        if not 1 <= self.down <= 4:
            raise GameStateError("down must be between 1 and 4")
        if not 1 <= self.distance <= 100:
            raise GameStateError("distance must be between 1 and 100")
        if not 1 <= self.yardline_100 <= 100:
            raise GameStateError("yardline_100 must be between 1 and 100")
        if self.distance > self.yardline_100:
            raise GameStateError("distance cannot exceed yards remaining to the opponent goal line")
        if self.drive_id < 1 or self.plays_in_drive < 0:
            raise GameStateError("drive_id must be positive and plays_in_drive non-negative")


def opponent_of(state: GameState, team: str) -> str:
    if team == state.home_team:
        return state.away_team
    if team == state.away_team:
        return state.home_team
    raise GameStateError(f"team {team!r} is not part of this game")


def advance_clock(state: GameState, elapsed_seconds: int) -> GameState:
    """Consume explicitly supplied elapsed time; period-boundary rules are separate."""
    if state.game_over:
        raise GameStateError("cannot advance the clock after game_over")
    if type(elapsed_seconds) is not int or elapsed_seconds < 0:
        raise GameStateError("elapsed_seconds must be a non-negative integer")
    if elapsed_seconds > state.seconds_remaining:
        raise GameStateError("clock transition cannot cross a period boundary")
    return replace(state, seconds_remaining=state.seconds_remaining - elapsed_seconds)


def consume_play_clock(
    state: GameState,
    elapsed_seconds: int,
) -> tuple[GameState, bool]:
    """Consume a sampled play-cycle duration, saturating at period expiry.

    Unlike advance_clock, this models a live play whose completion can occur
    after the displayed clock reaches zero. The caller must still apply the
    play result before advancing the period or ending regulation.
    """
    if state.game_over:
        raise GameStateError("cannot consume play clock after game_over")
    if state.seconds_remaining == 0:
        raise GameStateError("cannot start a play after the period clock has expired")
    if type(elapsed_seconds) is not int or elapsed_seconds < 0:
        raise GameStateError("elapsed_seconds must be a non-negative integer")
    expired = elapsed_seconds >= state.seconds_remaining
    remaining = max(0, state.seconds_remaining - elapsed_seconds)
    return replace(state, seconds_remaining=remaining), expired


def advance_ball(state: GameState, yards_gained: int) -> GameState:
    """Move the ball without resolving downs, scoring, penalties, or possession."""
    if type(yards_gained) is not int:
        raise GameStateError("yards_gained must be an integer")
    new_spot = state.yardline_100 - yards_gained
    if not 1 <= new_spot <= 100:
        raise GameStateError(
            "ball movement reached or crossed a goal line; resolve the scoring/safety event explicitly"
        )
    return replace(state, yardline_100=new_spot)


def start_new_drive(
    state: GameState,
    new_possession: str,
    yardline_100: int,
) -> GameState:
    """Start a drive with an explicit offense and its own-perspective spot."""
    if new_possession not in (state.home_team, state.away_team):
        raise GameStateError("new_possession must be one of the two game teams")
    if not 1 <= yardline_100 <= 100:
        raise GameStateError("new-drive yardline_100 must be between 1 and 100")
    return replace(
        state,
        possession=new_possession,
        down=1,
        distance=max(1, min(10, yardline_100)),
        yardline_100=yardline_100,
        drive_id=state.drive_id + 1,
        plays_in_drive=0,
    )


def record_scrimmage_play(
    state: GameState,
    yards_gained: int,
    elapsed_seconds: int,
) -> GameState:
    """Apply a non-scoring, non-turnover scrimmage play and down progression.

    A first down is earned when the ball reaches the line to gain. A failed
    fourth down changes possession at the mirrored spot. Interceptions,
    fumbles, touchdowns, safeties, and penalties require their own explicit
    event transitions and are intentionally not inferred here.
    """
    if state.game_over:
        raise GameStateError("cannot record a play after game_over")
    clocked = advance_clock(state, elapsed_seconds)
    moved = advance_ball(clocked, yards_gained)
    new_plays = state.plays_in_drive + 1
    if yards_gained >= state.distance:
        return replace(
            moved,
            down=1,
            distance=max(1, min(10, moved.yardline_100)),
            plays_in_drive=new_plays,
        )
    if state.down == 4:
        next_team = opponent_of(state, state.possession)
        return start_new_drive(moved, next_team, 100 - moved.yardline_100)
    return replace(
        moved,
        down=state.down + 1,
        distance=state.distance - yards_gained,
        plays_in_drive=new_plays,
    )


def award_points(state: GameState, scoring_team: str, points: int) -> GameState:
    """Update score only; the caller must separately execute the ensuing try/kickoff."""
    if state.game_over:
        raise GameStateError("cannot score after game_over")
    if scoring_team not in (state.home_team, state.away_team):
        raise GameStateError("scoring_team must be one of the two game teams")
    if type(points) is not int or points not in (1, 2, 3, 6):
        raise GameStateError("points must represent one scoring event: 1, 2, 3, or 6")
    if scoring_team == state.home_team:
        return replace(state, home_score=state.home_score + points)
    return replace(state, away_score=state.away_score + points)


def advance_period(state: GameState) -> GameState:
    """Advance regulation into a 10-minute regular-season overtime period.

    Possession selection and the NFL both-teams-possession rule are explicit
    caller responsibilities. Expiration of the single regular-season period
    ends the game, including a tie.
    """
    if state.game_over:
        raise GameStateError("game is already over")
    if state.seconds_remaining != 0:
        raise GameStateError("cannot advance period while time remains")
    if state.period == 4:
        if state.home_score != state.away_score:
            return replace(state, game_over=True)
        return replace(
            state, period=5, seconds_remaining=600,
            overtime_first_possession=state.possession,
            overtime_first_possession_complete=False,
            overtime_second_possession_complete=False,
        )
    if state.period == 5:
        return replace(state, game_over=True)
    return replace(state, period=state.period + 1, seconds_remaining=900)


def complete_overtime_possession(state: GameState) -> GameState:
    """Record a completed OT possession without inferring its outcome."""
    if state.game_over or state.period != 5:
        raise GameStateError("overtime possession completion requires an active overtime period")
    if state.overtime_first_possession is None:
        raise GameStateError("overtime opening possession must be explicit")
    if not state.overtime_first_possession_complete:
        return replace(state, overtime_first_possession_complete=True)
    if state.overtime_second_possession_complete:
        raise GameStateError("both overtime possessions are already complete")
    if state.possession == state.overtime_first_possession:
        raise GameStateError("second overtime possession must belong to the other team")
    return replace(state, overtime_second_possession_complete=True)


def start_overtime_kickoff(state: GameState, kicking_team: str) -> GameState:
    """Set the explicit opening kickoff teams after the overtime coin toss."""
    if state.game_over or state.period != 5 or state.seconds_remaining != 600:
        raise GameStateError("overtime kickoff requires a newly started active period 5")
    if kicking_team not in (state.home_team, state.away_team):
        raise GameStateError("overtime kicking team must belong to this game")
    receiving_team = opponent_of(state, kicking_team)
    return replace(
        state,
        possession=kicking_team,
        down=1,
        distance=10,
        yardline_100=75,
        plays_in_drive=0,
        overtime_first_possession=receiving_team,
        overtime_first_possession_complete=False,
        overtime_second_possession_complete=False,
    )


def finish_game(state: GameState) -> GameState:
    """Explicit terminal transition for a caller that has resolved game rules."""
    if state.game_over:
        raise GameStateError("game is already over")
    return replace(state, game_over=True)
