import numpy as np
import pytest

from event_transitions import EventResolution
from game_loop import EmpiricalGameLoop, GameLoopError
from game_model_context import EmpiricalGameContext, GameModelConfig
from game_state import GameState, GameStateError
from scrimmage_outcome_adapter import resolve_scrimmage_outcome
from try_outcome_adapter import resolve_try_outcome

from test_game_model_context import _raw_pbp


def _context():
    return EmpiricalGameContext(
        _raw_pbp(), target_season=2025, target_week=7,
        config=GameModelConfig(
            recent_weeks=6, min_opening_sample=6,
            min_decision_sample=1, min_clock_sample=1, min_try_sample=1,
        ),
    )


def test_game_loop_runs_shared_touchdown_try_kickoff_and_period_sequence():
    loop = EmpiricalGameLoop(_context(), max_events=20)
    call_count = {"scrimmage": 0}

    def resolver(state, phase, rng, context):
        if phase == "scrimmage" and call_count["scrimmage"] == 0:
            call_count["scrimmage"] += 1
            return EventResolution(
                event_type="touchdown", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=10, next_phase="try",
                points_awarded=6, scoring_team=state.possession,
            )
        if phase == "try":
            return EventResolution(
                event_type="extra_point", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=0, next_phase="kickoff",
                points_awarded=1, scoring_team=state.possession,
            )
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team=state.possession,
                next_possession=opponent(state), next_yardline_100=75,
                elapsed_seconds=0, next_phase="scrimmage",
            )
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=state.seconds_remaining, next_phase="period_end",
            next_down=1, next_distance=min(10, state.yardline_100),
        )

    result = loop.run("HOME", "AWAY", 2026, resolver)
    assert result.final_state.game_over
    assert result.final_state.period == 4
    assert sorted([result.final_state.home_score, result.final_state.away_score]) == [0, 7]
    assert [step.phase_before for step in result.trace[:3]] == [
        "scrimmage", "try", "kickoff"
    ]
    assert result.trace[0].event_type == "touchdown"
    assert result.trace[1].event_type == "extra_point"
    assert result.trace[2].event_type == "kickoff"


def opponent(state):
    return state.away_team if state.possession == state.home_team else state.home_team


def test_game_loop_rejects_event_in_wrong_phase():
    loop = EmpiricalGameLoop(_context(), max_events=5)

    def resolver(state, phase, rng, context):
        return EventResolution(
            event_type="extra_point", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=75,
            elapsed_seconds=0, next_phase="kickoff",
            points_awarded=1, scoring_team=state.possession,
        )

    with pytest.raises(GameLoopError, match="not valid in phase"):
        loop.run("HOME", "AWAY", 1, resolver)


def test_game_loop_fails_closed_when_resolver_never_ends_game():
    loop = EmpiricalGameLoop(_context(), max_events=2)

    def resolver(state, phase, rng, context):
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=0, next_phase="scrimmage",
            next_down=state.down, next_distance=state.distance,
        )

    with pytest.raises(GameLoopError, match="max_events=2"):
        loop.run("HOME", "AWAY", 1, resolver)


def test_game_loop_starts_overtime_kickoff_and_ends_tied_at_ten_minutes():
    loop = EmpiricalGameLoop(_context(), max_events=30)
    seen = []

    def resolver(state, phase, rng, context):
        seen.append((phase, state.period, state.possession))
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team=state.possession,
                next_possession=opponent(state), next_yardline_100=75,
                elapsed_seconds=0, next_phase="scrimmage",
            )
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=state.seconds_remaining, next_phase="period_end",
            next_down=1, next_distance=min(10, state.yardline_100),
        )

    result = loop.run("HOME", "AWAY", 1, resolver)
    assert result.final_state.game_over
    assert result.final_state.period == 5
    assert result.final_state.home_score == result.final_state.away_score
    assert seen[0][0] == "scrimmage"
    kickoff_call = next(item for item in seen if item[0] == "kickoff")
    assert kickoff_call[1] == 5



def test_game_loop_defers_kickoff_until_next_period_after_last_second_touchdown():
    loop = EmpiricalGameLoop(_context(), max_events=20)
    touchdown_done = False

    def resolver(state, phase, rng, context):
        nonlocal touchdown_done
        if phase == "scrimmage" and not touchdown_done:
            touchdown_done = True
            return EventResolution(
                event_type="touchdown", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=state.seconds_remaining, next_phase="try",
                points_awarded=6, scoring_team=state.possession,
            )
        if phase == "try":
            return EventResolution(
                event_type="extra_point", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=0, next_phase="kickoff",
                points_awarded=1, scoring_team=state.possession,
            )
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team=state.possession,
                next_possession=opponent(state), next_yardline_100=75,
                elapsed_seconds=0, next_phase="scrimmage",
            )
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=state.seconds_remaining, next_phase="period_end",
            next_down=1, next_distance=min(10, state.yardline_100),
        )

    result = loop.run("HOME", "AWAY", 33, resolver)
    kickoff_step = next(step for step in result.trace if step.event_type == "kickoff")
    assert kickoff_step.period == 2
    assert kickoff_step.seconds_remaining == 900
    assert result.final_state.game_over
    assert sorted([result.final_state.home_score, result.final_state.away_score]) == [0, 7]



def test_game_loop_integrates_context_decision_clock_and_scrimmage_adapter():
    loop = EmpiricalGameLoop(_context(), max_events=20)
    scrimmage_count = 0

    def resolver(state, phase, rng, context):
        nonlocal scrimmage_count
        if phase == "scrimmage" and scrimmage_count == 0:
            scrimmage_count += 1
            action, _, _ = context.choose_decision(state, rng)
            elapsed, _, _ = context.sample_elapsed(action, rng)
            assert action == "run"
            return resolve_scrimmage_outcome(
                state,
                {
                    "yards_gained": 5, "rush_attempt": 1,
                    "rusher_player_id": "RB1", "rush_touchdown": 0,
                    "touchdown": 0, "interception": 0, "fumble_lost": 0,
                },
                action, elapsed,
            )
        if phase == "scrimmage" and scrimmage_count == 1:
            scrimmage_count += 1
            return resolve_scrimmage_outcome(
                state,
                {
                    "yards_gained": 5, "rush_attempt": 1,
                    "rusher_player_id": "RB1", "rush_touchdown": 1,
                    "touchdown": 1, "interception": 0, "fumble_lost": 0,
                },
                "run", 5,
            )
        if phase == "try":
            return EventResolution(
                event_type="extra_point", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=0, next_phase="kickoff",
                points_awarded=1, scoring_team=state.possession,
            )
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team=state.possession,
                next_possession=opponent(state), next_yardline_100=75,
                elapsed_seconds=0, next_phase="scrimmage",
            )
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=state.seconds_remaining, next_phase="period_end",
            next_down=1, next_distance=min(10, state.yardline_100),
        )

    result = loop.run("HOME", "AWAY", 20261120, resolver)
    assert result.final_state.game_over
    assert result.trace[0].event_type == "scrimmage"
    assert result.trace[0].seconds_remaining < 900
    assert result.trace[1].event_type == "touchdown"
    assert result.trace[2].event_type == "extra_point"
    assert result.trace[3].event_type == "kickoff"



def test_game_loop_integrates_empirical_try_choice_and_try_outcome():
    loop = EmpiricalGameLoop(_context(), max_events=20)
    touchdown_done = False
    selected_try = []

    def resolver(state, phase, rng, context):
        nonlocal touchdown_done
        if phase == "scrimmage" and not touchdown_done:
            touchdown_done = True
            return EventResolution(
                event_type="touchdown", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=10, next_phase="try",
                points_awarded=6, scoring_team=state.possession,
            )
        if phase == "try":
            try_type, _, _ = context.choose_try(state, rng)
            selected_try.append(try_type)
            row = (
                {"extra_point_result": "good"}
                if try_type == "extra_point"
                else {"two_point_conv_result": "success"}
            )
            return resolve_try_outcome(state, row, try_type)
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team=state.possession,
                next_possession=opponent(state), next_yardline_100=75,
                elapsed_seconds=0, next_phase="scrimmage",
            )
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=state.seconds_remaining, next_phase="period_end",
            next_down=1, next_distance=min(10, state.yardline_100),
        )

    result = loop.run("HOME", "AWAY", 44, resolver)
    assert len(selected_try) == 1
    assert selected_try[0] in {"extra_point", "two_point"}
    points = max(result.final_state.home_score, result.final_state.away_score)
    assert points == (7 if selected_try[0] == "extra_point" else 8)
    assert result.trace[1].event_type == selected_try[0]



def test_game_loop_executes_safety_free_kick_before_next_scrimmage():
    loop = EmpiricalGameLoop(_context(), max_events=10)
    calls = []

    def resolver(state, phase, rng, context):
        calls.append(phase)
        if phase == "scrimmage":
            return EventResolution(
                event_type="safety",
                event_team=state.possession,
                next_possession=state.possession,
                next_yardline_100=state.yardline_100,
                elapsed_seconds=5,
                next_phase="free_kick",
                points_awarded=2,
                scoring_team=opponent(state),
            )
        if phase == "free_kick":
            assert state.pending_free_kick
            return EventResolution(
                event_type="free_kick",
                event_team=state.possession,
                next_possession=opponent(state),
                next_yardline_100=75,
                elapsed_seconds=8,
                next_phase="scrimmage",
            )
        if phase == "scrimmage":
            raise AssertionError("safety must resolve to free kick before scrimmage")
        raise AssertionError(f"unexpected phase: {phase}")

    # Stop after the free kick with an explicit game-over transition on the
    # receiving team's first scrimmage event; this keeps the test bounded.
    original = resolver
    def terminal_resolver(state, phase, rng, context):
        if phase == "scrimmage" and calls.count("scrimmage") >= 1:
            calls.append(phase)
            return EventResolution(
                event_type="scrimmage",
                event_team=state.possession,
                next_possession=state.possession,
                next_yardline_100=state.yardline_100,
                elapsed_seconds=state.seconds_remaining,
                next_phase="period_end",
                next_down=state.down,
                next_distance=state.distance,
            )
        return original(state, phase, rng, context)

    result = loop.run("HOME", "AWAY", 20261204, terminal_resolver)
    assert calls == ["scrimmage", "free_kick", "scrimmage"]
    assert [step.event_type for step in result.trace] == [
        "safety", "free_kick", "scrimmage"
    ]
    assert result.trace[0].phase_after == "free_kick"
    assert result.trace[1].phase_after == "scrimmage"
    assert not result.final_state.pending_free_kick
    assert result.final_state.game_over
    assert result.final_state.home_score + result.final_state.away_score == 2


def test_game_loop_rejects_period_end_before_clock_expires():
    loop = EmpiricalGameLoop(_context(), max_events=2)

    def resolver(state, phase, rng, context):
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=0, next_phase="period_end",
            next_down=1, next_distance=min(10, state.yardline_100),
        )

    with pytest.raises(GameLoopError, match="while game clock remains"):
        loop.run("HOME", "AWAY", 20261120, resolver)



def test_game_loop_skips_kickoff_after_game_winning_score_at_regulation_expiry():
    class FinalRegulationContext:
        def initialize_game(self, home, away, rng):
            return GameState(
                home_team=home, away_team=away, possession=home,
                seconds_remaining=0, yardline_100=5, down=1, distance=5,
                period=4, home_score=20, away_score=17,
            ), {"source": "test"}

    context = FinalRegulationContext()
    loop = EmpiricalGameLoop(context, max_events=10)
    calls = []

    def resolver(state, phase, rng, context):
        calls.append(phase)
        if phase == "scrimmage":
            return EventResolution(
                event_type="touchdown", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=0, next_phase="try",
                points_awarded=6, scoring_team=state.possession,
            )
        if phase == "try":
            return EventResolution(
                event_type="extra_point", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=0, next_phase="kickoff",
                points_awarded=1, scoring_team=state.possession,
            )
        raise AssertionError("kickoff must not be executed after game-winning score")

    result = loop.run("HOME", "AWAY", 99, resolver)
    assert result.final_state.game_over
    assert result.final_state.home_score == 27
    assert calls == ["scrimmage", "try"]
    assert [step.event_type for step in result.trace] == ["touchdown", "extra_point"]



def test_overtime_opening_kickoff_return_touchdown_ends_game_without_try():
    class TiedRegulationContext:
        def initialize_game(self, home, away, rng):
            return GameState(
                home_team=home,
                away_team=away,
                possession=home,
                seconds_remaining=0,
                yardline_100=5,
                down=1,
                distance=5,
                period=4,
                home_score=20,
                away_score=20,
            ), {"source": "test"}

    loop = EmpiricalGameLoop(TiedRegulationContext(), max_events=5)
    calls = []

    def resolver(state, phase, rng, context):
        calls.append(phase)
        if phase == "scrimmage":
            return EventResolution(
                event_type="scrimmage",
                event_team=state.possession,
                next_possession=state.possession,
                next_yardline_100=state.yardline_100,
                elapsed_seconds=0,
                next_phase="period_end",
                next_down=state.down,
                next_distance=state.distance,
            )
        assert phase == "kickoff"
        receiving_team = opponent(state)
        return EventResolution(
            event_type="kickoff",
            event_team=state.possession,
            next_possession=receiving_team,
            next_yardline_100=100,
            elapsed_seconds=8,
            next_phase="try",
            points_awarded=6,
            scoring_team=receiving_team,
        )

    result = loop.run("HOME", "AWAY", 20261120, resolver)
    assert result.final_state.game_over
    assert result.final_state.period == 5
    assert result.final_state.home_score + result.final_state.away_score == 46
    assert abs(result.final_state.home_score - result.final_state.away_score) == 6
    assert result.final_state.overtime_first_possession_complete
    assert not result.final_state.overtime_second_possession_complete
    assert calls == ["scrimmage", "kickoff"]
    assert [step.event_type for step in result.trace] == ["scrimmage", "kickoff"]
    assert result.trace[-1].phase_after == "game_over"


def test_game_loop_starts_overtime_after_last_play_ties_regulation():
    class TiedRegulationContext:
        def initialize_game(self, home, away, rng):
            return GameState(
                home_team=home, away_team=away, possession=home,
                seconds_remaining=0, yardline_100=5, down=1, distance=5,
                period=4, home_score=20, away_score=26,
            ), {"source": "test"}

    loop = EmpiricalGameLoop(TiedRegulationContext(), max_events=20)
    touchdown_done = False

    def resolver(state, phase, rng, context):
        nonlocal touchdown_done
        if phase == "scrimmage" and not touchdown_done:
            touchdown_done = True
            return EventResolution(
                event_type="touchdown", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=0, next_phase="try",
                points_awarded=6, scoring_team=state.possession,
            )
        if phase == "try":
            return EventResolution(
                event_type="extra_point", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=85,
                elapsed_seconds=0, next_phase="kickoff",
                points_awarded=0, scoring_team=None,
            )
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team=state.possession,
                next_possession=opponent(state), next_yardline_100=75,
                elapsed_seconds=0, next_phase="scrimmage",
            )
        return EventResolution(
            event_type="scrimmage", event_team=state.possession,
            next_possession=state.possession, next_yardline_100=state.yardline_100,
            elapsed_seconds=state.seconds_remaining, next_phase="period_end",
            next_down=1, next_distance=min(10, state.yardline_100),
        )

    result = loop.run("HOME", "AWAY", 100, resolver)
    assert result.final_state.game_over
    assert result.final_state.period == 5
    assert result.final_state.home_score == result.final_state.away_score == 26
    kickoff = next(step for step in result.trace if step.event_type == "kickoff")
    assert kickoff.period == 5



def test_game_loop_resolves_safety_free_kick_across_period_boundary():
    class SafetyAtExpiryContext:
        def initialize_game(self, home, away, rng):
            return GameState(
                home_team=home, away_team=away, possession=home,
                period=1, seconds_remaining=5, yardline_100=98,
                down=1, distance=2,
            ), {"source": "scripted-safety-free-kick"}

    loop = EmpiricalGameLoop(SafetyAtExpiryContext(), max_events=5)
    seen = []
    safety_done = False

    def resolver(state, phase, rng, context):
        nonlocal safety_done
        seen.append((phase, state.period, state.pending_free_kick))
        if phase == "scrimmage":
            if not safety_done:
                safety_done = True
                return EventResolution(
                    event_type="safety", event_team="HOME",
                    next_possession="HOME", next_yardline_100=25,
                    elapsed_seconds=5, next_phase="free_kick",
                    points_awarded=2, scoring_team="AWAY",
                )
            return EventResolution(
                event_type="scrimmage", event_team=state.possession,
                next_possession=state.possession, next_yardline_100=70,
                elapsed_seconds=0, next_phase="game_over",
                next_down=1, next_distance=10,
            )
        if phase == "free_kick":
            return EventResolution(
                event_type="free_kick", event_team="HOME",
                next_possession="AWAY", next_yardline_100=75,
                elapsed_seconds=0, next_phase="scrimmage",
            )
        raise AssertionError(f"unexpected phase: {phase}")

    result = loop.run("HOME", "AWAY", 73, resolver)
    assert result.final_state.game_over
    assert result.final_state.away_score == 2
    assert result.final_state.pending_free_kick is False
    assert [step.event_type for step in result.trace] == ["safety", "free_kick", "scrimmage"]
    assert result.trace[1].period == 2
    assert seen[1] == ("free_kick", 2, True)



def test_overtime_waits_for_both_opportunities_then_ends_on_sudden_death_score():
    class OvertimeContext:
        def initialize_game(self, home, away, rng):
            return GameState(
                home_team=home, away_team=away, possession=home,
                period=5, seconds_remaining=500, yardline_100=30,
                down=1, distance=10, overtime_first_possession=home,
            ), {"source": "scripted-overtime-opportunities"}

    loop = EmpiricalGameLoop(OvertimeContext(), max_events=10)
    sequence = []

    def resolver(state, phase, rng, context):
        sequence.append((phase, state.possession, state.home_score, state.away_score))
        if phase == "scrimmage" and state.possession == "HOME" and state.home_score == 0:
            return EventResolution(
                event_type="field_goal", event_team="HOME",
                next_possession="HOME", next_yardline_100=25,
                elapsed_seconds=5, next_phase="kickoff",
                points_awarded=3, scoring_team="HOME",
                overtime_possession_completed_by="HOME",
            )
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team=state.possession,
                next_possession=opponent(state), next_yardline_100=75,
                elapsed_seconds=5, next_phase="scrimmage",
            )
        if phase == "scrimmage" and state.possession == "AWAY" and state.away_score == 0:
            return EventResolution(
                event_type="field_goal", event_team="AWAY",
                next_possession="AWAY", next_yardline_100=25,
                elapsed_seconds=5, next_phase="kickoff",
                points_awarded=3, scoring_team="AWAY",
                overtime_possession_completed_by="AWAY",
            )
        if phase == "scrimmage" and state.possession == "HOME":
            return EventResolution(
                event_type="field_goal", event_team="HOME",
                next_possession="HOME", next_yardline_100=25,
                elapsed_seconds=5, next_phase="kickoff",
                points_awarded=3, scoring_team="HOME",
            )
        raise AssertionError(f"unexpected scripted state: {phase}, {state}")

    result = loop.run("HOME", "AWAY", 20261204, resolver)
    assert result.final_state.game_over
    assert (result.final_state.home_score, result.final_state.away_score) == (6, 3)
    assert result.final_state.overtime_first_possession_complete
    assert result.final_state.overtime_second_possession_complete
    assert [item[0] for item in sequence] == [
        "scrimmage", "kickoff", "scrimmage", "kickoff", "scrimmage"
    ]
    assert result.trace[-1].phase_after == "game_over"


def test_overtime_does_not_end_after_first_team_scores():
    class OvertimeContext:
        def initialize_game(self, home, away, rng):
            return GameState(
                home_team=home, away_team=away, possession=home,
                period=5, seconds_remaining=500, yardline_100=30,
                down=4, distance=8, overtime_first_possession=home,
            ), {"source": "scripted-first-opportunity"}

    loop = EmpiricalGameLoop(OvertimeContext(), max_events=5)
    calls = []

    def resolver(state, phase, rng, context):
        calls.append((phase, state.possession))
        if phase == "scrimmage" and state.possession == "HOME":
            return EventResolution(
                event_type="field_goal", event_team="HOME",
                next_possession="HOME", next_yardline_100=25,
                elapsed_seconds=5, next_phase="kickoff",
                points_awarded=3, scoring_team="HOME",
                overtime_possession_completed_by="HOME",
            )
        if phase == "kickoff":
            return EventResolution(
                event_type="kickoff", event_team="HOME",
                next_possession="AWAY", next_yardline_100=75,
                elapsed_seconds=5, next_phase="scrimmage",
            )
        return EventResolution(
            event_type="punt", event_team="AWAY",
            next_possession="HOME", next_yardline_100=60,
            elapsed_seconds=5, next_phase="scrimmage",
            overtime_possession_completed_by="AWAY",
        )

    result = loop.run("HOME", "AWAY", 20261204, resolver)
    assert result.final_state.game_over
    assert (result.final_state.home_score, result.final_state.away_score) == (3, 0)
    assert result.final_state.overtime_first_possession_complete
    assert result.final_state.overtime_second_possession_complete
    assert len(calls) == 3



def test_overtime_defensive_return_touchdown_ends_immediately_without_try():
    class OvertimeContext:
        def initialize_game(self, home, away, rng):
            return GameState(
                home_team=home, away_team=away, possession=home,
                period=5, seconds_remaining=500, yardline_100=30,
                down=2, distance=8, overtime_first_possession=home,
            ), {"source": "scripted-overtime-pick-six"}

    loop = EmpiricalGameLoop(OvertimeContext(), max_events=5)
    calls = []

    def resolver(state, phase, rng, context):
        calls.append(phase)
        if phase != "scrimmage":
            raise AssertionError("game-winning defensive return TD must skip the try")
        return EventResolution(
            event_type="interception", event_team="HOME",
            next_possession="AWAY", next_yardline_100=98,
            elapsed_seconds=5, next_phase="try",
            points_awarded=6, scoring_team="AWAY",
            overtime_possession_completed_by="HOME",
        )

    result = loop.run("HOME", "AWAY", 20261204, resolver)
    assert result.final_state.game_over
    assert result.final_state.away_score == 6
    assert result.final_state.overtime_first_possession_complete
    assert result.final_state.overtime_second_possession_complete
    assert calls == ["scrimmage"]
    assert [step.event_type for step in result.trace] == ["interception"]
    assert result.trace[0].phase_after == "game_over"
