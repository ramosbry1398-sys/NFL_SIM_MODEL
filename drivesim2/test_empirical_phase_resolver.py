import numpy as np
import pytest

from empirical_phase_resolver import (
    EmpiricalPhaseResolver, EmpiricalPhaseResolverError,
)
from game_state import GameState


class _Context:
    def choose_try(self, state, rng):
        return "extra_point", "team_period_recent", 60


class _Scrimmage:
    def __call__(self, state, phase, rng, context):
        raise AssertionError("scrimmage resolver should not be called")


class _Events:
    def __init__(self, row):
        self.row = row
        self.calls = []

    def sample(self, event, team, rng):
        self.calls.append((event, team))
        return {"event": event, "team": team, "source": "team_recent", "n": 35, "row": self.row}


def _state():
    return GameState(
        home_team="HOME", away_team="AWAY", possession="HOME",
        seconds_remaining=0, yardline_100=85, down=1, distance=10,
    )


def test_phase_resolver_uses_empirical_try_choice_and_result():
    context = _Context()
    events = _Events({"extra_point_result": "good"})
    resolver = EmpiricalPhaseResolver(context, _Scrimmage(), events)
    result = resolver(_state(), "try", np.random.default_rng(3), context)
    assert result.event_type == "extra_point"
    assert result.points_awarded == 1
    assert result.next_phase == "kickoff"
    assert events.calls == [("extra_point", "HOME")]
    assert resolver.try_audit[0].decision_source == "team_period_recent"
    assert resolver.try_audit[0].decision_n == 60
    assert resolver.try_audit[0].outcome_source == "team_recent"
    assert resolver.try_audit[0].outcome_n == 35


def test_phase_resolver_fails_closed_for_kickoff_and_missing_try_row():
    context = _Context()
    resolver = EmpiricalPhaseResolver(
        context, _Scrimmage(), _Events({"extra_point_result": "good"})
    )
    with pytest.raises(EmpiricalPhaseResolverError, match="no validated empirical resolver"):
        resolver(_state(), "kickoff", np.random.default_rng(3), context)

    class EmptyEvents(_Events):
        def sample(self, event, team, rng):
            return {"source": "league_full", "n": 100, "row": None}

    empty = EmpiricalPhaseResolver(context, _Scrimmage(), EmptyEvents({}))
    with pytest.raises(EmpiricalPhaseResolverError, match="did not contain a result row"):
        empty(_state(), "try", np.random.default_rng(3), context)
