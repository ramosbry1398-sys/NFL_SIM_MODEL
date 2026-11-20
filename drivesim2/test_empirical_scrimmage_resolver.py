import numpy as np
import pandas as pd
import pytest

from empirical_scrimmage_resolver import (
    EmpiricalResolverError, EmpiricalScrimmageResolver,
)
from event_transitions import EventResolution
from game_state import GameState


class _Context:
    def choose_decision(self, state, rng):
        return "run", "team_situation_recent", 42

    def sample_elapsed(self, action, rng):
        return 7, "run_recent", 100


class _OutcomeIndex:
    def __init__(self, row):
        self.row = row
        self.calls = []

    def sample(self, *args):
        self.calls.append(args)
        return self.row, "player_run", 25


def _state():
    return GameState(
        home_team="HOME", away_team="AWAY", possession="HOME",
        seconds_remaining=900, yardline_100=75, down=1, distance=10,
    )


def test_empirical_resolver_connects_decision_player_outcome_clock_and_adapter():
    row = pd.Series({
        "yards_gained": 5, "rush_attempt": 1, "rusher_player_id": "RB1",
        "rush_touchdown": 0, "touchdown": 0, "interception": 0,
        "fumble_lost": 0,
    })
    outcomes = _OutcomeIndex(row)
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RB2", "position": "RB"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), outcomes, profiles,
        {"HOME": {"RB": {"RB1": 1.0}}},
    )
    state = _state()
    result = resolver(state, "scrimmage", np.random.default_rng(9), _Context())
    assert isinstance(result, EventResolution)
    assert result.event_type == "scrimmage"
    assert result.next_yardline_100 == 70
    assert result.next_down == 2
    assert result.next_distance == 5
    assert result.elapsed_seconds == 7
    assert outcomes.calls[0][0:6] == ("HOME", "AWAY", "run", 1, 10, 75)
    assert outcomes.calls[0][6] == "RB1"
    assert resolver.audit[0].decision_n == 42
    assert resolver.audit[0].outcome_n == 25
    assert resolver.audit[0].clock_n == 100
    assert resolver.audit[0].elapsed_seconds == 7
    assert resolver.sampled_rows[0]["row"]["yards_gained"] == 5


def test_empirical_resolver_fails_closed_on_special_team_decision():
    class PuntContext(_Context):
        def choose_decision(self, state, rng):
            return "punt", "team_situation_recent", 30

    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
    ])
    resolver = EmpiricalScrimmageResolver(
        PuntContext(), _OutcomeIndex(pd.Series()), profiles,
    )
    with pytest.raises(EmpiricalResolverError, match="special-event resolver"):
        resolver(_state(), "scrimmage", np.random.default_rng(1), PuntContext())


def test_empirical_resolver_rejects_non_scrimmage_phase():
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()),
        pd.DataFrame([{"team": "HOME", "player_id": "RB1", "position": "RB"}]),
    )
    with pytest.raises(EmpiricalResolverError, match="cannot handle phase"):
        resolver(_state(), "kickoff", np.random.default_rng(1), _Context())
