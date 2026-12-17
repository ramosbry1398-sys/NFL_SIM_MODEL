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

    def sample(self, event, team, rng, row_filter=None):
        self.calls.append((event, team))
        if row_filter is not None and not row_filter(self.row):
            raise ValueError("row rejected by support filter")
        return {"event": event, "team": team, "source": "team_recent", "n": 35, "row": self.row}


def _state(**changes):
    values = dict(
        home_team="HOME", away_team="AWAY", possession="HOME",
        seconds_remaining=0, yardline_100=85, down=1, distance=10,
    )
    values.update(changes)
    return GameState(**values)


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
    with pytest.raises(EmpiricalPhaseResolverError, match="kickoff transition index"):
        resolver(_state(), "kickoff", np.random.default_rng(3), context)

    class EmptyEvents(_Events):
        def sample(self, event, team, rng):
            return {"source": "league_full", "n": 100, "row": None}

    empty = EmpiricalPhaseResolver(context, _Scrimmage(), EmptyEvents({}))
    with pytest.raises(EmpiricalPhaseResolverError, match="did not contain a result row"):
        empty(_state(), "try", np.random.default_rng(3), context)



class _KickoffIndex:
    def __init__(self):
        self.rows = []

    def supports(self, row):
        return True

    def resolve(self, state, row, event_type="kickoff"):
        self.rows.append(row)
        from event_transitions import EventResolution
        return EventResolution(
            event_type=event_type, event_team=state.possession,
            next_possession="AWAY", next_yardline_100=75,
            elapsed_seconds=8, next_phase="scrimmage",
        )


def test_phase_resolver_uses_league_kickoff_pool_and_observed_continuation():
    context = _Context()
    events = _Events({"game_id": "G1", "play_id": 10, "kick_distance": 65})
    kickoff_index = _KickoffIndex()
    resolver = EmpiricalPhaseResolver(
        context, _Scrimmage(), events, kickoff_index=kickoff_index
    )
    result = resolver(
        _state(), "kickoff", np.random.default_rng(5), context
    )
    assert events.calls == [("kickoff", "__DRIVESIM2_LEAGUE__")]
    assert result.event_type == "kickoff"
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 75
    assert resolver.kickoff_audit[0].outcome_source == "team_recent"
    assert resolver.kickoff_audit[0].outcome_n == 35


def test_phase_resolver_blocks_kickoff_without_transition_index():
    context = _Context()
    resolver = EmpiricalPhaseResolver(
        context, _Scrimmage(), _Events({"game_id": "G1", "play_id": 10})
    )
    with pytest.raises(EmpiricalPhaseResolverError, match="kickoff transition index"):
        resolver(_state(), "kickoff", np.random.default_rng(6), context)

def test_phase_resolver_fails_closed_for_empirical_safety_free_kick():
    context = _Context()
    resolver = EmpiricalPhaseResolver(
        context, _Scrimmage(), _Events({"kickoff_attempt": 1})
    )
    with pytest.raises(
        EmpiricalPhaseResolverError,
        match="kickoff transition index",
    ):
        resolver(_state(pending_free_kick=True), "free_kick", np.random.default_rng(7), context)

def test_phase_resolver_routes_kickoff_return_attribution_to_statline_recorder():
    class RecordingScrimmage(_Scrimmage):
        def __init__(self):
            self.returns = []

        def record_special_teams_return(self, row, event_type, expected_return_team):
            self.returns.append((row, event_type, expected_return_team))

    row = {
        "game_id": "G1", "play_id": 10,
        "kickoff_returner_player_id": "RET1",
        "return_yards": 23,
    }
    context = _Context()
    scrimmage = RecordingScrimmage()
    resolver = EmpiricalPhaseResolver(
        context, scrimmage, _Events(row), kickoff_index=_KickoffIndex()
    )
    result = resolver(
        _state(), "kickoff", np.random.default_rng(12), context
    )
    assert result.event_type == "kickoff"
    assert scrimmage.returns == [(row, "kickoff", "AWAY")]


def test_phase_resolver_routes_pending_safety_free_kick_through_safety_pool():
    class SafetyKickoffIndex(_KickoffIndex):
        def __init__(self):
            super().__init__()
            self.event_types = []

        def supports_free_kick(self, row):
            return bool(row.get("safety_restart", False))

        def resolve(self, state, row, event_type="kickoff"):
            self.event_types.append(event_type)
            from event_transitions import EventResolution
            return EventResolution(
                event_type=event_type, event_team=state.possession,
                next_possession="AWAY", next_yardline_100=75,
                elapsed_seconds=8, next_phase="scrimmage",
            )

    context = _Context()
    row = {"game_id": "G1", "play_id": 10, "safety_restart": True}
    events = _Events(row)
    index = SafetyKickoffIndex()
    resolver = EmpiricalPhaseResolver(context, _Scrimmage(), events, kickoff_index=index)
    result = resolver(
        _state(pending_free_kick=True), "free_kick",
        np.random.default_rng(17), context,
    )
    assert result.event_type == "free_kick"
    assert index.event_types == ["free_kick"]
    assert events.calls == [("kickoff", "__DRIVESIM2_LEAGUE__")]

def test_kickoff_phase_continues_when_return_attribution_is_incomplete():
    class AuditedScrimmage(_Scrimmage):
        def __init__(self):
            self.return_attribution_audit = []

        def record_special_teams_return(self, row, event_type, expected_return_team):
            self.return_attribution_audit.append({
                "event_type": event_type,
                "player_id": row.get("kickoff_returner_player_id"),
                "reason": "missing_return_yards",
            })
            return False

    row = {
        "game_id": "G1",
        "play_id": 10,
        "kickoff_returner_player_id": "RET1",
        "return_yards": None,
    }
    context = _Context()
    scrimmage = AuditedScrimmage()
    resolver = EmpiricalPhaseResolver(
        context, scrimmage, _Events(row), kickoff_index=_KickoffIndex()
    )

    result = resolver(
        _state(), "kickoff", np.random.default_rng(20261217), context
    )

    assert result.event_type == "kickoff"
    assert result.next_possession == "AWAY"
    assert result.next_yardline_100 == 75
    assert scrimmage.return_attribution_audit == [{
        "event_type": "kickoff",
        "player_id": "RET1",
        "reason": "missing_return_yards",
    }]
