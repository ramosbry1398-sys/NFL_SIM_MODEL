import numpy as np
import pandas as pd
import pytest

from empirical_scrimmage_resolver import (
    EmpiricalResolverError, EmpiricalScrimmageResolver,
)
from event_transitions import EventResolution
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
        {"team": "HOME", "player_id": "RB1", "position": "RB", "rusher_plays_w": 10},
        {"team": "AWAY", "player_id": "RB2", "position": "RB"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), outcomes, profiles,
        {"HOME": {"RB": {"RB": 1.0}}},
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
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["RB1", "carries"] == 1
    assert stat.loc["RB1", "rushing_yards"] == 5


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
    with pytest.raises(EmpiricalResolverError, match="special-event sampler and transition index"):
        resolver(_state(), "scrimmage", np.random.default_rng(1), PuntContext())


def test_empirical_resolver_rejects_non_scrimmage_phase():
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()),
        pd.DataFrame([{"team": "HOME", "player_id": "RB1", "position": "RB"}]),
    )
    with pytest.raises(EmpiricalResolverError, match="cannot handle phase"):
        resolver(_state(), "kickoff", np.random.default_rng(1), _Context())



def test_empirical_resolver_accumulates_coherent_pass_and_receiver_statlines():
    class PassContext(_Context):
        def choose_decision(self, state, rng):
            return "pass", "team_situation_recent", 50

    row = pd.Series({
        "yards_gained": 12, "receiving_yards": 12,
        "pass_attempt": 1, "complete_pass": 1, "sack": 0,
        "receiver_player_id": "HIST_REC", "pass_touchdown": 1,
        "rush_touchdown": 0, "touchdown": 1,
        "interception": 0, "fumble_lost": 0,
    })
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "QB1", "position": "QB",
         "passer_plays_w": 10, "passing_yards_w": 100},
        {"team": "HOME", "player_id": "WR1", "position": "WR",
         "targets_pbp_w": 20, "targets_w": 20, "receptions_w": 10,
         "receiving_yards_w": 100},
        {"team": "AWAY", "player_id": "QB2", "position": "QB",
         "passer_plays_w": 10, "passing_yards_w": 100},
    ])
    resolver = EmpiricalScrimmageResolver(
        PassContext(), _OutcomeIndex(row), profiles,
        {"HOME": {"REC": {"WR": 1.0}}},
        simulation_id=7,
    )
    result = resolver(_state(), "scrimmage", np.random.default_rng(12), PassContext())
    assert result.event_type == "touchdown"
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["QB1", "pass_attempts"] == 1
    assert stat.loc["QB1", "completions"] == 1
    assert stat.loc["QB1", "passing_tds"] == 1
    assert stat.loc["WR1", "targets"] == 1
    assert stat.loc["WR1", "receptions"] == 1
    assert stat.loc["WR1", "receiving_tds"] == 1
    assert stat.loc["QB1", "passing_yards"] == stat.loc["WR1", "receiving_yards"]
    assert stat.loc["QB1", "simulation_id"] == 7



class _TurnoverIndex:
    def __init__(self):
        self.calls = []

    def supports(self, row, event_type):
        return True

    def resolve(self, state, row, event_type, elapsed):
        self.calls.append((event_type, elapsed))
        return EventResolution(
            event_type=event_type, event_team=state.possession,
            next_possession="AWAY", next_yardline_100=60,
            elapsed_seconds=elapsed, next_phase="scrimmage",
        )


def test_empirical_resolver_uses_observed_turnover_transition_and_credits_fumble():
    context = _Context()
    row = pd.Series({
        "yards_gained": 3, "rushing_yards": 3, "rush_attempt": 1,
        "rusher_player_id": "HIST_RB", "rush_touchdown": 0,
        "touchdown": 0, "interception": 0, "fumble_lost": 1,
    })
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB", "rusher_plays_w": 10},
        {"team": "AWAY", "player_id": "RB2", "position": "RB"},
    ])
    turnover_index = _TurnoverIndex()
    resolver = EmpiricalScrimmageResolver(
        context, _OutcomeIndex(row), profiles,
        {"HOME": {"RB": {"RB": 1.0}}},
        turnover_index=turnover_index,
    )
    result = resolver(_state(), "scrimmage", np.random.default_rng(21), context)
    assert result.event_type == "fumble_lost"
    assert result.next_possession == "AWAY"
    assert turnover_index.calls == [("fumble_lost", 7)]
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["RB1", "carries"] == 1
    assert stat.loc["RB1", "fumbles_lost"] == 1
    assert stat.loc["RB1", "rushing_yards"] == 3


def test_empirical_resolver_credits_interception_to_quarterback():
    class PassContext(_Context):
        def choose_decision(self, state, rng):
            return "pass", "team_situation_recent", 40

    context = PassContext()
    row = pd.Series({
        "yards_gained": 0, "pass_attempt": 1, "complete_pass": 0,
        "sack": 0, "receiver_player_id": None, "pass_touchdown": 0,
        "rush_touchdown": 0, "touchdown": 0,
        "interception": 1, "fumble_lost": 0,
    })
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "QB1", "position": "QB",
         "passer_plays_w": 10, "passing_yards_w": 100},
        {"team": "AWAY", "player_id": "QB2", "position": "QB",
         "passer_plays_w": 10, "passing_yards_w": 100},
    ])
    context_turnover = _TurnoverIndex()
    resolver = EmpiricalScrimmageResolver(
        context, _OutcomeIndex(row), profiles,
        turnover_index=context_turnover,
    )
    result = resolver(_state(), "scrimmage", np.random.default_rng(22), context)
    assert result.event_type == "interception"
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["QB1", "pass_attempts"] == 1
    assert stat.loc["QB1", "interceptions"] == 1
    assert stat.loc["QB1", "completions"] == 0


def test_empirical_resolver_blocks_turnover_without_transition_index():
    class PassContext(_Context):
        def choose_decision(self, state, rng):
            return "pass", "team_situation_recent", 40

    context = PassContext()
    row = pd.Series({
        "yards_gained": 0, "pass_attempt": 1, "complete_pass": 0,
        "sack": 0, "interception": 1, "fumble_lost": 0,
    })
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "QB1", "position": "QB",
         "passer_plays_w": 10, "passing_yards_w": 100},
    ])
    resolver = EmpiricalScrimmageResolver(
        context, _OutcomeIndex(row), profiles,
    )
    with pytest.raises(EmpiricalResolverError, match="transition index"):
        resolver(_state(), "scrimmage", np.random.default_rng(23), context)



def test_empirical_resolver_credits_lost_sack_fumble_to_quarterback():
    class PassContext(_Context):
        def choose_decision(self, state, rng):
            return "pass", "team_situation_recent", 40

    context = PassContext()
    row = pd.Series({
        "yards_gained": -7, "pass_attempt": 0, "complete_pass": 0,
        "sack": 1, "interception": 0, "fumble_lost": 1,
    })
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "QB1", "position": "QB",
         "passer_plays_w": 10, "passing_yards_w": 100},
    ])
    resolver = EmpiricalScrimmageResolver(
        context, _OutcomeIndex(row), profiles,
        turnover_index=_TurnoverIndex(),
    )
    resolver(_state(), "scrimmage", np.random.default_rng(24), context)
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["QB1", "sacks_taken"] == 1
    assert stat.loc["QB1", "fumbles_lost"] == 1



class _SpecialSampler:
    def sample(self, event, team, rng):
        return {
            "event": event, "team": team, "source": "team_recent", "n": 31,
            "row": {"game_id": "P1", "play_id": 10, "kick_distance": 45},
        }


class _SpecialIndex:
    def supports(self, row, event):
        return True

    def resolve(self, state, row, event, elapsed):
        from event_transitions import EventResolution
        return EventResolution(
            event_type=event, event_team=state.possession,
            next_possession="AWAY", next_yardline_100=65,
            elapsed_seconds=elapsed, next_phase="scrimmage",
        )


def test_empirical_resolver_integrates_punt_decision_sampler_clock_and_transition():
    class PuntContext(_Context):
        def choose_decision(self, state, rng):
            return "punt", "team_situation_recent", 33

    context = PuntContext()
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
    ])
    resolver = EmpiricalScrimmageResolver(
        context, _OutcomeIndex(pd.Series()), profiles,
        special_event_sampler=_SpecialSampler(),
        special_transition_index=_SpecialIndex(),
    )
    result = resolver(_state(), "scrimmage", np.random.default_rng(25), context)
    assert result.event_type == "punt"
    assert result.next_possession == "AWAY"
    assert result.elapsed_seconds == 7
    assert resolver.special_audit[0].decision_n == 33
    assert resolver.special_audit[0].outcome_source == "team_recent"
    assert resolver.special_audit[0].outcome_n == 31
    assert resolver.sampled_rows[0]["action"] == "punt"

def test_special_teams_return_statlines_require_explicit_player_and_yards():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET1", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )

    assert resolver.record_special_teams_return(
        {"punt_returner_player_id": "RET1", "return_yards": 14},
        "punt", "AWAY",
    )
    assert resolver.record_special_teams_return(
        {"kickoff_returner_player_id": "RET1", "return_yards": 0},
        "kickoff", "AWAY",
    )
    assert not resolver.record_special_teams_return({}, "punt", "AWAY")

    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["RET1", "punt_returns"] == 1
    assert stat.loc["RET1", "punt_return_yards"] == 14
    assert stat.loc["RET1", "kickoff_returns"] == 1
    assert stat.loc["RET1", "kickoff_return_yards"] == 0


@pytest.mark.parametrize(
    "row,event_type,team,error",
    [
        ({"return_yards": 9}, "punt", "AWAY", "without punt_returner_player_id"),
        ({"punt_returner_player_id": "RET1"}, "punt", "AWAY", "return_yards is missing"),
        ({"punt_returner_player_id": "MISSING", "return_yards": 9}, "punt", "AWAY", "absent from the pregame"),
        ({"punt_returner_player_id": "RB1", "return_yards": 9}, "punt", "AWAY", "team mismatch"),
        ({"kickoff_returner_player_id": "RET1", "return_yards": -1}, "kickoff", "AWAY", "non-negative integer"),
    ],
)
def test_special_teams_return_statlines_reject_incomplete_or_contradictory_attribution(
    row, event_type, team, error
):
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET1", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    with pytest.raises(EmpiricalResolverError, match=error):
        resolver.record_special_teams_return(row, event_type, team)


def test_empirical_punt_path_credits_observed_returner_and_yards():
    class PuntContext(_Context):
        def choose_decision(self, state, rng):
            return "punt", "team_situation_recent", 33

    class PuntSampler(_SpecialSampler):
        def sample(self, event, team, rng):
            return {
                "event": event, "team": team, "source": "team_recent", "n": 31,
                "row": {
                    "game_id": "P1", "play_id": 10,
                    "punt_returner_player_id": "AWAY_RET",
                    "return_yards": 18,
                    "kick_distance": 46,
                },
            }

    context = PuntContext()
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "HOME_RB", "position": "RB"},
        {"team": "AWAY", "player_id": "AWAY_RET", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        context, _OutcomeIndex(pd.Series()), profiles,
        special_event_sampler=PuntSampler(),
        special_transition_index=_SpecialIndex(),
    )
    result = resolver(_state(), "scrimmage", np.random.default_rng(25), context)
    assert result.event_type == "punt"
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["AWAY_RET", "punt_returns"] == 1
    assert stat.loc["AWAY_RET", "punt_return_yards"] == 18

def test_kicker_and_punter_statlines_use_pregame_profiles_not_sampled_ids():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "K1", "position": "K"},
        {"team": "HOME", "player_id": "P1", "position": "P"},
        {"team": "AWAY", "player_id": "RET1", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )

    assert resolver.record_special_teams_kick(
        {"kicker_player_id": "FOREIGN_K", "kick_distance": 42, "field_goal_result": "made"},
        "field_goal", "HOME",
    )
    assert resolver.record_special_teams_kick(
        {"kicker_player_id": "FOREIGN_K", "kick_distance": 51, "field_goal_result": "blocked"},
        "field_goal", "HOME",
    )
    assert resolver.record_special_teams_kick(
        {"punter_player_id": "FOREIGN_P", "kick_distance": 47},
        "punt", "HOME",
    )
    assert not resolver.record_special_teams_kick(
        {"punter_player_id": "FOREIGN_P", "kick_distance": 45},
        "punt", "AWAY",
    )

    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["K1", "field_goal_attempts"] == 2
    assert stat.loc["K1", "field_goals_made"] == 1
    assert stat.loc["K1", "field_goals_missed"] == 1
    assert stat.loc["K1", "field_goals_blocked"] == 1
    assert stat.loc["K1", "field_goal_kick_yards"] == 93
    assert stat.loc["P1", "punts"] == 1
    assert stat.loc["P1", "punt_kick_distance"] == 47
    assert resolver.special_attribution_audit[0]["credited_player_id"] == "K1"
    assert resolver.special_attribution_audit[0]["historical_player_id"] == "FOREIGN_K"


@pytest.mark.parametrize(
    "row,event_type,error",
    [
        ({"kicker_player_id": "K1", "field_goal_result": "made"},
         "field_goal", "missing kick_distance"),
        ({"kicker_player_id": "K1", "kick_distance": 40},
         "field_goal", "field_goal_result is missing"),
        ({"kicker_player_id": "K1", "kick_distance": 40, "field_goal_result": "unknown"},
         "field_goal", "unsupported field_goal_result"),
        ({"punter_player_id": "P1", "kick_distance": -4},
         "punt", "non-negative integer"),
    ],
)
def test_special_kick_rejects_invalid_event_outcome_fields(row, event_type, error):
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "K1", "position": "K"},
        {"team": "HOME", "player_id": "P1", "position": "P"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    with pytest.raises(EmpiricalResolverError, match=error):
        resolver.record_special_teams_kick(row, event_type, "HOME")


def test_special_kick_without_unique_local_specialist_is_audited_not_credited():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "K1", "position": "K"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    assert not resolver.record_special_teams_kick(
        {"punter_player_id": "FOREIGN_P", "kick_distance": 45},
        "punt", "AWAY",
    )
    assert resolver.statlines["punts"].sum() == 0
    assert resolver.special_attribution_audit[-1]["credited_player_id"] is None


def test_empirical_punt_path_credits_punter_and_returner():
    class PuntContext(_Context):
        def choose_decision(self, state, rng):
            return "punt", "team_situation_recent", 33

    class PuntSampler(_SpecialSampler):
        def sample(self, event, team, rng):
            return {
                "event": event, "team": team, "source": "team_recent", "n": 31,
                "row": {
                    "game_id": "P1", "play_id": 10,
                    "punter_player_id": "HOME_P",
                    "kick_distance": 46,
                    "punt_returner_player_id": "AWAY_RET",
                    "return_yards": 18,
                },
            }

    context = PuntContext()
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "HOME_RB", "position": "RB"},
        {"team": "HOME", "player_id": "HOME_P", "position": "P"},
        {"team": "AWAY", "player_id": "AWAY_RET", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        context, _OutcomeIndex(pd.Series()), profiles,
        special_event_sampler=PuntSampler(),
        special_transition_index=_SpecialIndex(),
    )
    resolver(_state(), "scrimmage", np.random.default_rng(25), context)
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["HOME_P", "punts"] == 1
    assert stat.loc["HOME_P", "punt_kick_distance"] == 46
    assert stat.loc["AWAY_RET", "punt_returns"] == 1
    assert stat.loc["AWAY_RET", "punt_return_yards"] == 18


def test_punt_return_without_matchup_profile_is_not_credited_or_fatal():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET2", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    assert not resolver.record_special_teams_return(
        {"punt_returner_player_id": "HISTORICAL_RET", "return_yards": 24},
        "punt", "AWAY",
    )
    assert resolver.return_attribution_audit == [{
        "event_type": "punt", "player_id": "HISTORICAL_RET",
        "reason": "returner_not_in_matchup_profiles", "yards": 24,
    }]
    stat = resolver.statlines.set_index("player_id")
    assert stat["punt_returns"].sum() == 0
    assert stat["punt_return_yards"].sum() == 0


def test_kickoff_return_without_matchup_profile_is_not_credited_or_fatal():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET2", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    assert not resolver.record_special_teams_return(
        {"kickoff_returner_player_id": "HISTORICAL_RET", "return_yards": 31},
        "kickoff", "AWAY",
    )
    assert resolver.return_attribution_audit == [{
        "event_type": "kickoff", "player_id": "HISTORICAL_RET",
        "reason": "returner_not_in_matchup_profiles", "yards": 31,
    }]
    assert resolver.statlines["kickoff_returns"].sum() == 0


def test_kickoff_return_missing_player_id_does_not_block_game_state_attribution():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET2", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    assert not resolver.record_special_teams_return(
        {"return_yards": 18}, "kickoff", "AWAY",
    )
    assert resolver.return_attribution_audit[0]["reason"] == "missing_returner_player_id"

@pytest.mark.parametrize(
    "flag,reason,yards",
    [
        ("kickoff_fair_catch", "fair_catch", 0),
        ("kickoff_fair_catch", "fair_catch", 7),
        ("kickoff_out_of_bounds", "out_of_bounds", 0),
        ("kickoff_out_of_bounds", "out_of_bounds", 12),
        ("kickoff_touchback", "touchback", 0),
        ("kickoff_downed", "downed", 0),
    ],
)
def test_kickoff_dead_ball_outcomes_are_not_credited_as_returns(
    flag, reason, yards
):
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET1", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )

    row = {
        "kickoff_returner_player_id": "RET1",
        "return_yards": yards,
        flag: 1,
    }
    assert not resolver.record_special_teams_return(row, "kickoff", "AWAY")

    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["RET1", "kickoff_returns"] == 0
    assert stat.loc["RET1", "kickoff_return_yards"] == 0
    assert resolver.return_attribution_audit[-1]["reason"] == reason
    assert resolver.return_attribution_audit[-1]["player_id"] == "RET1"


def test_kickoff_dead_ball_flags_do_not_change_punt_return_attribution():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET1", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )

    assert resolver.record_special_teams_return(
        {
            "punt_returner_player_id": "RET1",
            "return_yards": 14,
            "kickoff_fair_catch": 1,
            "kickoff_out_of_bounds": 1,
        },
        "punt",
        "AWAY",
    )
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["RET1", "punt_returns"] == 1
    assert stat.loc["RET1", "punt_return_yards"] == 14


def test_kickoff_returner_without_yards_is_audited_not_fatal_or_credited():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET1", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )

    assert not resolver.record_special_teams_return(
        {"kickoff_returner_player_id": "RET1"},
        "kickoff", "AWAY",
    )
    assert resolver.return_attribution_audit == [{
        "event_type": "kickoff",
        "player_id": "RET1",
        "reason": "missing_return_yards",
    }]
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["RET1", "kickoff_returns"] == 0
    assert stat.loc["RET1", "kickoff_return_yards"] == 0

def test_kickoff_attribution_uses_pbp_return_yards_not_team_stat_alias():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
        {"team": "AWAY", "player_id": "RET1", "position": "WR"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )

    # kickoff_return_yards is a team/player aggregate field, not the
    # play-level nflverse PBP return-yard column. Never substitute it for
    # return_yards when crediting an individual kickoff return.
    assert not resolver.record_special_teams_return(
        {
            "kickoff_returner_player_id": "RET1",
            "kickoff_return_yards": 25,
        },
        "kickoff", "AWAY",
    )
    assert resolver.return_attribution_audit == [{
        "event_type": "kickoff",
        "player_id": "RET1",
        "reason": "missing_return_yards",
    }]
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["RET1", "kickoff_returns"] == 0
    assert stat.loc["RET1", "kickoff_return_yards"] == 0


@pytest.mark.parametrize(
    "event_type,row,position,expected_field",
    [
        ("field_goal", {"kicker_player_id": "FOREIGN_K", "kick_distance": 42,
                        "field_goal_result": "good"}, "K", "field_goals_made"),
        ("punt", {"punter_player_id": "FOREIGN_P", "kick_distance": 51},
         "P", "punts"),
    ],
)
def test_special_kick_uses_matchup_pregame_specialist_not_sampled_player(
    event_type, row, position, expected_field
):
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "HOME_SPECIALIST", "position": position},
        {"team": "AWAY", "player_id": "AWAY_SPECIALIST", "position": position},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    assert resolver.record_special_teams_kick(
        pd.Series(row), event_type, "HOME"
    )
    stat = resolver.statlines.set_index("player_id")
    assert stat.loc["HOME_SPECIALIST", expected_field] == 1
    assert stat.loc["AWAY_SPECIALIST", expected_field] == 0
    audit = resolver.special_attribution_audit[-1]
    assert audit["historical_player_id"] in {"FOREIGN_K", "FOREIGN_P"}
    assert audit["credited_player_id"] == "HOME_SPECIALIST"


def test_special_kick_without_pregame_specialist_is_unattributed_not_fatal():
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "RB1", "position": "RB"},
    ])
    resolver = EmpiricalScrimmageResolver(
        _Context(), _OutcomeIndex(pd.Series()), profiles,
    )
    assert not resolver.record_special_teams_kick(
        pd.Series({
            "kicker_player_id": "FOREIGN_K", "kick_distance": 42,
            "field_goal_result": "good",
        }),
        "field_goal", "HOME",
    )
    assert resolver.statlines["field_goal_attempts"].sum() == 0
    assert resolver.special_attribution_audit[-1]["reason"] == (
        "no_unique_pregame_matchup_specialist"
    )
