import numpy as np
import pandas as pd
import pytest

import empirical_game_factory as factory
from drivesim2_empirical import SimConfig
from game_model_context import GameModelConfig


class _FakeContext:
    def __init__(self, raw, season, week, config):
        self.args = (raw, season, week, config)


class _FakeIndex:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.audit = {}


class _FakeEventSampler(_FakeIndex):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit = []


class _FakeScrimmageResolver(_FakeIndex):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.statlines = pd.DataFrame()
        self.audit = []
        self.sampled_rows = []
        self.special_audit = []
        self.special_attribution_audit = []
        self.reset_ids = []

    def reset(self, simulation_id=None):
        self.reset_ids.append(simulation_id)


class _FakePhaseResolver(_FakeIndex):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.try_audit = []
        self.kickoff_audit = []
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1


class _FakeLoop:
    def __init__(self, context):
        self.context = context

    def run(self, home, away, seed, resolver):
        return {"home": home, "away": away, "seed": seed, "resolver": resolver}



@pytest.mark.parametrize("missing_column", ["rush_attempt"])
def test_pregame_outcome_pool_requires_rush_attempt_before_filtering(missing_column):
    source = pd.DataFrame({
        column: [1] for column in factory._OUTCOME_POOL_REQUIRED
    }).drop(columns=[missing_column])

    with pytest.raises(ValueError, match="raw_pbp is required"):
        factory._pregame_outcome_pool(source, 2025, 8)


def test_pregame_outcome_pool_rejects_missing_play_id_without_raw_provenance(monkeypatch):
    monkeypatch.setattr(factory, "_pregame", lambda frame, season, week: frame)
    monkeypatch.setattr(factory, "_regular_season", lambda frame: frame)
    monkeypatch.setattr(factory, "_eligible_scrimmage_rows", lambda frame: frame)

    source = pd.DataFrame({
        column: [1] for column in factory._OUTCOME_POOL_REQUIRED
    }).drop(columns=["play_id"])
    with pytest.raises(ValueError, match="play_id"):
        factory._pregame_outcome_pool(source, 2025, 8)


def test_pregame_outcome_pool_preserves_play_id_when_available(monkeypatch):
    monkeypatch.setattr(factory, "_pregame", lambda frame, season, week: frame)
    monkeypatch.setattr(factory, "_regular_season", lambda frame: frame)
    monkeypatch.setattr(factory, "_eligible_scrimmage_rows", lambda frame: frame)

    source = pd.DataFrame({
        column: [1] for column in factory._OUTCOME_POOL_REQUIRED
    })
    source["play_id"] = [12345]
    result = factory._pregame_outcome_pool(source, 2025, 8)

    assert result["play_id"].tolist() == [12345]


def test_factory_connects_all_pregame_indexes_and_phase_resolvers(monkeypatch):
    monkeypatch.setattr(factory, "EmpiricalGameContext", _FakeContext)
    monkeypatch.setattr(factory, "_pregame", lambda frame, season, week: frame)
    monkeypatch.setattr(factory, "_regular_season", lambda frame: frame)
    monkeypatch.setattr(factory, "_eligible_scrimmage_rows", lambda frame: frame)
    monkeypatch.setattr(factory, "_EmpiricalOutcomeIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalTurnoverTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalKickoffTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalSpecialTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalEventSampler", _FakeEventSampler)
    monkeypatch.setattr(factory, "EmpiricalScrimmageResolver", _FakeScrimmageResolver)
    monkeypatch.setattr(factory, "EmpiricalPhaseResolver", _FakePhaseResolver)
    monkeypatch.setattr(factory, "EmpiricalGameLoop", _FakeLoop)

    raw = pd.DataFrame({"placeholder": [1]})
    scrimmage = pd.DataFrame({column: [1] for column in factory._OUTCOME_POOL_REQUIRED})
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "QB1", "position": "QB"},
        {"team": "AWAY", "player_id": "QB2", "position": "QB"},
    ])
    bundle = factory.build_empirical_game_bundle(
        raw, scrimmage, profiles, 2025, 8,
        sim_config=SimConfig(recent_weeks=6, recency_decay=0.9),
        position_usage={"HOME": {"QB": {"QB": 1.0}}},
        simulation_id=3,
        min_event_sample=12,
        game_date="2025-10-01",
    )
    assert isinstance(bundle.context, _FakeContext)
    assert isinstance(bundle.outcome_index, _FakeIndex)
    pd.testing.assert_frame_equal(bundle.outcome_index.args[0], scrimmage)
    assert isinstance(bundle.turnover_index, _FakeIndex)
    assert isinstance(bundle.kickoff_index, _FakeIndex)
    assert isinstance(bundle.special_index, _FakeIndex)
    assert isinstance(bundle.event_sampler, _FakeEventSampler)
    assert isinstance(bundle.scrimmage_resolver, _FakeScrimmageResolver)
    assert isinstance(bundle.resolver, _FakePhaseResolver)
    assert bundle.loop.context is bundle.context
    result = bundle.run("HOME", "AWAY", 91)
    assert result.simulation["seed"] == 91
    assert result.simulation["resolver"] is bundle.resolver
    assert result.statlines.empty
    assert result.scrimmage_audit.empty
    assert result.try_audit.empty
    assert result.kickoff_audit.empty
    assert result.event_sample_audit.empty
    assert result.special_audit.empty


def test_factory_rejects_inconsistent_model_recency_settings():
    with pytest.raises(ValueError, match="share recent_weeks and recency_decay"):
        factory.build_empirical_game_bundle(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 2025, 8,
            sim_config=SimConfig(recent_weeks=6),
            game_config=GameModelConfig(recent_weeks=8),
        )



def test_factory_builds_profiles_and_position_priors_from_pregame_tables(monkeypatch):
    raw = pd.DataFrame({
        "season": [2025], "week": [7], "posteam": ["HOME"],
        "game_date": ["2025-09-15"], "play_id": [1],
        "kicker_player_id": [None], "punter_player_id": [None],
    })
    scrimmage = pd.DataFrame({column: [1] for column in factory._OUTCOME_POOL_REQUIRED})
    player_games = pd.DataFrame({"player_games": [1]})
    position_week = pd.DataFrame({"position_week": [1]})
    roster = pd.DataFrame({"roster": [1]})
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "QB1", "position": "QB"},
        {"team": "AWAY", "player_id": "QB2", "position": "QB"},
    ])
    calls = {"position": []}
    monkeypatch.setattr(factory, "_pregame", lambda frame, season, week: frame)
    monkeypatch.setattr(factory, "_regular_season", lambda frame: frame)
    monkeypatch.setattr(factory, "_eligible_scrimmage_rows", lambda frame: frame)
    monkeypatch.setattr(factory, "_make_profiles", lambda *args: profiles)
    def fake_position_usage(table, team, season, week, metric, config):
        calls["position"].append((team, metric))
        return {metric: 1.0}
    monkeypatch.setattr(factory, "_position_usage", fake_position_usage)
    expected = {"bundle": "built"}
    def fake_build(*args, **kwargs):
        calls["build_args"] = (args, kwargs)
        return expected
    monkeypatch.setattr(factory, "build_empirical_game_bundle", fake_build)

    result = factory.build_empirical_game_bundle_from_tables(
        raw, scrimmage, player_games, position_week, "HOME", "AWAY", 2025, 8,
        sim_config=SimConfig(recent_weeks=6),
        pregame_roster=roster,
        simulation_id=4,
        min_event_sample=15,
        game_date="2025-10-01",
    )
    assert result is expected
    assert calls["position"] == [
        ("HOME", "targets"), ("HOME", "carries"), ("HOME", "targets"),
        ("AWAY", "targets"), ("AWAY", "carries"), ("AWAY", "targets"),
    ]
    args, kwargs = calls["build_args"]
    assert args[0] is raw
    assert args[1] is scrimmage
    assert set(args[2]["team"]) == {"HOME", "AWAY"}
    assert kwargs["simulation_id"] == 4
    assert kwargs["min_event_sample"] == 15
    assert kwargs["game_date"] == "2025-10-01"
    assert kwargs["position_usage"]["HOME"]["RB"] == {"carries": 1.0}
    assert kwargs["position_usage"]["AWAY"]["REC"] == {"targets": 1.0}


def test_factory_from_tables_rejects_same_home_and_away_team():
    with pytest.raises(ValueError, match="distinct non-empty teams"):
        factory.build_empirical_game_bundle_from_tables(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None,
            "HOME", "HOME", 2025, 8,
        )



def test_bundle_run_many_resets_each_simulation_and_reuses_indexes(monkeypatch):
    monkeypatch.setattr(factory, "EmpiricalGameContext", _FakeContext)
    monkeypatch.setattr(factory, "_pregame", lambda frame, season, week: frame)
    monkeypatch.setattr(factory, "_regular_season", lambda frame: frame)
    monkeypatch.setattr(factory, "_eligible_scrimmage_rows", lambda frame: frame)
    monkeypatch.setattr(factory, "_EmpiricalOutcomeIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalTurnoverTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalKickoffTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalSpecialTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalEventSampler", _FakeEventSampler)
    monkeypatch.setattr(factory, "EmpiricalScrimmageResolver", _FakeScrimmageResolver)
    monkeypatch.setattr(factory, "EmpiricalPhaseResolver", _FakePhaseResolver)
    monkeypatch.setattr(factory, "EmpiricalGameLoop", _FakeLoop)
    bundle = factory.build_empirical_game_bundle(
        pd.DataFrame({"x": [1]}),
        pd.DataFrame({column: [1] for column in factory._OUTCOME_POOL_REQUIRED}),
        pd.DataFrame([{"team": "HOME", "player_id": "QB1", "position": "QB"}]),
        2025, 8,
        sim_config=SimConfig(recent_weeks=6),
    )
    results = bundle.run_many("HOME", "AWAY", [11, 22, 33], first_simulation_id=5)
    assert len(results) == 3
    assert [item.simulation["seed"] for item in results] == [11, 22, 33]
    assert bundle.scrimmage_resolver.reset_ids == [5, 6, 7]
    assert bundle.resolver.reset_count == 3


def test_bundle_run_many_rejects_invalid_seed_inputs():
    bundle = factory.EmpiricalGameBundle(
        context=None, loop=None, resolver=None, scrimmage_resolver=None,
        outcome_index=None, turnover_index=None, kickoff_index=None,
        special_index=None, event_sampler=None,
    )
    with pytest.raises(ValueError, match="non-empty list or tuple"):
        bundle.run_many("HOME", "AWAY", [])
    with pytest.raises(ValueError, match="every seed"):
        bundle.run_many("HOME", "AWAY", [1, "bad"])



def test_restore_rush_attempt_from_raw_uses_exact_shared_source_fields():
    scrimmage = pd.DataFrame({
        "season": [2024, 2024],
        "week": [3, 3],
        "game_id": ["G1", "G1"],
        "game_date": ["2024-09-15", "2024-09-15"],
        "posteam": ["HOME", "HOME"],
        "defteam": ["AWAY", "AWAY"],
        "play_type": ["run", "run"],
        "down": [1.0, 2.0],
        "ydstogo": [10.0, 4.0],
        "yardline_100": [50.0, 46.0],
        "rusher_player_id": ["RB1", "RB2"],
        "rushing_yards": [4.0, 2.0],
    })
    raw = scrimmage.copy()
    raw["play_id"] = [101.0, 102.0]
    raw["rush_attempt"] = [1, 0]

    restored = factory._restore_rush_attempt_from_raw(scrimmage, raw)

    assert restored["rush_attempt"].tolist() == [1, 0]
    assert restored["play_id"].tolist() == [101.0, 102.0]
    assert restored.drop(columns=["rush_attempt", "play_id"]).equals(scrimmage)


def test_restore_rush_attempt_from_raw_fails_on_ambiguous_source_flags():
    scrimmage = pd.DataFrame({
        "season": [2024],
        "week": [3],
        "game_id": ["G1"],
        "game_date": ["2024-09-15"],
        "posteam": ["HOME"],
        "defteam": ["AWAY"],
        "play_type": ["run"],
        "down": [1.0],
        "ydstogo": [10.0],
        "yardline_100": [50.0],
        "rusher_player_id": ["RB1"],
        "rushing_yards": [4.0],
    })
    raw = pd.concat([scrimmage, scrimmage], ignore_index=True)
    raw["play_id"] = [101.0, 101.0]
    raw["rush_attempt"] = [0, 1]

    with pytest.raises(ValueError, match="partially represented"):
        factory._restore_rush_attempt_from_raw(scrimmage, raw)


def test_restore_rush_attempt_from_raw_fails_on_unmatched_scrimmage_row():
    scrimmage = pd.DataFrame({
        "season": [2024],
        "week": [3],
        "game_id": ["G1"],
        "game_date": ["2024-09-15"],
        "posteam": ["HOME"],
        "defteam": ["AWAY"],
        "play_type": ["run"],
        "down": [1.0],
        "ydstogo": [10.0],
        "yardline_100": [50.0],
        "rusher_player_id": ["RB1"],
        "rushing_yards": [4.0],
    })
    raw = scrimmage.iloc[0:0].copy()
    raw["play_id"] = pd.Series(dtype="float64")
    raw["rush_attempt"] = pd.Series(dtype="int64")

    with pytest.raises(ValueError, match="did not match raw PBP"):
        factory._restore_rush_attempt_from_raw(scrimmage, raw)




def test_restore_play_id_maps_complete_duplicate_keys_by_stable_occurrence_order():
    scrimmage = pd.DataFrame({
        "season": [2024, 2024], "week": [3, 3], "game_id": ["G1", "G1"],
        "game_date": ["2024-09-15", "2024-09-15"], "posteam": ["HOME", "HOME"],
        "defteam": ["AWAY", "AWAY"], "play_type": ["pass", "pass"],
        "down": [1.0, 1.0], "ydstogo": [10.0, 10.0],
        "yardline_100": [50.0, 50.0], "passer_player_id": ["QB1", "QB1"],
        "yards_gained": [8.0, 8.0],
    })
    raw = scrimmage.copy()
    raw["play_id"] = [101.0, 102.0]
    raw["rush_attempt"] = [0, 0]

    restored = factory._restore_rush_attempt_from_raw(scrimmage, raw)

    assert restored["play_id"].tolist() == [101.0, 102.0]
    assert restored["rush_attempt"].tolist() == [0, 0]



def test_restore_play_id_uses_preserved_filtered_raw_row_index():
    raw = pd.DataFrame({
        "season": [2024, 2024], "week": [3, 3], "game_id": ["G1", "G1"],
        "game_date": ["2024-09-15", "2024-09-15"], "posteam": ["HOME", "HOME"],
        "defteam": ["AWAY", "AWAY"], "play_type": ["pass", "pass"],
        "down": [1.0, 1.0], "ydstogo": [10.0, 10.0],
        "yardline_100": [50.0, 50.0], "passer_player_id": ["QB1", "QB1"],
        "yards_gained": [8.0, 8.0], "play_id": [101.0, 102.0],
        "rush_attempt": [0, 0],
    }, index=[10, 11])
    scrimmage = raw.iloc[[1]].drop(columns=["play_id", "rush_attempt"])

    restored = factory._restore_rush_attempt_from_raw(scrimmage, raw)

    assert restored["play_id"].tolist() == [102.0]
    assert restored["rush_attempt"].tolist() == [0]



def test_restore_ignores_conflicting_raw_keys_absent_from_enriched_pool():
    enriched = pd.DataFrame({
        "season": [2024], "week": [3], "game_id": ["G1"],
        "game_date": ["2024-09-15"], "posteam": ["HOME"],
        "defteam": ["AWAY"], "play_type": ["pass"], "down": [1.0],
        "ydstogo": [10.0], "yardline_100": [50.0],
        "passer_player_id": ["QB1"], "yards_gained": [8.0],
    })
    unrelated = enriched.copy()
    unrelated["game_id"] = "G2"
    raw = pd.concat([enriched, unrelated, unrelated], ignore_index=True)
    raw["play_id"] = [101.0, 201.0, 202.0]
    raw["rush_attempt"] = [0, 0, 0]

    restored = factory._restore_rush_attempt_from_raw(enriched, raw)

    assert restored["play_id"].tolist() == [101.0]
    assert restored["rush_attempt"].tolist() == [0]


def test_restore_play_id_fails_when_shared_source_key_is_ambiguous():
    scrimmage = pd.DataFrame({
        "season": [2024], "week": [3], "game_id": ["G1"],
        "game_date": ["2024-09-15"], "posteam": ["HOME"],
        "defteam": ["AWAY"], "play_type": ["pass"], "down": [1.0],
        "ydstogo": [10.0], "yardline_100": [50.0],
        "passer_player_id": ["QB1"], "yards_gained": [8.0],
    })
    raw = pd.concat([scrimmage, scrimmage], ignore_index=True)
    raw["play_id"] = [101.0, 102.0]
    raw["rush_attempt"] = [0, 0]
    with pytest.raises(ValueError, match="partially represented"):
        factory._restore_rush_attempt_from_raw(scrimmage, raw)



def test_restore_occurrence_merge_preserves_enriched_columns_and_row_order():
    scrimmage = pd.DataFrame({
        "season": [2024, 2024],
        "week": [3, 3],
        "game_id": ["G1", "G1"],
        "game_date": ["2024-09-15", "2024-09-15"],
        "posteam": ["HOME", "HOME"],
        "defteam": ["AWAY", "AWAY"],
        "play_type": ["pass", "pass"],
        "down": [1.0, 1.0],
        "ydstogo": [10.0, 10.0],
        "yardline_100": [50.0, 50.0],
        "passer_player_id": ["QB1", "QB1"],
        "yards_gained": [8.0, 8.0],
        "enriched_marker": ["first", "second"],
    })
    raw = scrimmage.copy()
    raw["play_id"] = [101.0, 102.0]
    raw["rush_attempt"] = [0, 0]

    restored = factory._restore_rush_attempt_from_raw(scrimmage, raw)

    assert restored["play_id"].tolist() == [101.0, 102.0]
    assert restored["enriched_marker"].tolist() == ["first", "second"]
    assert restored["rush_attempt"].tolist() == [0, 0]


def test_pregame_specialist_profiles_exclude_target_game_and_select_latest_pregame():
    raw = pd.DataFrame([
        {"season": 2024, "week": 18, "posteam": "HOME",
         "game_date": "2025-01-05", "play_id": 20,
         "kicker_player_id": "OLD_K", "punter_player_id": "OLD_P"},
        {"season": 2025, "week": 10, "posteam": "HOME",
         "game_date": "2025-11-09", "play_id": 30,
         "kicker_player_id": "HOME_K", "punter_player_id": "HOME_P"},
        {"season": 2025, "week": 11, "posteam": "HOME",
         "game_date": "2025-11-16", "play_id": 40,
         "kicker_player_id": "TARGET_K", "punter_player_id": "TARGET_P"},
        {"season": 2025, "week": 10, "posteam": "AWAY",
         "game_date": "2025-11-09", "play_id": 31,
         "kicker_player_id": "AWAY_K", "punter_player_id": "AWAY_P"},
    ])
    result = factory._pregame_specialist_profiles(
        raw, "HOME", "AWAY", 2025, 11, game_date="2025-11-16"
    )
    selected = {
        (row.team, row.position): row.player_id
        for row in result.itertuples(index=False)
    }
    assert selected == {
        ("HOME", "K"): "HOME_K",
        ("HOME", "P"): "HOME_P",
        ("AWAY", "K"): "AWAY_K",
        ("AWAY", "P"): "AWAY_P",
    }


def test_specialist_profile_merge_rejects_conflicting_team_identity():
    profiles = pd.DataFrame([
        {"team": "AWAY", "player_id": "K1", "position": "WR"},
    ])
    specialists = pd.DataFrame([
        {"team": "HOME", "player_id": "K1", "position": "K"},
    ])
    with pytest.raises(ValueError, match="conflicting pregame team profiles"):
        factory._merge_specialist_profiles(profiles, specialists)
