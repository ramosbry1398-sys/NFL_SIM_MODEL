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


class _FakeLoop:
    def __init__(self, context):
        self.context = context

    def run(self, home, away, seed, resolver):
        return {"home": home, "away": away, "seed": seed, "resolver": resolver}


def test_factory_connects_all_pregame_indexes_and_phase_resolvers(monkeypatch):
    monkeypatch.setattr(factory, "EmpiricalGameContext", _FakeContext)
    monkeypatch.setattr(factory, "_pregame", lambda frame, season, week: frame)
    monkeypatch.setattr(factory, "_regular_season", lambda frame: frame)
    monkeypatch.setattr(factory, "_EmpiricalOutcomeIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalTurnoverTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalKickoffTransitionIndex", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalEventSampler", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalScrimmageResolver", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalPhaseResolver", _FakeIndex)
    monkeypatch.setattr(factory, "EmpiricalGameLoop", _FakeLoop)

    raw = pd.DataFrame({"placeholder": [1]})
    profiles = pd.DataFrame([
        {"team": "HOME", "player_id": "QB1", "position": "QB"},
    ])
    bundle = factory.build_empirical_game_bundle(
        raw, profiles, 2025, 8,
        sim_config=SimConfig(recent_weeks=6, recency_decay=0.9),
        position_usage={"HOME": {"QB": {"QB": 1.0}}},
        simulation_id=3,
        min_event_sample=12,
        game_date="2025-10-01",
    )
    assert isinstance(bundle.context, _FakeContext)
    assert isinstance(bundle.outcome_index, _FakeIndex)
    assert isinstance(bundle.turnover_index, _FakeIndex)
    assert isinstance(bundle.kickoff_index, _FakeIndex)
    assert isinstance(bundle.event_sampler, _FakeIndex)
    assert isinstance(bundle.scrimmage_resolver, _FakeIndex)
    assert isinstance(bundle.resolver, _FakeIndex)
    assert bundle.loop.context is bundle.context
    result = bundle.run("HOME", "AWAY", 91)
    assert result["seed"] == 91
    assert result["resolver"] is bundle.resolver


def test_factory_rejects_inconsistent_model_recency_settings():
    with pytest.raises(ValueError, match="share recent_weeks and recency_decay"):
        factory.build_empirical_game_bundle(
            pd.DataFrame(), pd.DataFrame(), 2025, 8,
            sim_config=SimConfig(recent_weeks=6),
            game_config=GameModelConfig(recent_weeks=8),
        )
