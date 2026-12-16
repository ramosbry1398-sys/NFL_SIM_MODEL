import pytest

from game_simulator import GameSimulator


def test_full_game_finishes_and_records_play_by_play():
    result = GameSimulator(seed=17).run("HOME", "AWAY", opening_possession="HOME")
    assert result.final_state.game_over
    assert result.final_state.period in {4, 5}
    assert result.final_state.seconds_remaining == 0 or result.final_state.period == 5
    assert result.drives > 0
    assert len(result.play_by_play) > 1
    assert result.play_by_play[-1].startswith("FINAL:")
    assert result.home_score >= 0
    assert result.away_score >= 0


def test_same_seed_produces_same_final_score_and_log():
    first = GameSimulator(seed=29).run("HOME", "AWAY", opening_possession="AWAY")
    second = GameSimulator(seed=29).run("HOME", "AWAY", opening_possession="AWAY")
    assert first.final_state == second.final_state
    assert first.play_by_play == second.play_by_play


def test_invalid_game_inputs_are_rejected():
    with pytest.raises(ValueError, match="seed"):
        GameSimulator(seed=True)
    with pytest.raises(ValueError, match="max_drives"):
        GameSimulator(max_drives=0)
    with pytest.raises(ValueError):
        GameSimulator().run("HOME", "HOME")


def test_game_log_reports_field_goal_outcomes_when_they_occur():
    results = [
        GameSimulator(seed=seed).run("HOME", "AWAY", opening_possession="HOME")
        for seed in range(1, 30)
    ]
    lines = [line for result in results for line in result.play_by_play]
    assert any("FIELD GOAL GOOD (+3)" in line for line in lines)
    assert any("FIELD GOAL MISSED" in line for line in lines)
