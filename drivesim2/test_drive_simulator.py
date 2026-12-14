import pytest

from game_state import GameState
from drive_simulator import DriveSimulator, PlayCaller


def make_state(**changes):
    values = {
        "home_team": "HOME",
        "away_team": "AWAY",
        "possession": "HOME",
        "yardline_100": 75,
    }
    values.update(changes)
    return GameState(**values)


class FixedCaller:
    def __init__(self, action):
        self.action = action

    def choose(self, state):
        return self.action


class FixedExecutor:
    def __init__(self, result_state):
        self.result_state = result_state
        self.calls = []

    def resolve(self, state, action):
        from play_executor import PlayResult
        self.calls.append(action)
        return PlayResult(action, "run", 4, 5, self.result_state)


def test_drive_stops_after_possession_changes():
    state = make_state(down=4, distance=8, yardline_100=50)
    after = make_state(
        possession="AWAY",
        yardline_100=50,
        down=1,
        distance=10,
        drive_id=2,
        plays_in_drive=0,
    )
    executor = FixedExecutor(after)
    result = DriveSimulator(
        executor=executor,
        caller=FixedCaller("run"),
    ).run(state)

    assert result.end_reason == "turnover"
    assert result.final_state.possession == "AWAY"
    assert len(result.plays) == 1
    assert executor.calls == ["run"]


def test_fourth_and_long_punts_and_changes_possession():
    state = make_state(down=4, distance=8, yardline_100=50)
    result = DriveSimulator(seed=2).run(
        state
    ) if False else DriveSimulator(
        caller=PlayCaller(seed=2),
    ).run(state)

    assert result.end_reason == "punt"
    assert result.final_state.possession == "AWAY"
    assert result.final_state.drive_id == state.drive_id + 1
    assert result.final_state.seconds_remaining == 894


def test_drive_stops_when_clock_expires():
    state = make_state(seconds_remaining=1)
    result = DriveSimulator(
        caller=FixedCaller("punt"),
    ).run(state)

    assert result.end_reason == "punt"
    assert result.final_state.seconds_remaining == 0


def test_invalid_max_plays_rejected():
    with pytest.raises(ValueError, match="max_plays"):
        DriveSimulator(max_plays=0)
