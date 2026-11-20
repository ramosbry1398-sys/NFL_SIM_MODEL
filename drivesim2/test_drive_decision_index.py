import numpy as np
import pandas as pd
import pytest

from drive_decision_index import DriveDecisionError, EmpiricalDriveDecisionIndex


def _pbp():
    rows = []
    for week in range(1, 5):
        for team, opponent in (("HOME", "AWAY"), ("AWAY", "HOME")):
            for down, distance, field in ((1, 10, 75), (2, 5, 50), (3, 2, 20), (4, 8, 40)):
                for action in ("pass", "run", "punt", "field_goal"):
                    rows.append({
                        "season": 2025, "week": week, "posteam": team,
                        "defteam": opponent, "play_type": action,
                        "pass_attempt": int(action == "pass"),
                        "rush_attempt": int(action == "run"),
                        "punt_attempt": int(action == "punt"),
                        "field_goal_attempt": int(action == "field_goal"),
                        "down": down, "ydstogo": distance,
                        "yardline_100": field,
                        "rusher_player_id": f"{team}_RB" if action == "run" else None,
                    })
    return pd.DataFrame(rows)


def test_decision_index_samples_all_four_decision_classes_with_pregame_cutoff():
    frame = _pbp()
    target = frame.iloc[0].copy()
    target["week"] = 5
    frame = pd.concat([frame, pd.DataFrame([target])], ignore_index=True)
    index = EmpiricalDriveDecisionIndex(
        frame, target_season=2025, target_week=5,
        recent_weeks=4, min_sample=4,
    )
    assert not index.frame["_week_key"].ge(202505).any()
    actions = {
        index.choose("HOME", 4, 8, 40, np.random.default_rng(seed))[0]
        for seed in range(100)
    }
    assert actions == {"pass", "run", "punt", "field_goal"}


def test_decision_index_fails_closed_when_no_supported_pool_exists():
    frame = _pbp().query("play_type == 'punt'").head(2)
    index = EmpiricalDriveDecisionIndex(
        frame, target_season=2025, target_week=5,
        recent_weeks=4, min_sample=3,
    )
    with pytest.raises(DriveDecisionError, match="no decision pool meets min_sample"):
        index.choose("UNKNOWN", 4, 8, 40, np.random.default_rng(1))


def test_decision_index_does_not_classify_kickoffs_as_runs():
    frame = _pbp()
    kickoff = frame.iloc[0].copy()
    kickoff["play_type"] = "kickoff"
    kickoff["pass_attempt"] = 0
    kickoff["rush_attempt"] = 0
    kickoff["punt_attempt"] = 0
    kickoff["field_goal_attempt"] = 0
    kickoff["rusher_player_id"] = None
    frame = pd.concat([frame, pd.DataFrame([kickoff])], ignore_index=True)
    index = EmpiricalDriveDecisionIndex(
        frame, target_season=2025, target_week=5,
        recent_weeks=4, min_sample=4,
    )
    assert "kickoff" not in set(index.frame["_action"].astype(str))



def test_decision_index_uses_regular_season_history_only():
    frame = _pbp()
    frame["season_type"] = "REG"
    postseason = frame.iloc[[0]].copy()
    postseason["game_id"] = "POSTSEASON"
    postseason["season_type"] = "POST"
    index = EmpiricalDriveDecisionIndex(
        pd.concat([frame, postseason], ignore_index=True),
        target_season=2025, target_week=5,
        recent_weeks=4, min_sample=4,
    )
    assert "POSTSEASON" not in set(index.frame["game_id"])
    assert set(index.frame["season_type"]) == {"REG"}


def test_decision_index_excludes_no_play_penalties_and_special_teams_kickoffs():
    frame = _pbp()
    no_play = frame.iloc[0].copy()
    no_play["play_type"] = "pass"
    no_play["pass_attempt"] = 1
    no_play["no_play"] = 1
    penalty_no_play = frame.iloc[1].copy()
    penalty_no_play["play_type"] = "run"
    penalty_no_play["rush_attempt"] = 1
    penalty_no_play["penalty_no_play"] = 1
    excluded = pd.DataFrame([no_play, penalty_no_play])
    index = EmpiricalDriveDecisionIndex(
        pd.concat([frame, excluded], ignore_index=True),
        target_season=2025, target_week=5,
        recent_weeks=4, min_sample=4,
    )
    assert len(index.frame) == len(frame)



def test_decision_index_excludes_extra_point_and_two_point_tries():
    frame = _pbp()
    extra = frame.iloc[0].copy()
    extra["play_type"] = "pass"
    extra["extra_point_attempt"] = 1
    extra["pass_attempt"] = 1
    two_point = frame.iloc[1].copy()
    two_point["play_type"] = "run"
    two_point["two_point_attempt"] = 1
    two_point["rush_attempt"] = 1
    index = EmpiricalDriveDecisionIndex(
        pd.concat([frame, pd.DataFrame([extra, two_point])], ignore_index=True),
        target_season=2025, target_week=5,
        recent_weeks=4, min_sample=4,
    )
    assert len(index.frame) == len(frame)
