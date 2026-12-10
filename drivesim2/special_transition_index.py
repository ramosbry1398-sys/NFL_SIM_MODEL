"""Empirical punt and field-goal transitions paired to next live scrimmage."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from drive_decision_index import _classify, _project_pbp
    from event_transitions import EventResolution
    from game_state import GameState
except ImportError:
    from .drive_decision_index import _classify, _project_pbp
    from .event_transitions import EventResolution
    from .game_state import GameState


class SpecialTransitionError(RuntimeError):
    """Raised when a punt or field-goal sample lacks a validated continuation."""


def _fg_made(value: Any) -> bool:
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"good", "made"}:
        return True
    if normalized in {"missed", "miss", "no_good", "blocked"}:
        return False
    raise SpecialTransitionError(f"unsupported field_goal_result: {value!r}")


class EmpiricalSpecialTransitionIndex:
    """Resolve punts and field goals from observed next live scrimmage rows.

    Successful field goals proceed to the kickoff phase. Missed field goals and
    punts use the observed next live offense and field position. A blocked punt
    recovered by the kicking team can continue with the observed next down and
    distance. Return touchdowns and unsupported continuations are blocked.
    """

    def __init__(
        self,
        raw_pbp: pd.DataFrame,
        target_season: int,
        target_week: int,
        game_date: str | None = None,
    ) -> None:
        if type(target_season) is not int or type(target_week) is not int:
            raise ValueError("target_season and target_week must be integers")
        required = {
            "season", "week", "game_id", "play_id", "play_type", "posteam",
            "defteam", "return_touchdown", "yardline_100", "qtr",
            "game_seconds_remaining", "field_goal_result",
        }
        missing = required - set(raw_pbp.columns)
        if missing:
            raise SpecialTransitionError(
                f"raw_pbp missing special-transition columns: {sorted(missing)}"
            )
        frame = _project_pbp(raw_pbp, required, {"punt_attempt", "field_goal_attempt", "punt_blocked", "down", "ydstogo", "fumble_recovery_1_team", "fumble_lost"})
        frame["_season"] = pd.to_numeric(frame["season"], errors="coerce")
        frame["_week"] = pd.to_numeric(frame["week"], errors="coerce")
        frame = frame.loc[
            (frame["_season"] * 100 + frame["_week"])
            < (target_season * 100 + target_week)
        ].copy()
        if game_date is not None:
            if "game_date" not in frame:
                raise SpecialTransitionError(
                    "game_date cutoff requested but raw_pbp has no game_date"
                )
            dates = pd.to_datetime(frame["game_date"], errors="coerce").dt.date
            frame = frame.loc[dates < pd.Timestamp(game_date).date()].copy()
        if "season_type" in frame:
            frame = frame.loc[
                frame["season_type"].astype("string").str.upper().eq("REG")
            ].copy()
        frame["_play_id_num"] = pd.to_numeric(frame["play_id"], errors="coerce")
        frame = frame.loc[frame["_play_id_num"].notna()].copy()
        frame["_play_type"] = frame["play_type"].astype("string").str.lower()
        frame["_action"] = _classify(frame)
        no_play = (
            pd.to_numeric(frame["no_play"], errors="coerce").fillna(0).eq(1)
            if "no_play" in frame
            else pd.Series(False, index=frame.index)
        )
        live = frame.loc[
            frame["_action"].isin(["pass", "run"]) & ~no_play
        ].sort_values(["game_id", "_play_id_num"], kind="stable")
        self.live_by_game = {
            game_id: group.reset_index(drop=True)
            for game_id, group in live.groupby("game_id", sort=False)
        }
        punt_mask = (
            frame["_play_type"].eq("punt")
            | pd.to_numeric(
                frame.get("punt_attempt", pd.Series(0, index=frame.index)),
                errors="coerce",
            ).fillna(0).eq(1)
        )
        fg_mask = (
            frame["_play_type"].eq("field_goal")
            | pd.to_numeric(
                frame.get("field_goal_attempt", pd.Series(0, index=frame.index)),
                errors="coerce",
            ).fillna(0).eq(1)
        )
        self.transitions: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.audit = {
            "pregame_rows": int(len(frame)),
            "punt_rows": int(punt_mask.sum()),
            "field_goal_rows": int(fg_mask.sum()),
            "paired_punts": 0,
            "paired_missed_field_goals": 0,
            "made_field_goals": 0,
            "return_touchdowns_blocked": 0,
            "same_team_punt_recoveries": 0,
            "unsupported_continuations": 0,
        }
        for event_type, mask in (("punt", punt_mask), ("field_goal", fg_mask)):
            for event in frame.loc[mask].to_dict("records"):
                key = (
                    str(event["game_id"]),
                    str(float(event["_play_id_num"])),
                    event_type,
                )
                if pd.to_numeric(
                    pd.Series([event["return_touchdown"]]), errors="coerce"
                ).fillna(0).eq(1).iloc[0]:
                    if event_type == "punt":
                        self.transitions[key] = {"status": "punt_return_touchdown"}
                    else:
                        self.transitions[key] = {"status": "return_touchdown"}
                        self.audit["return_touchdowns_blocked"] += 1
                    continue
                if event_type == "field_goal":
                    try:
                        made = _fg_made(event["field_goal_result"])
                    except SpecialTransitionError:
                        self.transitions[key] = {"status": "unsupported_field_goal_result"}
                        self.audit["unsupported_continuations"] += 1
                        continue
                    if made:
                        self.transitions[key] = {"status": "made_field_goal"}
                        self.audit["made_field_goals"] += 1
                        continue
                group = self.live_by_game.get(event["game_id"])
                if group is None:
                    self.transitions[key] = {"status": "missing_next_live_play"}
                    self.audit["unsupported_continuations"] += 1
                    continue
                ids = group["_play_id_num"].to_numpy(dtype=float)
                pos = int(ids.searchsorted(float(event["_play_id_num"]), side="right"))
                if pos >= len(group):
                    self.transitions[key] = {"status": "missing_next_live_play"}
                    self.audit["unsupported_continuations"] += 1
                    continue
                nxt = group.iloc[pos]
                next_team = str(nxt.get("posteam"))
                kicking_team = str(event.get("posteam"))
                defending_team = str(event.get("defteam"))
                punt_blocked_recovery = (
                    event_type == "punt"
                    and next_team == kicking_team
                    and pd.to_numeric(
                        pd.Series([event.get("punt_blocked", 0)]),
                        errors="coerce",
                    ).fillna(0).eq(1).iloc[0]
                )
                field_goal_blocked_recovery = (
                    event_type == "field_goal"
                    and next_team == kicking_team
                    and str(event.get("field_goal_result")).strip().lower()
                    == "blocked"
                )
                recovery_team = event.get("fumble_recovery_1_team")
                punt_same_team_recovery = (
                    event_type == "punt"
                    and next_team == kicking_team
                    and not punt_blocked_recovery
                    and pd.notna(recovery_team)
                    and str(recovery_team) == kicking_team
                )
                same_team_recovery = (
                    punt_blocked_recovery
                    or field_goal_blocked_recovery
                    or punt_same_team_recovery
                )
                if next_team != defending_team and not same_team_recovery:
                    self.transitions[key] = {
                        "status": "unexpected_next_possession",
                        "next_posteam": next_team,
                    }
                    self.audit["unsupported_continuations"] += 1
                    continue
                spot = pd.to_numeric(
                    pd.Series([nxt.get("yardline_100")]), errors="coerce"
                ).iloc[0]
                if not np.isfinite(spot) or spot % 1 != 0 or not 1 <= int(spot) <= 100:
                    self.transitions[key] = {"status": "invalid_next_spot"}
                    self.audit["unsupported_continuations"] += 1
                    continue
                self.transitions[key] = {
                    "status": "paired",
                    "next_possession": next_team,
                    "next_yardline_100": int(spot),
                    "next_down": pd.to_numeric(
                        pd.Series([nxt.get("down")]), errors="coerce"
                    ).iloc[0],
                    "next_distance": pd.to_numeric(
                        pd.Series([nxt.get("ydstogo")]), errors="coerce"
                    ).iloc[0],
                    "same_team_recovery": bool(same_team_recovery),
                }
                if event_type == "punt":
                    self.audit["paired_punts"] += 1
                    if punt_same_team_recovery:
                        self.audit["same_team_punt_recoveries"] += 1
                else:
                    self.audit["paired_missed_field_goals"] += 1

    def supports(self, row: Any, event_type: str) -> bool:
        """Whether an empirical event row has a supported pregame continuation."""
        game_id = row.get("game_id")
        play_id = pd.to_numeric(pd.Series([row.get("play_id")]), errors="coerce").iloc[0]
        if pd.isna(game_id) or pd.isna(play_id) or event_type not in {"punt", "field_goal"}:
            return False
        transition = self.transitions.get((str(game_id), str(float(play_id)), event_type))
        if transition is None or transition.get("status") not in {"made_field_goal", "paired", "punt_return_touchdown"}:
            return False
        offense = row.get("posteam")
        defense = row.get("defteam")
        return bool(
            pd.notna(offense) and pd.notna(defense)
            and str(offense) != str(defense)
        )

    def resolve(
        self,
        state: GameState,
        row: Any,
        event_type: str,
        elapsed_seconds: int,
    ) -> EventResolution:
        if event_type not in {"punt", "field_goal"}:
            raise SpecialTransitionError("event_type must be punt or field_goal")
        if type(elapsed_seconds) is not int or elapsed_seconds < 0:
            raise SpecialTransitionError("elapsed_seconds must be a non-negative integer")
        game_id = row.get("game_id")
        play_id = pd.to_numeric(pd.Series([row.get("play_id")]), errors="coerce").iloc[0]
        if pd.isna(game_id) or pd.isna(play_id):
            raise SpecialTransitionError("sampled special event lacks game_id/play_id")
        key = (str(game_id), str(float(play_id)), event_type)
        transition = self.transitions.get(key)
        if transition is None:
            raise SpecialTransitionError(
                f"no pregame paired continuation for sampled {event_type}"
            )
        offense = row.get("posteam")
        defense = row.get("defteam")
        if pd.isna(offense) or pd.isna(defense) or str(offense) == str(defense):
            raise SpecialTransitionError(
                "sampled special event lacks distinct historical offense/defense roles: "
                f"event={event_type!r}, game_id={game_id!r}, play_id={play_id!r}, "
                f"posteam={offense!r}, defteam={defense!r}"
            )
        expected_opponent = (
            state.away_team if state.possession == state.home_team else state.home_team
        )
        status = transition["status"]
        if status == "punt_return_touchdown":
            return EventResolution(
                event_type="punt",
                event_team=state.possession,
                next_possession=expected_opponent,
                next_yardline_100=85,
                elapsed_seconds=min(elapsed_seconds, state.seconds_remaining),
                next_phase="try",
                points_awarded=6,
                scoring_team=expected_opponent,
                overtime_possession_completed_by=(
                    state.possession
                    if state.period == 5 and not state.overtime_second_possession_complete
                    else None
                ),
            )
        if status == "made_field_goal":
            return EventResolution(
                event_type="field_goal",
                event_team=state.possession,
                next_possession=state.possession,
                next_yardline_100=85,
                elapsed_seconds=min(elapsed_seconds, state.seconds_remaining),
                next_phase="kickoff",
                points_awarded=3,
                scoring_team=state.possession,
                overtime_possession_completed_by=(
                    state.possession
                    if state.period == 5 and not state.overtime_second_possession_complete
                    else None
                ),
            )
        if status == "return_touchdown":
            raise SpecialTransitionError("return_touchdown is unsupported for this special-event type")
        if status != "paired":
            raise SpecialTransitionError(
                f"sampled {event_type} continuation is unsupported: {status}"
            )
        if state.period == 5 and transition["same_team_recovery"]:
            raise SpecialTransitionError(
                "same-team punt/field-goal recovery in overtime requires "
                "separate kicking-play opportunity tracking"
            )
        next_possession = state.possession if transition["same_team_recovery"] else expected_opponent
        if transition["same_team_recovery"]:
            down = transition["next_down"]
            distance = transition["next_distance"]
            if pd.isna(down) or pd.isna(distance):
                raise SpecialTransitionError(
                    "same-team punt recovery lacks observed next down and distance"
                )
            return EventResolution(
                event_type=event_type,
                event_team=state.possession,
                next_possession=state.possession,
                next_yardline_100=transition["next_yardline_100"],
                elapsed_seconds=min(elapsed_seconds, state.seconds_remaining),
                next_phase="scrimmage",
                next_down=int(down),
                next_distance=int(distance),
            )
        if transition["next_possession"] != str(defense):
            raise SpecialTransitionError(
                "historical special-event continuation does not map to the defending-team role: "
                f"posteam={offense!r}, defteam={defense!r}, "
                f"observed_next_possession={transition['next_possession']!r}"
            )
        return EventResolution(
            event_type=event_type,
            event_team=state.possession,
            next_possession=next_possession,
            next_yardline_100=transition["next_yardline_100"],
            elapsed_seconds=min(elapsed_seconds, state.seconds_remaining),
            next_phase="scrimmage",
            overtime_possession_completed_by=(
                state.possession
                if (
                    state.period == 5
                    and not state.overtime_second_possession_complete
                    and next_possession != state.possession
                )
                else None
            ),
        )
