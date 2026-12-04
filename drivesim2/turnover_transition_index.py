"""Empirical next-live-play transitions for interceptions and lost fumbles."""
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


class TurnoverTransitionError(RuntimeError):
    """Raised when a sampled turnover has no validated observed continuation."""


class EmpiricalTurnoverTransitionIndex:
    """Pair historical turnover rows with the next live scrimmage row.

    The paired row supplies observed next possession and offense-relative spot.
    Return touchdowns, missing continuations, and unexpected possession labels
    are not converted into guessed NFL rules; they remain unsupported.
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
            "season", "week", "game_id", "play_id", "posteam", "defteam",
            "yardline_100", "interception", "fumble_lost", "return_touchdown",
        }
        missing = required - set(raw_pbp.columns)
        if missing:
            raise TurnoverTransitionError(
                f"raw_pbp missing turnover-transition columns: {sorted(missing)}"
            )
        frame = _project_pbp(raw_pbp, required)
        frame["_season"] = pd.to_numeric(frame["season"], errors="coerce")
        frame["_week"] = pd.to_numeric(frame["week"], errors="coerce")
        frame = frame.loc[
            (frame["_season"] * 100 + frame["_week"])
            < (int(target_season) * 100 + int(target_week))
        ].copy()
        if game_date is not None:
            if "game_date" not in frame:
                raise TurnoverTransitionError(
                    "game_date cutoff requested but raw_pbp has no game_date"
                )
            dates = pd.to_datetime(frame["game_date"], errors="coerce").dt.date
            frame = frame.loc[dates < pd.Timestamp(game_date).date()].copy()
        if "season_type" in frame:
            frame = frame.loc[
                frame["season_type"].astype("string").str.upper().eq("REG")
            ].copy()
        if frame.empty:
            raise TurnoverTransitionError("no pregame regular-season rows remain")

        frame["_play_id_num"] = pd.to_numeric(frame["play_id"], errors="coerce")
        if frame["_play_id_num"].isna().any():
            frame = frame.loc[frame["_play_id_num"].notna()].copy()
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

        int_flag = pd.to_numeric(frame["interception"], errors="coerce").fillna(0).eq(1)
        fum_flag = pd.to_numeric(frame["fumble_lost"], errors="coerce").fillna(0).eq(1)
        compound_flag = int_flag & fum_flag
        turnovers = frame.loc[int_flag | fum_flag].copy()
        turnovers["_compound_turnover"] = compound_flag.loc[turnovers.index].to_numpy()
        turnovers["_turnover_type"] = np.where(int_flag.loc[turnovers.index], "interception", "fumble_lost")
        self.transitions: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.audit = {
            "pregame_rows": int(len(frame)),
            "live_scrimmage_rows": int(len(live)),
            "turnover_rows": int(len(turnovers)),
            "compound_turnover_rows": int(compound_flag.sum()),
            "paired": 0,
            "return_touchdowns_blocked": 0,
            "missing_next_live_play": 0,
            "unexpected_next_possession": 0,
        }
        for event in turnovers.to_dict("records"):
            base_key = (str(event["game_id"]), str(float(event["_play_id_num"])))
            if bool(event["_compound_turnover"]):
                # Preserve compound rows as explicitly unsupported. They must
                # not be silently reclassified as either an INT or lost fumble.
                for kind in ("interception", "fumble_lost"):
                    self.transitions[(*base_key, kind)] = {
                        "status": "compound_turnover_unsupported"
                    }
                continue
            key = (*base_key, str(event["_turnover_type"]))
            if int(pd.to_numeric(pd.Series([event["return_touchdown"]]), errors="coerce").fillna(0).iloc[0]) == 1:
                self.transitions[key] = {"status": "return_touchdown"}
                self.audit["return_touchdowns_blocked"] += 1
                continue
            group = self.live_by_game.get(event["game_id"])
            if group is None:
                self.transitions[key] = {"status": "missing_next_live_play"}
                self.audit["missing_next_live_play"] += 1
                continue
            ids = group["_play_id_num"].to_numpy(dtype=float)
            pos = int(ids.searchsorted(float(event["_play_id_num"]), side="right"))
            if pos >= len(group):
                self.transitions[key] = {"status": "missing_next_live_play"}
                self.audit["missing_next_live_play"] += 1
                continue
            nxt = group.iloc[pos]
            next_team = nxt.get("posteam")
            if pd.isna(next_team) or str(next_team) != str(event["defteam"]):
                self.transitions[key] = {
                    "status": "unexpected_next_possession",
                    "next_posteam": next_team,
                    "expected_defteam": event["defteam"],
                }
                self.audit["unexpected_next_possession"] += 1
                continue
            spot = pd.to_numeric(pd.Series([nxt.get("yardline_100")]), errors="coerce").iloc[0]
            if not np.isfinite(spot) or spot % 1 != 0 or not 1 <= int(spot) <= 100:
                self.transitions[key] = {"status": "invalid_next_spot"}
                continue
            self.transitions[key] = {
                "status": "paired",
                "next_possession": str(next_team),
                "next_yardline_100": int(spot),
                "next_play_id": nxt.get("play_id"),
            }
            self.audit["paired"] += 1

    def supports(self, row: Any, event_type: str) -> bool:
        """Whether a sampled turnover has a paired historical continuation."""
        if event_type not in {"interception", "fumble_lost"}:
            return False
        game_id = row.get("game_id")
        play_id = pd.to_numeric(pd.Series([row.get("play_id")]), errors="coerce").iloc[0]
        offense = row.get("posteam")
        defense = row.get("defteam")
        if (
            pd.isna(game_id) or pd.isna(play_id)
            or pd.isna(offense) or pd.isna(defense)
            or str(offense) == str(defense)
        ):
            return False
        transition = self.transitions.get((str(game_id), str(float(play_id)), event_type))
        return bool(
            transition is not None
            and transition.get("status") == "paired"
            and transition.get("next_possession") == str(defense)
        )

    def resolve(
        self,
        state: GameState,
        row: Any,
        event_type: str,
        elapsed_seconds: int,
    ) -> EventResolution:
        if event_type not in {"interception", "fumble_lost"}:
            raise TurnoverTransitionError(
                "event_type must be interception or fumble_lost"
            )
        game_id = row.get("game_id")
        play_id = pd.to_numeric(pd.Series([row.get("play_id")]), errors="coerce").iloc[0]
        if pd.isna(game_id) or pd.isna(play_id):
            raise TurnoverTransitionError("sampled turnover lacks game_id/play_id")
        key = (str(game_id), str(float(play_id)), event_type)
        transition = self.transitions.get(key)
        if transition is None:
            raise TurnoverTransitionError(
                f"no pregame paired transition for sampled {event_type}"
            )
        status = transition["status"]
        if status != "paired":
            raise TurnoverTransitionError(
                f"sampled {event_type} continuation is unsupported: {status}"
            )
        offense = row.get("posteam")
        defense = row.get("defteam")
        expected_opponent = (
            state.away_team if state.possession == state.home_team else state.home_team
        )
        if (
            pd.isna(offense) or pd.isna(defense)
            or str(offense) == str(defense)
            or transition.get("next_possession") != str(defense)
        ):
            raise TurnoverTransitionError(
                "historical turnover continuation does not map to the defending-team role: "
                f"posteam={offense!r}, defteam={defense!r}, "
                f"observed_next_possession={transition.get('next_possession')!r}"
            )
        if type(elapsed_seconds) is not int or elapsed_seconds < 0:
            raise TurnoverTransitionError("elapsed_seconds must be a non-negative integer")
        elapsed = elapsed_seconds
        elapsed = min(elapsed, state.seconds_remaining)
        next_phase = "period_end" if elapsed >= state.seconds_remaining else "scrimmage"
        return EventResolution(
            event_type=event_type,
            event_team=state.possession,
            next_possession=expected_opponent,
            next_yardline_100=transition["next_yardline_100"],
            elapsed_seconds=elapsed,
            next_phase=next_phase,
            overtime_opportunity_completed_by=(
                state.possession
                if state.period == 5 and not state.overtime_second_possession_complete
                else None
            ),
        )
