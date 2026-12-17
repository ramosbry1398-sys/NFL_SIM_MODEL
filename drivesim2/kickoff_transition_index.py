"""Empirical kickoff continuation from kickoff row to next live scrimmage."""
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


class KickoffTransitionError(RuntimeError):
    """Raised when a kickoff sample lacks a validated next-scrimmage continuation."""


class EmpiricalKickoffTransitionIndex:
    """Pair pregame kickoff rows with the next live scrimmage row.

    The paired historical rows validate the receiver role and field position.
    The historical team abbreviation is never copied into the simulated game;
    the receiver role maps to the simulated opponent. Same-team recoveries are
    blocked. A missing own-recovery flag is inferred as non-own recovery only
    when explicit team roles and the next live possession agree.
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
            "return_touchdown", "own_kickoff_recovery", "yardline_100", "qtr", "game_seconds_remaining",
        }
        missing = required - set(raw_pbp.columns)
        if missing:
            raise KickoffTransitionError(
                f"raw_pbp missing kickoff-transition columns: {sorted(missing)}"
            )
        frame = _project_pbp(raw_pbp, required, {"kickoff_attempt", "safety", "defteam"})
        frame["_season"] = pd.to_numeric(frame["season"], errors="coerce")
        frame["_week"] = pd.to_numeric(frame["week"], errors="coerce")
        frame = frame.loc[
            (frame["_season"] * 100 + frame["_week"])
            < (target_season * 100 + target_week)
        ].copy()
        if game_date is not None:
            if "game_date" not in frame:
                raise KickoffTransitionError(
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
        kickoffs = frame.loc[
            frame["_play_type"].eq("kickoff")
            | (
                pd.to_numeric(
                    frame.get("kickoff_attempt", pd.Series(0, index=frame.index)),
                    errors="coerce",
                ).fillna(0).eq(1)
            )
        ].copy()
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
        # nflverse represents safety restarts as ordinary KICK_OFF rows.
        # safety.defteam scored and receives; safety.posteam conceded and kicks.
        self.free_kick_keys: set[tuple[str, str]] = set()
        self.free_kick_pair_audit = {
            "safety_rows": 0, "paired": 0, "team_mapping_mismatch": 0,
            "missing_following_kickoff": 0, "intervening_live_play": 0,
        }
        if {"safety", "defteam"}.issubset(frame.columns):
            ordered = frame.sort_values(["game_id", "_play_id_num"], kind="stable")
            for game_id, game_rows in ordered.groupby("game_id", sort=False):
                records = game_rows.to_dict("records")
                kickoff_records = [
                    r for r in records
                    if str(r.get("_play_type", "")).lower() == "kickoff"
                    or pd.to_numeric(pd.Series([r.get("kickoff_attempt")]), errors="coerce").fillna(0).eq(1).iloc[0]
                ]
                for safety_row in records:
                    if pd.to_numeric(pd.Series([safety_row.get("safety")]), errors="coerce").fillna(0).iloc[0] != 1:
                        continue
                    self.free_kick_pair_audit["safety_rows"] += 1
                    safety_play = float(safety_row["_play_id_num"])
                    following = [r for r in kickoff_records if float(r["_play_id_num"]) > safety_play]
                    if not following:
                        self.free_kick_pair_audit["missing_following_kickoff"] += 1
                        continue
                    kick = following[0]
                    intervening = [
                        r for r in records
                        if safety_play < float(r["_play_id_num"]) < float(kick["_play_id_num"])
                        and r.get("_action") in {"pass", "run"}
                        and pd.to_numeric(pd.Series([r.get("no_play")]), errors="coerce").fillna(0).iloc[0] != 1
                    ]
                    if intervening:
                        self.free_kick_pair_audit["intervening_live_play"] += 1
                        continue
                    if (
                        pd.isna(safety_row.get("defteam")) or pd.isna(safety_row.get("posteam"))
                        or pd.isna(kick.get("posteam")) or pd.isna(kick.get("defteam"))
                        or str(safety_row.get("defteam")) != str(kick.get("posteam"))
                        or str(safety_row.get("posteam")) != str(kick.get("defteam"))
                    ):
                        self.free_kick_pair_audit["team_mapping_mismatch"] += 1
                        continue
                    self.free_kick_keys.add((str(game_id), str(float(kick["_play_id_num"]))))
                    self.free_kick_pair_audit["paired"] += 1

        self.transitions: dict[tuple[str, str], dict[str, Any]] = {}
        self.audit = {
            "pregame_rows": int(len(frame)),
            "kickoff_rows": int(len(kickoffs)),
            "paired": 0,
            "return_touchdowns_blocked": 0,
            "return_touchdowns_supported": 0,
            "missing_next_live_play": 0,
            "invalid_next_spot": 0,
            "unexpected_next_possession": 0,
            "own_kickoff_recoveries_blocked": 0,
            "own_kickoff_recovery_flag_missing": 0,
            "own_kickoff_recovery_inferred_from_next_possession": 0,
            "own_kickoff_recovery_missing_unresolved": 0,
            "kickoff_posteam_missing": 0,
        }
        for event in kickoffs.to_dict("records"):
            key = (str(event["game_id"]), str(float(event["_play_id_num"])))
            if pd.to_numeric(
                pd.Series([event["return_touchdown"]]), errors="coerce"
            ).fillna(0).eq(1).iloc[0]:
                own_recovery = pd.to_numeric(
                    pd.Series([event.get("own_kickoff_recovery")]),
                    errors="coerce",
                ).iloc[0]
                receiving_team = event.get("posteam")
                kicking_team = event.get("defteam")
                if (
                    own_recovery == 0
                    and pd.notna(receiving_team)
                    and pd.notna(kicking_team)
                    and str(receiving_team) != str(kicking_team)
                ):
                    self.transitions[key] = {
                        "status": "kickoff_return_touchdown",
                        "receiving_team": str(receiving_team),
                    }
                    self.audit["return_touchdowns_supported"] += 1
                else:
                    self.transitions[key] = {"status": "unsupported_return_touchdown_roles"}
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
            spot = pd.to_numeric(
                pd.Series([nxt.get("yardline_100")]), errors="coerce"
            ).iloc[0]
            if not np.isfinite(spot) or spot % 1 != 0 or not 1 <= int(spot) <= 100:
                self.transitions[key] = {"status": "invalid_next_spot"}
                self.audit["invalid_next_spot"] += 1
                continue
            self.transitions[key] = {
                "status": "paired",
                "kickoff_play_id": int(event["_play_id_num"]),
                "next_live_play_id": int(nxt["_play_id_num"]),
                "kickoff_posteam": None if pd.isna(event.get("posteam")) else str(event.get("posteam")),
                "kickoff_defteam": None if pd.isna(event.get("defteam")) else str(event.get("defteam")),
                "kickoff_return_team": None if pd.isna(event.get("return_team")) else str(event.get("return_team")),
                "next_possession": str(nxt["posteam"]),
                "next_yardline_100": int(spot),
                "kickoff_qtr": pd.to_numeric(
                    pd.Series([event.get("qtr")]), errors="coerce"
                ).iloc[0],
                "kickoff_clock": pd.to_numeric(
                    pd.Series([event.get("game_seconds_remaining")]), errors="coerce"
                ).iloc[0],
                "next_qtr": pd.to_numeric(
                    pd.Series([nxt.get("qtr")]), errors="coerce"
                ).iloc[0],
                "next_clock": pd.to_numeric(
                    pd.Series([nxt.get("game_seconds_remaining")]), errors="coerce"
                ).iloc[0],
            }
            # Historical team IDs identify source-game roles only; never copy
            # them into the simulated matchup. Explicit own-recovery flags block
            # the event. If the flag is missing, accept only a corroborated
            # receiving-team continuation; unresolved cases remain blocked.
            own_recovery_value = pd.to_numeric(
                pd.Series([event.get("own_kickoff_recovery")]),
                errors="coerce",
            ).iloc[0]
            # nflverse kickoff posteam identifies the receiving team;
            # defteam identifies the kicking team.
            historical_kicking_team = event.get("defteam")
            historical_receiving_team = event.get("posteam")
            if pd.isna(own_recovery_value) or own_recovery_value not in (0, 1):
                self.audit["own_kickoff_recovery_flag_missing"] += 1
                # A missing flag can be resolved only when both historical
                # team roles are explicit and the next live offense matches
                # the receiving team (and not the kicking team). This is
                # independent of returner/yardage attribution.
                if (
                    pd.notna(historical_receiving_team)
                    and pd.notna(historical_kicking_team)
                    and str(historical_receiving_team) != str(historical_kicking_team)
                    and pd.notna(nxt.get("posteam"))
                    and str(historical_receiving_team) == str(nxt.get("posteam"))
                ):
                    self.audit["own_kickoff_recovery_inferred_from_next_possession"] += 1
                    self.audit["paired"] += 1
                elif (
                    pd.notna(historical_kicking_team)
                    and pd.notna(nxt.get("posteam"))
                    and str(historical_kicking_team) == str(nxt.get("posteam"))
                ):
                    self.transitions[key] = {
                        **self.transitions[key],
                        "status": "unsupported_same_team_recovery",
                    }
                    self.audit["own_kickoff_recovery_missing_unresolved"] += 1
                    self.audit["unexpected_next_possession"] += 1
                else:
                    self.transitions[key] = {
                        **self.transitions[key],
                        "status": "unsupported_missing_own_kickoff_recovery_flag",
                    }
                    self.audit["own_kickoff_recovery_missing_unresolved"] += 1
                    self.audit["unexpected_next_possession"] += 1
            elif int(own_recovery_value) == 1:
                self.transitions[key] = {
                    **self.transitions[key],
                    "status": "unsupported_own_kickoff_recovery",
                }
                self.audit["own_kickoff_recoveries_blocked"] += 1
                self.audit["unexpected_next_possession"] += 1
            elif pd.isna(historical_receiving_team):
                self.audit["kickoff_posteam_missing"] += 1
                if (
                    pd.notna(historical_kicking_team)
                    and str(historical_kicking_team) == str(nxt.get("posteam"))
                ):
                    self.transitions[key] = {
                        **self.transitions[key],
                        "status": "unsupported_same_team_recovery",
                    }
                    self.audit["unexpected_next_possession"] += 1
                else:
                    self.audit["paired"] += 1
            elif (
                pd.notna(historical_kicking_team)
                and str(historical_kicking_team) == str(nxt.get("posteam"))
            ):
                self.transitions[key] = {
                    **self.transitions[key],
                    "status": "unsupported_same_team_recovery",
                }
                self.audit["unexpected_next_possession"] += 1
            elif (
                pd.isna(nxt.get("posteam"))
                or str(historical_receiving_team) != str(nxt.get("posteam"))
            ):
                self.transitions[key] = {
                    **self.transitions[key],
                    "status": "unsupported_receiver_possession_mismatch",
                }
                self.audit["unexpected_next_possession"] += 1
            else:
                self.audit["paired"] += 1

    def supports(self, row: Any) -> bool:
        """Whether a sampled kickoff has a validated pregame continuation."""
        game_id = row.get("game_id")
        play_id = pd.to_numeric(pd.Series([row.get("play_id")]), errors="coerce").iloc[0]
        if pd.isna(game_id) or pd.isna(play_id):
            return False
        transition = self.transitions.get((str(game_id), str(float(play_id))))
        return bool(transition is not None and transition.get("status") in {"paired", "kickoff_return_touchdown"})

    def supports_free_kick(self, row: Any) -> bool:
        """Whether a kickoff is paired to a pregame safety restart."""
        game_id = row.get("game_id")
        play_id = pd.to_numeric(pd.Series([row.get("play_id")]), errors="coerce").iloc[0]
        if pd.isna(game_id) or pd.isna(play_id):
            return False
        key = (str(game_id), str(float(play_id)))
        return key in self.free_kick_keys and self.supports(row)

    def resolve(
        self, state: GameState, row: Any, event_type: str = "kickoff"
    ) -> EventResolution:
        if event_type not in {"kickoff", "free_kick"}:
            raise KickoffTransitionError(f"unsupported kickoff event_type: {event_type!r}")
        if event_type == "free_kick" and not self.supports_free_kick(row):
            raise KickoffTransitionError("sampled kickoff is not a validated safety free-kick restart")
        game_id = row.get("game_id")
        play_id = pd.to_numeric(pd.Series([row.get("play_id")]), errors="coerce").iloc[0]
        if pd.isna(game_id) or pd.isna(play_id):
            raise KickoffTransitionError("sampled kickoff lacks game_id/play_id")
        key = (str(game_id), str(float(play_id)))
        transition = self.transitions.get(key)
        if transition is None:
            raise KickoffTransitionError("no pregame paired continuation for sampled kickoff")
        status = transition["status"]
        expected_receiving_team = (
            state.away_team if state.possession == state.home_team else state.home_team
        )
        if status == "kickoff_return_touchdown":
            return EventResolution(
                event_type=event_type,
                event_team=state.possession,
                next_possession=expected_receiving_team,
                next_yardline_100=85,
                elapsed_seconds=0,
                next_phase="try",
                points_awarded=6,
                scoring_team=expected_receiving_team,
            )
        if status != "paired":
            raise KickoffTransitionError(
                f"sampled kickoff continuation is unsupported: {status}; "
                f"sampled_game_id={game_id!r}, "
                f"kickoff_play_id={transition.get('kickoff_play_id')!r}, "
                f"next_live_play_id={transition.get('next_live_play_id')!r}, "
                f"kickoff_posteam={transition.get('kickoff_posteam')!r}, "
                f"observed_next_possession={transition.get('next_possession')!r}"
            )
        # The historical continuation was validated against its own kickoff
        # team during index construction. Map the receiver ROLE to this game's
        # opponent; historical NFL team abbreviations must never enter GameState.
        kick_qtr = transition["kickoff_qtr"]
        next_qtr = transition["next_qtr"]
        kick_clock = transition["kickoff_clock"]
        next_clock = transition["next_clock"]
        if pd.isna(kick_qtr) or pd.isna(next_qtr) or pd.isna(kick_clock) or pd.isna(next_clock):
            raise KickoffTransitionError("kickoff sequence lacks period/clock values")
        if int(kick_qtr) == int(next_qtr):
            observed_elapsed = float(kick_clock) - float(next_clock)
            if observed_elapsed < 0:
                raise KickoffTransitionError("same-period kickoff clock moved backwards")
            elapsed = min(int(round(observed_elapsed)), state.seconds_remaining)
        else:
            elapsed = state.seconds_remaining
        next_phase = "scrimmage"
        return EventResolution(
            event_type=event_type,
            event_team=state.possession,
            next_possession=expected_receiving_team,
            next_yardline_100=transition["next_yardline_100"],
            elapsed_seconds=elapsed,
            next_phase=next_phase,
        )
