"""Bridge empirical situation decisions and player outcome pools to game state."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

try:
    from drivesim2_empirical import (
        _choose_role_player, _new_player_stats, _receiver_yard_factor,
        _flag, _num,
    )
    from game_model_context import EmpiricalGameContext
    from game_state import GameState
    from scrimmage_outcome_adapter import resolve_scrimmage_outcome
except ImportError:
    from .drivesim2_empirical import (
        _choose_role_player, _new_player_stats, _receiver_yard_factor,
        _flag, _num,
    )
    from .game_model_context import EmpiricalGameContext
    from .game_state import GameState
    from .scrimmage_outcome_adapter import resolve_scrimmage_outcome


class EmpiricalResolverError(RuntimeError):
    """Raised when the shared loop requests an unsupported resolver phase/action."""


@dataclass(frozen=True)
class ScrimmageSampleAudit:
    event_index: int
    team: str
    opponent: str
    action: str
    player_id: str
    decision_source: str
    decision_n: int
    outcome_source: str
    outcome_n: int
    clock_source: str
    clock_n: int
    elapsed_seconds: int
    rejected_turnover_candidates: int = 0


@dataclass(frozen=True)
class SpecialSampleAudit:
    event_index: int
    team: str
    event_type: str
    decision_source: str
    decision_n: int
    outcome_source: str
    outcome_n: int
    clock_source: str
    clock_n: int
    elapsed_seconds: int
    rejected_unsupported: int = 0


class EmpiricalScrimmageResolver:
    """Resolve pass/run decisions using the same pregame empirical indexes.

    Special-team actions and non-scrimmage phases deliberately remain separate
    until their field-position and possession semantics are validated.
    """

    def __init__(
        self,
        context: EmpiricalGameContext,
        outcome_index: Any,
        player_profiles: pd.DataFrame,
        position_usage: dict[str, dict[str, dict[str, float]]] | None = None,
        simulation_id: int = 0,
        receiver_efficiency_shrinkage: float = 20.0,
        turnover_index: Any | None = None,
        special_event_sampler: Any | None = None,
        special_transition_index: Any | None = None,
    ) -> None:
        required = {"team", "player_id", "position"}
        missing = required - set(player_profiles.columns)
        if missing:
            raise ValueError(f"player_profiles missing columns: {sorted(missing)}")
        self.context = context
        self.outcome_index = outcome_index
        self.turnover_index = turnover_index
        self.special_event_sampler = special_event_sampler
        self.special_transition_index = special_transition_index
        self.player_profiles = player_profiles.copy()
        if type(simulation_id) is not int or simulation_id < 0:
            raise ValueError("simulation_id must be a non-negative integer")
        if not np.isfinite(receiver_efficiency_shrinkage) or receiver_efficiency_shrinkage < 0:
            raise ValueError("receiver_efficiency_shrinkage must be finite and non-negative")
        self.position_usage = position_usage or {}
        self.simulation_id = simulation_id
        self.receiver_efficiency_shrinkage = float(receiver_efficiency_shrinkage)
        self.audit: list[ScrimmageSampleAudit] = []
        self.special_audit: list[SpecialSampleAudit] = []
        self.return_attribution_audit: list[dict[str, Any]] = []
        self.special_attribution_audit: list[dict[str, Any]] = []
        self.sampled_rows: list[dict[str, Any]] = []
        self._stats = {
            str(row["player_id"]): _new_player_stats(row, simulation_id)
            for _, row in self.player_profiles.iterrows()
        }

    def reset(self, simulation_id: int | None = None) -> None:
        """Clear per-game outputs and optionally assign a new simulation ID."""
        if simulation_id is not None:
            if type(simulation_id) is not int or simulation_id < 0:
                raise ValueError("simulation_id must be a non-negative integer")
            self.simulation_id = simulation_id
        self.audit.clear()
        self.special_audit.clear()
        self.return_attribution_audit.clear()
        self.special_attribution_audit.clear()
        self.sampled_rows.clear()
        self._stats = {
            str(row["player_id"]): _new_player_stats(row, self.simulation_id)
            for _, row in self.player_profiles.iterrows()
        }

    @property
    def statlines(self) -> pd.DataFrame:
        """Current player statlines, including zero-volume matchup profiles."""
        return pd.DataFrame(list(self._stats.values()))

    def record_special_teams_return(
        self,
        row: Any,
        event_type: str,
        expected_return_team: str,
    ) -> bool:
        """Credit a return only from an explicit returner ID and dedicated yards field.

        Touchbacks and non-return plays have neither field and add no return.
        A populated return yardage without a returner, a missing yardage value
        for an identified returner, or a returner outside the receiving team
        fails closed rather than fabricating a player attribution.
        """
        if event_type not in {"kickoff", "punt"}:
            raise EmpiricalResolverError(
                "special-teams return type must be kickoff or punt"
            )
        # Kickoff flags describe dead-ball outcomes, not player returns. Keep
        # these rows eligible for the transition index (which supplies the
        # observed next scrimmage spot), but never attribute return volume.
        if event_type == "kickoff":
            non_return_flags = (
                ("kickoff_fair_catch", "fair_catch"),
                ("kickoff_out_of_bounds", "out_of_bounds"),
                ("kickoff_touchback", "touchback"),
                ("kickoff_downed", "downed"),
            )
            flagged = [
                reason for column, reason in non_return_flags
                if _flag(row, column)
            ]
            if flagged:
                self.return_attribution_audit.append({
                    "event_type": event_type,
                    "player_id": (
                        str(row.get("kickoff_returner_player_id")).strip()
                        if row.get("kickoff_returner_player_id") is not None
                        and not pd.isna(row.get("kickoff_returner_player_id"))
                        and str(row.get("kickoff_returner_player_id")).strip()
                        else None
                    ),
                    "reason": "+".join(flagged),
                })
                return False

        id_column = f"{event_type}_returner_player_id"
        yards_column = "return_yards"
        player_value = row.get(id_column)
        yards_value = row.get(yards_column)
        has_player = player_value is not None and not pd.isna(player_value) and str(player_value).strip() != ""
        has_yards = yards_value is not None and not pd.isna(yards_value)

        if not has_yards:
            if event_type == "kickoff":
                if has_player:
                    self.return_attribution_audit.append({
                        "event_type": event_type,
                        "player_id": str(player_value).strip(),
                        "reason": "missing_return_yards",
                    })
                return False
            if has_player:
                raise EmpiricalResolverError(
                    f"{id_column} is present but {yards_column} is missing"
                )
            return False
        try:
            numeric_yards = float(yards_value)
        except (TypeError, ValueError):
            raise EmpiricalResolverError(f"{yards_column} is not numeric") from None
        if not np.isfinite(numeric_yards) or numeric_yards < 0 or numeric_yards % 1 != 0:
            raise EmpiricalResolverError(
                f"{yards_column} must be a finite non-negative integer"
            )
        if not has_player:
            if event_type == "kickoff":
                if numeric_yards > 0:
                    self.return_attribution_audit.append({
                        "event_type": event_type,
                        "player_id": None,
                        "reason": "missing_returner_player_id",
                        "yards": int(numeric_yards),
                    })
                return False
            if numeric_yards != 0:
                raise EmpiricalResolverError(
                    f"{yards_column} has return yardage without {id_column}"
                )
            return False

        player_id = str(player_value).strip()
        if player_id not in self._stats:
            # League-backoff event samples can carry a returner from an
            # unrelated historical team. Preserve the play/field transition,
            # but never add or credit that foreign player in this matchup.
            # This applies equally to kickoff and punt return attribution.
            self.return_attribution_audit.append({
                "event_type": event_type,
                "player_id": player_id,
                "reason": "returner_not_in_matchup_profiles",
                "yards": int(numeric_yards),
            })
            return False
        if (
            not np.isfinite(numeric_yards)
            or numeric_yards < 0
            or numeric_yards % 1 != 0
        ):
            raise EmpiricalResolverError(
                f"{yards_column} must be a finite non-negative integer"
            )
        stats = self._stats[player_id]
        if str(stats["team"]) != str(expected_return_team):
            raise EmpiricalResolverError(
                f"returner team mismatch: player={player_id!r}, "
                f"player_team={stats['team']!r}, expected={expected_return_team!r}"
            )
        stats[f"{event_type}_returns"] += 1
        stats[f"{event_type}_return_yards"] += int(numeric_yards)
        return True

    def record_special_teams_kick(
        self,
        row: Any,
        event_type: str,
        expected_kicking_team: str,
    ) -> bool:
        """Credit the matchup team's pregame specialist, never the sampled-row ID."""
        if event_type not in {"field_goal", "punt"}:
            raise EmpiricalResolverError(
                "special-teams kick type must be field_goal or punt"
            )
        distance_value = row.get("kick_distance")
        if distance_value is None or pd.isna(distance_value):
            raise EmpiricalResolverError("special-teams event is missing kick_distance")
        try:
            distance = float(distance_value)
        except (TypeError, ValueError):
            raise EmpiricalResolverError("kick_distance is not numeric") from None
        if not np.isfinite(distance) or distance < 0 or distance % 1 != 0:
            raise EmpiricalResolverError(
                "kick_distance must be a finite non-negative integer"
            )

        if event_type == "field_goal":
            result_value = row.get("field_goal_result")
            if result_value is None or pd.isna(result_value):
                raise EmpiricalResolverError("field_goal_result is missing")
            result = str(result_value).strip().lower().replace("-", "_").replace(" ", "_")
            if result not in {"good", "made", "missed", "miss", "no_good", "blocked"}:
                raise EmpiricalResolverError(
                    f"unsupported field_goal_result for kicker statline: {result_value!r}"
                )
        else:
            result = None

        role = "K" if event_type == "field_goal" else "P"
        candidates = self.player_profiles.loc[
            self.player_profiles["team"].astype("string").str.upper().eq(
                str(expected_kicking_team).strip().upper()
            )
            & self.player_profiles["position"].astype("string").str.upper().eq(role)
        ]
        historical_id_column = (
            "kicker_player_id" if event_type == "field_goal" else "punter_player_id"
        )
        historical_id = row.get(historical_id_column)
        historical_id = (
            str(historical_id).strip()
            if historical_id is not None and not pd.isna(historical_id)
            and str(historical_id).strip() else None
        )
        if len(candidates) != 1:
            self.special_attribution_audit.append({
                "event_type": event_type,
                "team": str(expected_kicking_team),
                "historical_player_id": historical_id,
                "credited_player_id": None,
                "reason": "no_unique_pregame_matchup_specialist",
                "candidate_count": int(len(candidates)),
            })
            return False

        player_id = str(candidates.iloc[0]["player_id"])
        stats = self._stats.get(player_id)
        if stats is None or str(stats["team"]).upper() != str(expected_kicking_team).upper():
            self.special_attribution_audit.append({
                "event_type": event_type,
                "team": str(expected_kicking_team),
                "historical_player_id": historical_id,
                "credited_player_id": None,
                "reason": "pregame_specialist_profile_invalid",
            })
            return False

        if event_type == "punt":
            stats["punts"] += 1
            stats["punt_kick_distance"] += int(distance)
        else:
            stats["field_goal_attempts"] += 1
            stats["field_goal_kick_yards"] += int(distance)
            if result in {"good", "made"}:
                stats["field_goals_made"] += 1
            else:
                stats["field_goals_missed"] += 1
                if result == "blocked":
                    stats["field_goals_blocked"] += 1
        self.special_attribution_audit.append({
            "event_type": event_type,
            "team": str(expected_kicking_team),
            "historical_player_id": historical_id,
            "credited_player_id": player_id,
            "reason": "pregame_matchup_specialist",
        })
        return True

    def _apply_player_outcome(
        self, action: str, team_profiles: pd.DataFrame, primary: pd.Series,
        row: Any, rng: np.random.Generator,
    ) -> str | None:
        player_id = str(primary["player_id"])
        primary_stats = self._stats[player_id]
        if action == "run":
            if _flag(row, "interception"):
                raise EmpiricalResolverError("run outcome cannot be an interception")
            if not _flag(row, "rush_attempt") or pd.isna(row.get("rusher_player_id")):
                raise EmpiricalResolverError(
                    "sampled run lacks an explicitly credited rushing attempt and rusher"
                )
            primary_stats["carries"] += 1
            primary_stats["rushing_yards"] += int(round(_num(row.get("rushing_yards"), _num(row.get("yards_gained")))))
            if _flag(row, "rush_touchdown") and not _flag(row, "fumble_lost"):
                primary_stats["rushing_tds"] += 1
            if _flag(row, "fumble_lost"):
                primary_stats["fumbles_lost"] += 1
            return None

        sack = _flag(row, "sack")
        attempt = _flag(row, "pass_attempt")
        if attempt and sack:
            raise EmpiricalResolverError(
                "sampled pass cannot be both an attempt and a sack"
            )
        if sack:
            primary_stats["sacks_taken"] += 1
            if _flag(row, "fumble_lost"):
                primary_stats["fumbles_lost"] += 1
            return None
        if not attempt:
            raise EmpiricalResolverError("sampled pass is neither an attempt nor a sack")
        primary_stats["pass_attempts"] += 1
        if _flag(row, "interception"):
            primary_stats["interceptions"] += 1
        has_target = pd.notna(row.get("receiver_player_id"))
        receiver_id = None
        receiver = None
        receiver_stats = None
        if has_target:
            receiver = _choose_role_player(
                team_profiles, str(primary["team"]), "REC", rng,
                self.position_usage.get(str(primary["team"]), {}).get("REC", {}),
            )
            receiver_id = str(receiver["player_id"])
            receiver_stats = self._stats[receiver_id]
            receiver_stats["targets"] += 1
        if _flag(row, "complete_pass") and not _flag(row, "interception"):
            if receiver is None:
                raise EmpiricalResolverError("completed sampled pass has no receiver attribution")
            primary_stats["completions"] += 1
            receiver_stats["receptions"] += 1
            yards = _num(row.get("receiving_yards"), _num(row.get("yards_gained")))
            factor = _receiver_yard_factor(
                receiver, team_profiles, self.receiver_efficiency_shrinkage
            )
            credited_yards = int(round(yards * factor))
            primary_stats["passing_yards"] += credited_yards
            receiver_stats["receiving_yards"] += credited_yards
            if _flag(row, "pass_touchdown") and not _flag(row, "fumble_lost"):
                primary_stats["passing_tds"] += 1
                receiver_stats["receiving_tds"] += 1
        if _flag(row, "fumble_lost"):
            (receiver_stats if _flag(row, "complete_pass") and receiver_stats is not None else primary_stats)["fumbles_lost"] += 1
        return receiver_id

    def __call__(
        self,
        state: GameState,
        phase: str,
        rng: np.random.Generator,
        context: EmpiricalGameContext,
    ):
        if phase != "scrimmage":
            raise EmpiricalResolverError(
                f"scrimmage resolver cannot handle phase {phase!r}"
            )
        action, decision_source, decision_n = context.choose_decision(state, rng)
        if action in {"punt", "field_goal"}:
            if self.special_event_sampler is None or self.special_transition_index is None:
                raise EmpiricalResolverError(
                    f"{action} decision requires an empirical special-event sampler and transition index"
                )
            sampled = None
            rejected = 0
            for _ in range(100):
                candidate = self.special_event_sampler.sample(action, state.possession, rng)
                candidate_row = candidate.get("row")
                supports = getattr(self.special_transition_index, "supports", None)
                if candidate_row is not None and (not callable(supports) or supports(candidate_row, action)):
                    sampled = candidate
                    break
                if self.special_event_sampler.audit:
                    self.special_event_sampler.audit.pop()
                rejected += 1
            if sampled is None:
                raise EmpiricalResolverError(
                    f"could not draw a supported {action} continuation after 100 "
                    f"rejections; rejected={rejected}; possession={state.possession}"
                )
            special_row = sampled["row"]
            elapsed, clock_source, clock_n = context.sample_elapsed(action, rng)
            resolution = self.special_transition_index.resolve(
                state, special_row, action, elapsed
            )
            if action in {"punt", "field_goal"}:
                self.record_special_teams_kick(
                    special_row, action, state.possession
                )
            if action == "punt":
                receiving_team = (
                    state.away_team if state.possession == state.home_team
                    else state.home_team
                )
                self.record_special_teams_return(
                    special_row, "punt", receiving_team
                )
            self.special_audit.append(SpecialSampleAudit(
                event_index=len(self.special_audit),
                team=state.possession,
                event_type=action,
                decision_source=decision_source,
                decision_n=int(decision_n),
                outcome_source=str(sampled.get("source", "unknown")),
                outcome_n=int(sampled.get("n", 0)),
                clock_source=clock_source,
                clock_n=int(clock_n),
                elapsed_seconds=int(resolution.elapsed_seconds),
                rejected_unsupported=rejected,
            ))
            self.sampled_rows.append({
                "team": state.possession,
                "action": action,
                "decision_source": decision_source,
                "decision_n": int(decision_n),
                "outcome_source": str(sampled.get("source", "unknown")),
                "outcome_n": int(sampled.get("n", 0)),
                "clock_source": clock_source,
                "clock_n": int(clock_n),
                "row": dict(special_row),
            })
            return resolution
        if action not in {"pass", "run"}:
            raise EmpiricalResolverError(
                f"decision selected unsupported action {action!r}"
            )
        team = state.possession
        defense = (
            state.away_team if team == state.home_team else state.home_team
        )
        team_profiles = self.player_profiles.loc[
            self.player_profiles["team"].astype("string").eq(str(team))
        ]
        if team_profiles.empty:
            raise EmpiricalResolverError(f"no pregame player profiles for {team}")
        role = "QB" if action == "pass" else "RB"
        usage_key = "QB" if action == "pass" else "RB"
        player = _choose_role_player(
            team_profiles,
            team,
            role,
            rng,
            self.position_usage.get(str(team), {}).get(usage_key, {}),
        )
        player_id = str(player["player_id"])
        row = None
        outcome_source = "unknown"
        outcome_n = 0
        rejected_turnovers = 0
        for _ in range(100):
            candidate, candidate_source, candidate_n = self.outcome_index.sample(
                team, defense, action, state.down, state.distance,
                state.yardline_100, player_id, rng,
            )
            candidate_int = _flag(candidate, "interception")
            candidate_fumble = _flag(candidate, "fumble_lost")
            if candidate_int and candidate_fumble:
                raise EmpiricalResolverError(
                    "compound interception/fumble outcome is unsupported"
                )
            if candidate_int or candidate_fumble:
                kind = "interception" if candidate_int else "fumble_lost"
                if self.turnover_index is None:
                    raise EmpiricalResolverError(
                        f"turnover outcome requires an empirical transition index ({kind})"
                    )
                supports = getattr(self.turnover_index, "supports", None)
                if callable(supports) and not supports(candidate, kind):
                    rejected_turnovers += 1
                    continue
            row, outcome_source, outcome_n = candidate, candidate_source, candidate_n
            break
        if row is None:
            raise EmpiricalResolverError(
                "could not draw a turnover with a supported historical continuation "
                f"after 100 candidates; rejected={rejected_turnovers}; "
                f"team={team}; opponent={defense}; action={action}"
            )
        elapsed, clock_source, clock_n = context.sample_elapsed(action, rng)
        interception = _flag(row, "interception")
        fumble_lost = _flag(row, "fumble_lost")
        if interception and fumble_lost:
            raise EmpiricalResolverError(
                "compound interception/fumble outcome is unsupported"
            )
        if interception or fumble_lost:
            if self.turnover_index is None:
                raise EmpiricalResolverError(
                    "turnover sample requires an empirical next-live-play transition index"
                )
            event_type = "interception" if interception else "fumble_lost"
            resolution = self.turnover_index.resolve(
                state, row, event_type, int(elapsed)
            )
        else:
            resolution = resolve_scrimmage_outcome(
                state, row, action, elapsed
            )
        receiver_id = self._apply_player_outcome(
            action, team_profiles, player, row, rng
        )
        self.sampled_rows.append({
            "team": team,
            "opponent": defense,
            "action": action,
            "player_id": player_id,
            "receiver_id": receiver_id,
            "decision_source": decision_source,
            "decision_n": decision_n,
            "outcome_source": outcome_source,
            "outcome_n": outcome_n,
            "clock_source": clock_source,
            "clock_n": clock_n,
            "row": row.to_dict() if hasattr(row, "to_dict") else dict(row),
        })
        self.audit.append(ScrimmageSampleAudit(
            event_index=len(self.audit),
            team=team,
            opponent=defense,
            action=action,
            player_id=player_id,
            decision_source=decision_source,
            decision_n=int(decision_n),
            outcome_source=outcome_source,
            outcome_n=int(outcome_n),
            clock_source=clock_source,
            clock_n=int(clock_n),
            elapsed_seconds=int(resolution.elapsed_seconds),
            rejected_turnover_candidates=rejected_turnovers,
        ))
        return resolution
