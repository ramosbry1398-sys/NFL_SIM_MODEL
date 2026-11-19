"""Research-only semantic/distribution audit for selected historical event pools.

This profiles the exact empirical pools selected by the frozen target manifest.
It reports observed distributions and conservative structural contradictions;
it does not infer missing NFL rules or authorize event execution.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

try:
    from special_event_sampler import _EVENT_SPECS
except ImportError:
    from .special_event_sampler import _EVENT_SPECS


_FIELD_MAP = {
    "field_goal": ("field_goal_result", "kick_distance", "fg_prob", "posteam_score", "defteam_score"),
    "punt": ("punt_blocked", "kick_distance", "punt_inside_twenty", "punt_in_endzone",
             "punt_out_of_bounds", "punt_downed", "punt_fair_catch", "return_yards",
             "return_touchdown", "return_team", "defteam"),
    "kickoff": ("kick_distance", "return_yards", "touchback", "kickoff_in_endzone",
                "kickoff_out_of_bounds", "kickoff_downed", "kickoff_fair_catch",
                "return_touchdown", "return_team", "defteam"),
    "extra_point": ("extra_point_result", "extra_point_prob", "blocked_player_id"),
    "two_point": ("two_point_conv_result", "two_point_attempt", "two_point_conv"),
    "penalty": ("penalty_type", "penalty_yards", "penalty_team", "penalty_player_id",
                "first_down_penalty", "first_down"),
    "interception": ("interception_player_id", "return_yards", "return_touchdown",
                     "return_team", "defteam", "posteam"),
    "fumble_lost": ("fumble_recovery_1_team", "fumble_recovery_1_yards",
                    "return_yards", "return_touchdown", "return_team",
                    "fumbled_1_team", "posteam", "defteam"),
}
_ALIASES = {
    "kickoff": {"kickoff_return_yards": "return_yards",
                "kickoff_touchback": "touchback"},
}
_FLAG_FIELDS = {
    "punt_blocked", "punt_inside_twenty", "punt_in_endzone", "punt_out_of_bounds",
    "punt_downed", "punt_fair_catch", "touchback", "kickoff_in_endzone",
    "kickoff_out_of_bounds", "kickoff_downed", "kickoff_fair_catch",
    "return_touchdown", "two_point_attempt", "two_point_conv", "penalty",
    "fumble_lost", "interception",
}
_NUMERIC_FIELDS = {
    "kick_distance", "return_yards", "fumble_recovery_1_yards",
    "penalty_yards", "extra_point_prob", "fg_prob",
}
_EVENT_EXECUTION_GATES = {
    "field_goal": "blocked_pending_field_goal_state_transition_validation",
    "punt": "blocked_pending_punt_and_return_state_validation",
    "kickoff": "blocked_pending_kickoff_and_return_state_validation",
    "extra_point": "blocked_pending_conversion_scoring_validation",
    "two_point": "blocked_pending_conversion_scoring_validation",
    "penalty": "blocked_rule_decision_layer",
    "interception": "blocked_pending_interception_return_state_validation",
    "fumble_lost": "blocked_pending_fumble_recovery_and_return_state_validation",
}


def _flag(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0).eq(1)


def _recent_mask(frame: pd.DataFrame, recent_weeks: int) -> pd.Series:
    keys = pd.to_numeric(frame["season"], errors="coerce") * 100 + pd.to_numeric(
        frame["week"], errors="coerce"
    )
    distinct = sorted(keys.dropna().unique())
    return keys.isin(set(distinct[-recent_weeks:]))


def _describe_series(series: pd.Series, field: str) -> dict[str, Any]:
    nonnull = series.dropna()
    result: dict[str, Any] = {
        "rows": int(len(series)),
        "non_null": int(len(nonnull)),
        "missing": int(series.isna().sum()),
        "non_null_rate": float(series.notna().mean()) if len(series) else 0.0,
        "distinct_non_null": int(nonnull.nunique()) if len(nonnull) else 0,
    }
    if not len(nonnull):
        return result

    numeric = pd.to_numeric(nonnull, errors="coerce")
    numeric_rate = float(numeric.notna().mean())
    if field in _NUMERIC_FIELDS or numeric_rate >= 0.98:
        values = numeric.dropna()
        result["numeric_parse_rate"] = numeric_rate
        if len(values):
            result["numeric"] = {
                "min": float(values.min()),
                "q01": float(values.quantile(0.01)),
                "q25": float(values.quantile(0.25)),
                "median": float(values.median()),
                "q75": float(values.quantile(0.75)),
                "q99": float(values.quantile(0.99)),
                "max": float(values.max()),
                "non_integer": int((values % 1 != 0).sum()),
            }
            if field in _FLAG_FIELDS:
                distinct = sorted(float(v) for v in values.unique())
                result["flag_domain"] = distinct[:30]
                result["non_binary_flag_values"] = int((~values.isin([0, 1])).sum())
    else:
        counts = nonnull.astype("string").value_counts(dropna=False)
        result["categories"] = {str(k): int(v) for k, v in counts.head(40).items()}
        if len(counts) > 40:
            result["categories_omitted"] = int(len(counts) - 40)
    return result


def audit_selected_event_distributions(
    raw_pbp: pd.DataFrame,
    target_games: pd.DataFrame,
    recent_weeks: int = 8,
    min_sample: int = 30,
    events: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Profile unique source rows appearing in selected pregame event pools.

    Backoff is identical to EmpiricalEventSampler: team_recent, team_full,
    league_recent, league_full. Its weak nonnull filter is applied before
    selecting a tier. The frozen target set is supplied by the caller.
    """
    if recent_weeks < 1 or min_sample < 1:
        raise ValueError("recent_weeks and min_sample must be positive")
    target_cols = {"game_id", "season", "week", "game_date", "home_team", "away_team"}
    missing_targets = target_cols - set(target_games.columns)
    if missing_targets:
        raise ValueError(f"target_games missing columns: {sorted(missing_targets)}")
    selected_events = tuple(events or _EVENT_SPECS.keys())
    unknown = set(selected_events) - set(_EVENT_SPECS)
    if unknown:
        raise ValueError(f"unknown events: {sorted(unknown)}")

    structural = {"season", "week", "game_date", "play_type"}
    for event in selected_events:
        spec = _EVENT_SPECS[event]
        structural.update((spec["team_col"], *spec["required"], *spec["nonnull"],
                           *spec["mask_columns"]))
    missing_raw = structural - set(raw_pbp.columns)
    if missing_raw:
        raise ValueError(f"raw_pbp missing structural columns: {sorted(missing_raw)}")

    profile_columns = set(structural)
    for event in selected_events:
        profile_columns.update(_FIELD_MAP[event])
        profile_columns.update(_ALIASES.get(event, {}).values())
    compact_columns = sorted(profile_columns.intersection(raw_pbp.columns))
    frame = raw_pbp.loc[:, compact_columns].copy().reset_index(drop=True)
    frame["_audit_row_id"] = np.arange(len(frame), dtype=np.int64)
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["week"] = pd.to_numeric(frame["week"], errors="coerce")
    frame["_date"] = pd.to_datetime(frame["game_date"], errors="coerce").dt.date

    games = target_games.copy()
    games["season"] = pd.to_numeric(games["season"], errors="raise").astype(int)
    games["week"] = pd.to_numeric(games["week"], errors="raise").astype(int)
    games["game_date"] = pd.to_datetime(games["game_date"], errors="raise").dt.strftime("%Y-%m-%d")

    selected_rows: dict[str, set[int]] = {event: set() for event in selected_events}
    checks: list[dict[str, Any]] = []
    pool_keys: set[tuple[Any, ...]] = set()

    for game in games.sort_values(["season", "week", "game_date", "game_id"]).itertuples(index=False):
        cutoff_date = pd.Timestamp(game.game_date).date()
        week_key = int(game.season) * 100 + int(game.week)
        cutoff = frame.loc[
            (frame["season"] * 100 + frame["week"] < week_key)
            & (frame["_date"] < cutoff_date)
        ]
        if cutoff.empty:
            raise ValueError(f"no pregame rows for target game {game.game_id}")
        recent = _recent_mask(cutoff, recent_weeks)

        for role, team in (("home", game.home_team), ("away", game.away_team)):
            for event in selected_events:
                spec = _EVENT_SPECS[event]
                mask = spec["mask"](cutoff).fillna(False)
                event_rows = cutoff.loc[mask]
                if spec["nonnull"]:
                    event_rows = event_rows.dropna(subset=list(spec["nonnull"]))
                team_rows = event_rows.loc[
                    event_rows[spec["team_col"]].astype("string").eq(str(team))
                ]
                recent_event = event_rows.loc[recent.reindex(event_rows.index).fillna(False)]
                recent_team = team_rows.loc[recent.reindex(team_rows.index).fillna(False)]
                tiers = {
                    "team_recent": recent_team,
                    "team_full": team_rows,
                    "league_recent": recent_event,
                    "league_full": event_rows,
                }
                tier_counts = {name: int(len(part)) for name, part in tiers.items()}
                source = next((name for name in
                               ("team_recent", "team_full", "league_recent", "league_full")
                               if tier_counts[name] >= min_sample), None)
                pool = tiers[source] if source else event_rows.iloc[0:0]
                complete_fields = []
                for required in spec["required"]:
                    resolved = required
                    if resolved not in pool.columns:
                        resolved = _ALIASES.get(event, {}).get(required, required)
                    if resolved in pool.columns and len(pool):
                        if pool[resolved].notna().all():
                            complete_fields.append(required)
                check = {
                    "game_id": str(game.game_id), "season": int(game.season),
                    "week": int(game.week), "game_date": str(game.game_date),
                    "team_role": role, "team": str(team), "event": event,
                    "selected_source": source, "selected_pool_rows": int(len(pool)),
                    "tier_counts": tier_counts,
                    "required_fields_all_non_null": complete_fields,
                    "missing_required_fields": [field for field in spec["required"] if field not in complete_fields],
                    "execution_gate": _EVENT_EXECUTION_GATES[event],
                }
                checks.append(check)
                if source:
                    pool_key = (event, str(game.game_date), str(team), source,
                                tuple(sorted(pool["_audit_row_id"].astype(int).tolist())))
                    if pool_key not in pool_keys:
                        pool_keys.add(pool_key)
                        selected_rows[event].update(pool["_audit_row_id"].astype(int).tolist())

    event_reports: dict[str, Any] = {}
    for event in selected_events:
        ids = sorted(selected_rows[event])
        pool = frame.loc[frame["_audit_row_id"].isin(ids)]
        fields: dict[str, Any] = {}
        aliases = _ALIASES.get(event, {})
        for field in _FIELD_MAP[event]:
            resolved = field if field in pool.columns else aliases.get(field)
            if resolved and resolved in pool.columns:
                fields[field] = {
                    "source_column": resolved,
                    **_describe_series(pool[resolved], resolved),
                }
        nonbinary = {
            field: detail.get("non_binary_flag_values", 0)
            for field, detail in fields.items()
            if detail.get("non_binary_flag_values", 0) > 0
        }
        semantic_checks: dict[str, Any] = {
            "non_binary_flag_value_counts": nonbinary,
        }
        if event == "fumble_lost" and len(pool):
            rec = pool.get("fumble_recovery_1_team", pd.Series(index=pool.index, dtype="object"))
            poss = pool.get("posteam", pd.Series(index=pool.index, dtype="object"))
            defense = pool.get("defteam", pd.Series(index=pool.index, dtype="object"))
            valid = rec.notna() & poss.notna() & defense.notna()
            semantic_checks["recovery_team_relation"] = {
                "rows_with_all_teams": int(valid.sum()),
                "recovery_matches_possession_team": int((rec[valid].astype(str) == poss[valid].astype(str)).sum()),
                "recovery_matches_defense_team": int((rec[valid].astype(str) == defense[valid].astype(str)).sum()),
                "recovery_matches_neither": int(((rec[valid].astype(str) != poss[valid].astype(str)) &
                                                  (rec[valid].astype(str) != defense[valid].astype(str))).sum()),
                "interpretation": "Observed team-label relationships only; no recovery rule is inferred.",
            }
        if event == "interception" and len(pool):
            semantic_checks["interception_player_id_coverage"] = {
                "rows": int(len(pool)),
                "non_null": int(pool["interception_player_id"].notna().sum())
                if "interception_player_id" in pool else 0,
            }
        if event == "kickoff":
            semantic_checks["kickoff_aliases"] = {
                "kickoff_return_yards_source": aliases.get("kickoff_return_yards", "kickoff_return_yards"),
                "kickoff_touchback_source": aliases.get("kickoff_touchback", "kickoff_touchback"),
                "note": "Alias mapping is a source-column mapping; semantic equivalence is not independently proven.",
            }
        event_reports[event] = {
            "unique_source_rows_in_selected_pools": int(len(pool)),
            "selected_source_row_ids_are_deduplicated": True,
            "field_distributions": fields,
            "structural_checks": semantic_checks,
            "execution_gate": _EVENT_EXECUTION_GATES[event],
            "semantic_approval": False,
        }

    check_frame = pd.DataFrame(checks)
    check_summary = {}
    for event, group in check_frame.groupby("event", sort=False):
        source_counts = group["selected_source"].fillna("<unsupported>").value_counts()
        check_summary[event] = {
            "target_team_checks": int(len(group)),
            "supported_checks": int(group["selected_source"].notna().sum()),
            "min_selected_pool_rows": int(group["selected_pool_rows"].min()),
            "max_selected_pool_rows": int(group["selected_pool_rows"].max()),
            "selected_source_counts": {str(k): int(v) for k, v in source_counts.items()},
            "all_selected_pools_at_min_sample": bool(
                group["selected_pool_rows"].ge(min_sample).all()
            ),
        }

    return {
        "target_games": int(len(games)),
        "target_team_event_checks": int(len(checks)),
        "recent_weeks": int(recent_weeks),
        "min_sample": int(min_sample),
        "cutoff_policy": "prior season/week only AND strictly earlier game_date; all same-date rows excluded",
        "event_check_summary": check_summary,
        "event_distributions": event_reports,
        "target_checks": checks,
        "penalty_note": "Penalty distributions are descriptive only; accept/decline/offsetting/no-play enforcement remains blocked.",
        "global_note": "Observed distributions and structural checks do not establish field meaning, legal rules, or correct simulated state transitions.",
    }
