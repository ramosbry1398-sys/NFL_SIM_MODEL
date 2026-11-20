"""Research-only kickoff source-to-transition audit.

This module inspects the exact pregame kickoff pools selected by the empirical
sampler. It compares raw aliases and team labels but deliberately does not
infer kicking/receiving possession, touchback placement, return direction,
elapsed clock, or legal next spot. Those require validated source semantics
and rule resolution before a kickoff can be executed by the simulator.
"""
from __future__ import annotations

from typing import Any
import pandas as pd

try:
    from special_event_sampler import EmpiricalEventSampler, EventSamplerError
    from drive_decision_index import _classify
except ImportError:
    from .special_event_sampler import EmpiricalEventSampler, EventSamplerError
    from .drive_decision_index import _classify


_FIELDS = (
    "posteam", "defteam", "return_team", "yardline_100", "yrdln",
    "kick_distance", "kickoff_returner_player_id", "kickoff_return_yards",
    "kickoff_touchback", "return_yards", "touchback", "kickoff_in_endzone",
    "kickoff_out_of_bounds", "kickoff_downed", "kickoff_fair_catch",
    "return_touchdown", "game_seconds_remaining", "qtr",
)
_FLAGS = (
    "kickoff_touchback", "touchback", "kickoff_in_endzone",
    "kickoff_out_of_bounds", "kickoff_downed", "kickoff_fair_catch",
    "return_touchdown",
)
_CONTEXT = (
    "game_id", "play_id", "season", "week", "game_date", "play_type", "posteam", "defteam",
    "return_team", "yardline_100", "yrdln", "kick_distance",
    "kickoff_returner_player_id", "kickoff_return_yards", "kickoff_touchback",
    "return_yards", "touchback", "kickoff_in_endzone",
    "kickoff_out_of_bounds", "kickoff_downed", "kickoff_fair_catch",
    "return_touchdown", "game_seconds_remaining", "qtr",
)


class KickoffAuditError(ValueError):
    """Raised when the frozen target set or source schema is invalid."""


def _flag(frame: pd.DataFrame, field: str) -> pd.Series:
    if field not in frame:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame[field], errors="coerce").eq(1)


def _count(mask: pd.Series) -> int:
    return int(mask.fillna(False).sum())


def _nonnull_count(frame: pd.DataFrame, field: str) -> int:
    return int(frame[field].notna().sum()) if field in frame else 0


def _next_live_scrimmage_sequence(
    raw_pbp: pd.DataFrame,
    selected_rows: pd.DataFrame,
) -> pd.DataFrame:
    output_columns = [
        "_audit_pool_row_id", "next_live_play_status", "next_live_play_id",
        "next_posteam", "next_yardline_100", "next_qtr",
        "next_game_seconds_remaining", "next_posteam_matches_posteam",
        "next_posteam_matches_defteam", "next_posteam_matches_return_team",
        "next_possession_relation",
    ]
    if selected_rows.empty:
        return pd.DataFrame(columns=output_columns)
    frame = raw_pbp.copy()
    frame["_sequence_play_id"] = pd.to_numeric(frame["play_id"], errors="coerce")
    frame["_sequence_action"] = _classify(frame)
    live = frame.loc[
        frame["_sequence_action"].isin(["pass", "run"])
        & frame["_sequence_play_id"].notna()
    ].sort_values(["game_id", "_sequence_play_id"], kind="stable")
    groups = {
        game_id: group.reset_index(drop=True)
        for game_id, group in live.groupby("game_id", sort=False)
    }

    rows = []
    for pool_id, event in selected_rows.reset_index(drop=True).iterrows():
        base = {
            "_audit_pool_row_id": pool_id,
            "next_live_play_status": None,
            "next_live_play_id": pd.NA,
            "next_posteam": pd.NA,
            "next_yardline_100": pd.NA,
            "next_qtr": pd.NA,
            "next_game_seconds_remaining": pd.NA,
            "next_posteam_matches_posteam": False,
            "next_posteam_matches_defteam": False,
            "next_posteam_matches_return_team": False,
            "next_possession_relation": "other_or_missing",
        }
        return_td = pd.to_numeric(
            pd.Series([event.get("return_touchdown")]), errors="coerce"
        ).eq(1).fillna(False).iloc[0]
        if return_td:
            base["next_live_play_status"] = "skipped_return_touchdown"
            rows.append(base)
            continue
        event_play_id = pd.to_numeric(
            pd.Series([event.get("play_id")]), errors="coerce"
        ).iloc[0]
        game_id = event.get("game_id")
        if pd.isna(event_play_id) or pd.isna(game_id):
            base["next_live_play_status"] = "missing_sequence_key"
            rows.append(base)
            continue
        group = groups.get(game_id)
        if group is None:
            base["next_live_play_status"] = "no_later_live_scrimmage"
            rows.append(base)
            continue
        ids = group["_sequence_play_id"].to_numpy(dtype=float)
        position = int(ids.searchsorted(float(event_play_id), side="right"))
        if position >= len(group):
            base["next_live_play_status"] = "no_later_live_scrimmage"
            rows.append(base)
            continue
        next_row = group.iloc[position]
        next_team = next_row.get("posteam")
        matches_posteam = pd.notna(next_team) and str(next_team) == str(event.get("posteam"))
        matches_defteam = pd.notna(next_team) and str(next_team) == str(event.get("defteam"))
        matches_return = pd.notna(next_team) and str(next_team) == str(event.get("return_team"))
        matched = [
            name for name, value in (
                ("posteam", matches_posteam),
                ("defteam", matches_defteam),
                ("return_team", matches_return),
            ) if value
        ]
        relation = "_and_".join(matched) if matched else "other_or_missing"
        base.update({
            "next_live_play_status": "found",
            "next_live_play_id": next_row.get("play_id", pd.NA),
            "next_posteam": next_team,
            "next_yardline_100": next_row.get("yardline_100", pd.NA),
            "next_qtr": next_row.get("qtr", pd.NA),
            "next_game_seconds_remaining": next_row.get("game_seconds_remaining", pd.NA),
            "next_posteam_matches_posteam": bool(matches_posteam),
            "next_posteam_matches_defteam": bool(matches_defteam),
            "next_posteam_matches_return_team": bool(matches_return),
            "next_possession_relation": relation,
        })
        rows.append(base)
    return pd.DataFrame(rows)


def audit_kickoff_transition_pools(
    raw_pbp: pd.DataFrame,
    target_games: pd.DataFrame,
    recent_weeks: int = 8,
    min_sample: int = 30,
    max_examples: int = 5,
) -> dict[str, Any]:
    """Audit selected kickoff source rows for each frozen target team.

    The exact strict pregame cutoff and backoff order are delegated to
    EmpiricalEventSampler. Output is diagnostic only and never emits a
    normalized EventResolution.
    """
    required_targets = {
        "game_id", "season", "week", "game_date", "home_team", "away_team"
    }
    missing_targets = required_targets - set(target_games.columns)
    if missing_targets:
        raise KickoffAuditError(
            f"target_games missing columns: {sorted(missing_targets)}"
        )
    if len(target_games) != 50 or target_games["game_id"].astype(str).nunique() != 50:
        raise KickoffAuditError("expected exactly 50 unique frozen target games")

    required_raw = {
        "game_id", "play_id", "season", "week", "game_date", "play_type", "posteam",
        "kickoff_attempt", "kick_distance",
    }
    missing_raw = required_raw - set(raw_pbp.columns)
    if missing_raw:
        raise KickoffAuditError(
            f"raw_pbp missing required kickoff columns: {sorted(missing_raw)}"
        )

    # Keep only sampler inputs plus optional semantic-audit fields.
    keep = sorted(
        required_raw
        | ({"season_type"} | (set(_FIELDS) & set(raw_pbp.columns)))
    )
    compact = raw_pbp.loc[:, keep].copy()
    games = target_games.copy()
    games["season"] = pd.to_numeric(games["season"], errors="raise").astype(int)
    games["week"] = pd.to_numeric(games["week"], errors="raise").astype(int)
    games["game_date"] = pd.to_datetime(
        games["game_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    sampler_cache: dict[tuple[int, int, str], EmpiricalEventSampler] = {}
    checks: list[dict[str, Any]] = []
    pooled_rows: list[pd.DataFrame] = []

    for game in games.sort_values(
        ["season", "week", "game_date", "game_id"]
    ).itertuples(index=False):
        key = (int(game.season), int(game.week), str(game.game_date))
        sampler = sampler_cache.get(key)
        if sampler is None:
            sampler = EmpiricalEventSampler(
                compact,
                season=key[0],
                week=key[1],
                recent_weeks=recent_weeks,
                min_sample=min_sample,
                game_date=key[2],
            )
            sampler_cache[key] = sampler

        for role, team in (("home", str(game.home_team)), ("away", str(game.away_team))):
            support = sampler.support("kickoff", team)
            selected = support["selected_source"]
            pool = sampler._event_frame("kickoff")
            team_values = pool["posteam"].astype("string")
            if selected in {"team_recent", "team_full"}:
                pool = pool.loc[team_values.eq(team)]
            if selected in {"team_recent", "league_recent"}:
                pool = pool.loc[pool["_event_recent"]]
            if selected is None:
                selected_pool = pool.iloc[0:0].copy()
            else:
                selected_pool = pool.copy()

            selected_pool = selected_pool.copy()
            if len(selected_pool):
                selected_pool["_target_game_id"] = str(game.game_id)
                selected_pool["_target_team"] = team
                selected_pool["_selected_source"] = selected
                pooled_rows.append(selected_pool)

            checks.append({
                "game_id": str(game.game_id),
                "season": key[0],
                "week": key[1],
                "game_date": key[2],
                "team_role": role,
                "team": team,
                "selected_source": selected,
                "selected_pool_rows": int(len(selected_pool)),
                "tier_counts": support["tier_counts"],
                "supported": bool(support["supported"]),
            })

    all_rows = (
        pd.concat(pooled_rows, ignore_index=True, sort=False)
        if pooled_rows else pd.DataFrame(columns=list(compact.columns))
    )
    all_rows = all_rows.reset_index(drop=True).copy()
    all_rows["_audit_pool_row_id"] = range(len(all_rows))
    sequence = _next_live_scrimmage_sequence(raw_pbp, all_rows)
    all_rows = all_rows.merge(
        sequence, on="_audit_pool_row_id", how="left", validate="one_to_one"
    )

    field_report: dict[str, Any] = {}
    for field in _FIELDS:
        if field not in all_rows:
            field_report[field] = {
                "present": False, "non_null": 0, "non_null_rate": None
            }
            continue
        series = all_rows[field]
        item: dict[str, Any] = {
            "present": True,
            "non_null": int(series.notna().sum()),
            "non_null_rate": float(series.notna().mean()) if len(series) else None,
        }
        numeric = pd.to_numeric(series, errors="coerce")
        if field in _FLAGS:
            values = sorted(float(x) for x in numeric.dropna().unique())
            item["observed_values"] = values
            item["non_binary_values"] = int(
                (~numeric.dropna().isin([0, 1])).sum()
            )
        elif field in {
            "kick_distance", "kickoff_return_yards", "return_yards",
            "yardline_100", "game_seconds_remaining", "qtr",
        }:
            vals = numeric.dropna()
            if len(vals):
                item["numeric"] = {
                    "min": float(vals.min()),
                    "median": float(vals.median()),
                    "max": float(vals.max()),
                }
        else:
            item["top_values"] = {
                str(k): int(v)
                for k, v in series.dropna().astype(str).value_counts().head(20).items()
            }
        field_report[field] = item

    relationships: dict[str, Any] = {}
    if len(all_rows):
        if {"kickoff_return_yards", "return_yards"}.issubset(all_rows.columns):
            a = pd.to_numeric(all_rows["kickoff_return_yards"], errors="coerce")
            b = pd.to_numeric(all_rows["return_yards"], errors="coerce")
            both = a.notna() & b.notna()
            relationships["kickoff_vs_generic_return_yards"] = {
                "both_non_null": _count(both),
                "equal": _count(both & a.eq(b)),
                "different": _count(both & a.ne(b)),
            }
        if {"kickoff_touchback", "touchback"}.issubset(all_rows.columns):
            a = pd.to_numeric(all_rows["kickoff_touchback"], errors="coerce")
            b = pd.to_numeric(all_rows["touchback"], errors="coerce")
            both = a.notna() & b.notna()
            relationships["kickoff_vs_generic_touchback"] = {
                "both_non_null": _count(both),
                "equal": _count(both & a.eq(b)),
                "different": _count(both & a.ne(b)),
            }
        posteam = all_rows.get(
            "posteam", pd.Series(index=all_rows.index, dtype="object")
        ).astype("string")
        defteam = all_rows.get(
            "defteam", pd.Series(index=all_rows.index, dtype="object")
        ).astype("string")
        return_team = all_rows.get(
            "return_team", pd.Series(index=all_rows.index, dtype="object")
        ).astype("string")
        relationships["team_label_comparisons"] = {
            "return_team_matches_posteam": _count(return_team.eq(posteam)),
            "return_team_matches_defteam": _count(return_team.eq(defteam)),
            "return_team_matches_neither": _count(
                return_team.notna() & posteam.notna() & defteam.notna()
                & return_team.ne(posteam) & return_team.ne(defteam)
            ),
        }
        tb = _flag(all_rows, "kickoff_touchback")
        generic_tb = _flag(all_rows, "touchback")
        ret_yards_col = (
            "kickoff_return_yards"
            if "kickoff_return_yards" in all_rows
            else "return_yards"
        )
        return_yards = pd.to_numeric(
            all_rows.get(ret_yards_col, pd.Series(index=all_rows.index, dtype=float)),
            errors="coerce",
        )
        relationships["next_live_scrimmage"] = {
            "status_counts": {
                str(k): int(v)
                for k, v in all_rows["next_live_play_status"].value_counts(dropna=False).items()
            },
            "possession_relation_counts": {
                str(k): int(v)
                for k, v in all_rows["next_possession_relation"].value_counts(dropna=False).items()
            },
            "next_posteam_matches_posteam": _count(
                all_rows["next_posteam_matches_posteam"]
            ),
            "next_posteam_matches_defteam": _count(
                all_rows["next_posteam_matches_defteam"]
            ),
            "next_posteam_matches_return_team": _count(
                all_rows["next_posteam_matches_return_team"]
            ),
            "next_yardline_100_numeric": {
                "min": float(pd.to_numeric(all_rows["next_yardline_100"], errors="coerce").min()),
                "median": float(pd.to_numeric(all_rows["next_yardline_100"], errors="coerce").median()),
                "max": float(pd.to_numeric(all_rows["next_yardline_100"], errors="coerce").max()),
            } if pd.to_numeric(all_rows["next_yardline_100"], errors="coerce").notna().any() else None,
        }
        relationships["kickoff_terminal_flags"] = {
            "kickoff_touchback_rows": _count(tb),
            "generic_touchback_rows": _count(generic_tb),
            "touchback_with_positive_return_yards": _count(
                (tb | generic_tb) & return_yards.gt(0)
            ),
            "touchback_with_returner_id": _count(
                (tb | generic_tb)
                & all_rows.get(
                    "kickoff_returner_player_id",
                    pd.Series(index=all_rows.index, dtype="object"),
                ).notna()
            ),
            "return_touchdown_rows": _count(_flag(all_rows, "return_touchdown")),
        }

    examples = []
    if len(all_rows):
        cols = [c for c in _CONTEXT if c in all_rows]
        examples = all_rows.loc[:, cols].head(max_examples).to_dict("records")

    check_frame = pd.DataFrame(checks)
    return {
        "target_games": int(len(games)),
        "target_team_checks": int(len(checks)),
        "supported_checks": int(check_frame["supported"].sum()),
        "unsupported_checks": int((~check_frame["supported"]).sum()),
        "selected_source_counts": {
            str(k): int(v)
            for k, v in check_frame["selected_source"].fillna("<unsupported>")
            .value_counts().items()
        },
        "selected_pool_rows_with_duplicates_across_target_checks": int(len(all_rows)),
        "selected_pool_field_report": field_report,
        "row_relationship_checks": relationships,
        "example_rows": examples,
        "next_live_scrimmage": sequence,
        "target_checks": checks,
        "execution_gate": "blocked_pending_kickoff_source_semantics_and_rules_resolution",
        "semantic_approval": False,
        "limitations": [
            "The sampler keys kickoff rows by posteam; this audit only reports how posteam, defteam, and return_team relate.",
            "kickoff_return_yards and return_yards are compared, not assumed interchangeable.",
            "kickoff_touchback and touchback are compared, not assumed interchangeable.",
            "The first later live scrimmage row is reported as an observed sequence diagnostic; it is not treated as a rule-based possession or spot resolver.",
            "Return-touchdown rows are skipped because a try and subsequent kickoff intervene before the next live scrimmage play.",
            "Selected pools overlap across target games; aggregate rows are diagnostic and not independent observations.",
        ],
    }
