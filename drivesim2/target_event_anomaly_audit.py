"""Fast row-level anomaly extraction for the frozen historical game sample.

Research only. Filters the raw PBP table to the 50 frozen target games once,
then emits only event rows needing manual semantic/state-transition review.
No sampling, simulation, or execution approval is performed.
"""
from __future__ import annotations

from typing import Any
import pandas as pd


_EVENT_MASKS = {
    "kickoff": ("kickoff_attempt", "kickoff"),
    "punt": ("punt_attempt", "punt"),
    "field_goal": ("field_goal_attempt", "field_goal"),
    "extra_point": ("extra_point_attempt", "extra_point"),
    "two_point": ("two_point_attempt", None),
    "interception": ("interception", None),
    "fumble_lost": ("fumble_lost", None),
}

_CONTEXT = (
    "game_id", "play_id", "season", "week", "game_date", "desc", "play_type",
    "posteam", "defteam", "yardline_100", "yrdln", "down", "ydstogo",
    "qtr", "quarter_seconds_remaining", "half_seconds_remaining",
    "game_seconds_remaining", "posteam_score", "defteam_score", "score_differential",
    "yards_gained", "touchdown", "td_team", "return_team", "return_yards",
    "return_touchdown", "kick_distance", "field_goal_result", "fg_prob",
    "punt_blocked", "punt_inside_twenty", "punt_in_endzone", "punt_out_of_bounds",
    "punt_downed", "punt_fair_catch", "touchback", "kickoff_in_endzone",
    "kickoff_out_of_bounds", "kickoff_downed", "kickoff_fair_catch",
    "extra_point_result", "extra_point_prob", "two_point_conv_result",
    "two_point_conv", "interception_player_id", "fumbled_1_team",
    "fumble_recovery_1_team", "fumble_recovery_1_player_id",
    "fumble_recovery_1_player_name", "fumble_recovery_1_yards",
    "penalty", "penalty_type", "penalty_yards", "penalty_team",
)


def _num(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series(float("nan"), index=frame.index)
    return pd.to_numeric(frame[name], errors="coerce")


def _flag(frame: pd.DataFrame, name: str) -> pd.Series:
    return _num(frame, name).eq(1)


def _event_rows(frame: pd.DataFrame, event: str) -> pd.DataFrame:
    flag_name, play_type = _EVENT_MASKS[event]
    mask = _flag(frame, flag_name) if flag_name in frame else pd.Series(False, index=frame.index)
    if play_type and "play_type" in frame:
        mask |= frame["play_type"].astype("string").str.lower().eq(play_type)
    return frame.loc[mask].copy()


def _record(rows: pd.DataFrame, event: str, mask: pd.Series, reason: str) -> list[pd.DataFrame]:
    selected = rows.loc[mask.fillna(False)].copy()
    if selected.empty:
        return []
    selected.insert(0, "audit_event", event)
    selected.insert(1, "audit_reason", reason)
    return [selected]


def extract_target_event_anomalies(
    raw_pbp: pd.DataFrame,
    target_games: pd.DataFrame,
) -> dict[str, Any]:
    """Extract anomalous target-game plays after one exact game_id filter.

    target_games requires game_id, season, week, game_date, home_team, away_team.
    The raw PBP table is not repeatedly scanned for each event or game.
    """
    required = {"game_id", "season", "week", "game_date", "home_team", "away_team"}
    missing = required - set(target_games.columns)
    if missing:
        raise ValueError(f"target_games missing columns: {sorted(missing)}")
    if "game_id" not in raw_pbp:
        raise ValueError("raw_pbp missing game_id")
    ids = target_games["game_id"].astype(str)
    if ids.nunique() != len(ids) or len(ids) != 50:
        raise ValueError("expected exactly 50 unique frozen target game IDs")

    # Single pass over the raw table; all subsequent work uses this small slice.
    target = raw_pbp.loc[raw_pbp["game_id"].astype(str).isin(set(ids))].copy()
    found = set(target["game_id"].astype(str).unique())
    absent = sorted(set(ids) - found)
    if absent:
        raise ValueError(f"{len(absent)} frozen target games absent from raw PBP: {absent[:10]}")

    target["_audit_row_index"] = target.index
    blocks: list[pd.DataFrame] = []

    # Kickoffs: extreme/negative yardage, TD with nonpositive return, and
    # mutually suspicious terminal-state flag combinations.
    r = _event_rows(target, "kickoff")
    y = _num(r, "return_yards")
    tb, ez = _flag(r, "touchback"), _flag(r, "kickoff_in_endzone")
    other = (_flag(r, "kickoff_out_of_bounds") | _flag(r, "kickoff_downed")
             | _flag(r, "kickoff_fair_catch"))
    conditions = [
        (y.gt(100), "return_yards_over_100"),
        (_flag(r, "return_touchdown") & y.le(0), "return_touchdown_nonpositive_yards"),
        (tb & y.ne(0), "touchback_with_nonzero_return_yards"),
        (tb & ez, "touchback_and_kickoff_in_endzone"),
        (tb & other, "touchback_with_other_terminal_flag"),
        (y.lt(0), "negative_return_yards"),
    ]
    for m, reason in conditions:
        blocks += _record(r, "kickoff", m, reason)

    # Punts: distance extremes, blocked plays, and terminal/return conflicts.
    r = _event_rows(target, "punt")
    y, d = _num(r, "return_yards"), _num(r, "kick_distance")
    fair = _flag(r, "punt_fair_catch")
    conditions = [
        (d.le(0), "kick_distance_nonpositive"),
        (d.gt(75), "kick_distance_over_75"),
        (_flag(r, "punt_blocked"), "blocked_punt"),
        (_flag(r, "return_touchdown") & y.le(0), "return_touchdown_nonpositive_yards"),
        (fair & y.ne(0), "fair_catch_with_nonzero_return_yards"),
        (_flag(r, "punt_out_of_bounds") & fair, "out_of_bounds_and_fair_catch"),
        (_flag(r, "punt_inside_twenty") & _flag(r, "punt_in_endzone"),
         "inside_twenty_and_in_endzone"),
    ]
    for m, reason in conditions:
        blocks += _record(r, "punt", m, reason)

    # Fumble lost: retain TDs and field disagreements for source-level review.
    r = _event_rows(target, "fumble_lost")
    rec_y, ret_y = _num(r, "fumble_recovery_1_yards"), _num(r, "return_yards")
    rec_team = r.get("fumble_recovery_1_team", pd.Series(index=r.index, dtype="object")).astype("string")
    post = r.get("posteam", pd.Series(index=r.index, dtype="object")).astype("string")
    defense = r.get("defteam", pd.Series(index=r.index, dtype="object")).astype("string")
    conditions = [
        (_flag(r, "return_touchdown"), "fumble_return_touchdown"),
        (rec_y.notna() & ret_y.notna() & rec_y.ne(ret_y), "recovery_yards_differ_from_return_yards"),
        (rec_team.notna() & post.notna() & rec_team.eq(post), "recovery_team_matches_posteam"),
        (rec_team.notna() & defense.notna() & rec_team.ne(defense) & rec_team.ne(post),
         "recovery_team_matches_neither_posteam_nor_defteam"),
        (ret_y.lt(0), "negative_return_yards"),
    ]
    for m, reason in conditions:
        blocks += _record(r, "fumble_lost", m, reason)

    # Interceptions: all return TDs and negative return-yard cases.
    r = _event_rows(target, "interception")
    y = _num(r, "return_yards")
    for m, reason in [
        (_flag(r, "return_touchdown"), "interception_return_touchdown"),
        (y.lt(0), "negative_interception_return_yards"),
    ]:
        blocks += _record(r, "interception", m, reason)

    # Keep all target-game field goals and conversions: score context is needed
    # to validate points and possession transitions, not merely field quality.
    for event in ("field_goal", "extra_point", "two_point"):
        r = _event_rows(target, event)
        if not r.empty:
            r.insert(0, "audit_event", event)
            r.insert(1, "audit_reason", "score_and_possession_transition_review")
            blocks.append(r)

    if blocks:
        out = pd.concat(blocks, ignore_index=True, sort=False)
        # One play may satisfy several diagnostics; preserve reasons but remove
        # exact duplicate event/reason/play tuples.
        key = [c for c in ("audit_event", "audit_reason", "game_id", "play_id",
                            "_audit_row_index") if c in out]
        out = out.drop_duplicates(subset=key, keep="first")
        preferred = [c for c in _CONTEXT if c in out.columns]
        meta = ["audit_event", "audit_reason", "_audit_row_index"]
        out = out.loc[:, meta + [c for c in preferred if c not in meta]]
        out = out.sort_values(
            [c for c in ("audit_event", "game_id", "play_id", "audit_reason") if c in out],
            kind="stable",
        ).reset_index(drop=True)
    else:
        out = pd.DataFrame(columns=["audit_event", "audit_reason", "game_id", "play_id"])

    counts = (out.groupby(["audit_event", "audit_reason"], dropna=False)
              .size().rename("rows").reset_index().to_dict("records"))
    return {
        "target_game_count": int(len(ids)),
        "target_games_found": int(len(found)),
        "target_pbp_rows": int(len(target)),
        "anomaly_rows_with_reasons": int(len(out)),
        "anomaly_counts": counts,
        "anomalies": out,
        "note": (
            "Row-level diagnostics only. Repeated rows can represent different "
            "reasons for the same play. Field semantics and state transitions "
            "remain unapproved; no event execution or simulation is performed."
        ),
    }
