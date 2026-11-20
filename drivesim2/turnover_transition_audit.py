"""Compact row-level turnover transition audit for frozen target games.

Research only: extracts already-identified fumble/interception rows by source
row index. It does not infer legal possession, simulate returns, or approve
event execution.
"""
from __future__ import annotations

from typing import Any
import pandas as pd

try:
    from drive_decision_index import _classify
except ImportError:
    from .drive_decision_index import _classify


def _series(frame: pd.DataFrame, name: str, default=None) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    return pd.Series(default, index=frame.index)


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(_series(frame, name), errors="coerce")


def _team(frame: pd.DataFrame, name: str) -> pd.Series:
    return _series(frame, name).astype("string")


def _next_live_scrimmage_audit(raw_pbp: pd.DataFrame, turnovers: pd.DataFrame) -> pd.DataFrame:
    required = {"game_id", "play_id", "posteam", "defteam"}
    missing = required - set(raw_pbp.columns)
    if missing:
        raise ValueError(
            f"raw_pbp missing sequence columns for turnover audit: {sorted(missing)}"
        )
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
    for event in turnovers.to_dict("records"):
        base = {
            "_audit_row_index": event["_audit_row_index"],
            "audit_event": event["audit_event"],
            "next_live_play_status": None,
            "next_live_play_id": pd.NA,
            "next_posteam": pd.NA,
            "next_yardline_100": pd.NA,
            "next_qtr": pd.NA,
            "next_game_seconds_remaining": pd.NA,
            "next_possession_relation": "other_or_missing",
        }
        if _numeric(pd.DataFrame([event]), "return_touchdown").eq(1).fillna(False).iloc[0]:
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
        base.update({
            "next_live_play_status": "found",
            "next_live_play_id": next_row.get("play_id", pd.NA),
            "next_posteam": next_team,
            "next_yardline_100": next_row.get("yardline_100", pd.NA),
            "next_qtr": next_row.get("qtr", pd.NA),
            "next_game_seconds_remaining": next_row.get("game_seconds_remaining", pd.NA),
        })
        if pd.notna(next_team) and str(next_team) == str(event.get("defteam")):
            base["next_possession_relation"] = "next_scrimmage_defteam"
        elif pd.notna(next_team) and str(next_team) == str(event.get("posteam")):
            base["next_possession_relation"] = "next_scrimmage_posteam"
        rows.append(base)
    return pd.DataFrame(rows)


def build_turnover_transition_audit(
    raw_pbp: pd.DataFrame,
    anomaly_rows: pd.DataFrame,
) -> dict[str, Any]:
    """Return compact turnover rows and descriptive transition summaries.

    anomaly_rows must contain audit_event and _audit_row_index, as returned by
    extract_target_event_anomalies(). Only those exact source rows are loaded.
    raw_pbp must have a unique index so source-row identity is unambiguous.
    """
    required = {"audit_event", "_audit_row_index"}
    missing = required - set(anomaly_rows.columns)
    if missing:
        raise ValueError(f"anomaly_rows missing columns: {sorted(missing)}")
    if not raw_pbp.index.is_unique:
        raise ValueError("raw_pbp index must be unique for exact row extraction")

    keys = anomaly_rows.loc[
        anomaly_rows["audit_event"].isin(["fumble_lost", "interception"]),
        ["audit_event", "_audit_row_index"],
    ].drop_duplicates()
    if keys.empty:
        empty = pd.DataFrame()
        return {
            "rows": empty,
            "fumbles": empty,
            "interceptions": empty,
            "fumble_recovery_counts": pd.Series(dtype="int64"),
            "interception_return_team_counts": pd.Series(dtype="int64"),
            "note": "No turnover exception rows were supplied.",
        }

    row_ids = keys["_audit_row_index"].tolist()
    absent = [idx for idx in row_ids if idx not in raw_pbp.index]
    if absent:
        raise ValueError(f"{len(absent)} anomaly source row indices absent from raw_pbp")

    source = raw_pbp.loc[row_ids].copy()
    source["_audit_row_index"] = source.index
    audit = keys.merge(
        source, on="_audit_row_index", how="left", validate="many_to_one"
    )

    for side in ("posteam", "defteam"):
        audit[f"{side}_score_delta"] = (
            _numeric(audit, f"{side}_score_post")
            - _numeric(audit, f"{side}_score")
        )

    fumbles = audit.loc[audit["audit_event"].eq("fumble_lost")].copy()
    if not fumbles.empty:
        recovery = _team(fumbles, "fumble_recovery_1_team")
        fumbled = _team(fumbles, "fumbled_1_team")
        offense = _team(fumbles, "posteam")
        defense = _team(fumbles, "defteam")

        # Series assignments avoid NumPy nullable-Boolean dtype failures.
        relation = pd.Series("other_or_missing", index=fumbles.index, dtype="string")
        same_fumbler = recovery.eq(fumbled).fillna(False)
        same_defense = recovery.eq(defense).fillna(False)
        same_posteam = recovery.eq(offense).fillna(False)

        relation.loc[same_fumbler] = "same_team_as_fumbler"
        relation.loc[same_defense & ~same_fumbler] = "defteam"
        relation.loc[same_posteam & ~same_fumbler & ~same_defense] = "posteam_other"
        fumbles["recovery_team_relation"] = relation

        # Do not assume posteam is the fumbling team on kicks. On a punt,
        # posteam is the kicking team and defteam is the receiving team.
        play_type = _series(fumbles, "play_type").astype("string").str.lower()
        is_punt = play_type.eq("punt").fillna(False)
        fumbler_is_offense = _team(fumbles, "fumbled_1_team").eq(offense).fillna(False)
        fumbler_is_defense = _team(fumbles, "fumbled_1_team").eq(defense).fillna(False)
        recovered_by_offense = recovery.eq(offense).fillna(False)
        recovered_by_fumbler = recovery.eq(fumbled).fillna(False)

        interpretation = pd.Series("unresolved_or_other", index=fumbles.index, dtype="string")
        interpretation.loc[recovered_by_fumbler] = "recovered_by_fumbling_team"
        interpretation.loc[
            is_punt & fumbler_is_defense & recovered_by_offense & ~recovered_by_fumbler
        ] = "punt_muff_or_receiving_team_fumble_recovered_by_kicking_team_candidate"
        interpretation.loc[
            ~is_punt & fumbler_is_offense & same_defense & ~recovered_by_fumbler
        ] = "scrimmage_offensive_fumble_recovered_by_defense_candidate"
        interpretation.loc[
            is_punt & fumbler_is_offense & same_defense & ~recovered_by_fumbler
        ] = "punt_kicking_team_fumble_recovered_by_receiving_team_candidate"
        fumbles["fumble_context_classification"] = interpretation

        fumbles["recovery_yards_num"] = _numeric(fumbles, "fumble_recovery_1_yards")
        fumbles["return_yards_num"] = _numeric(fumbles, "return_yards")
        fumbles["recovery_return_yards_equal"] = (
            fumbles["recovery_yards_num"].eq(fumbles["return_yards_num"])
        )
        fumbles["return_touchdown_flag"] = (
            _numeric(fumbles, "return_touchdown").eq(1)
        )
        fumbles["td_team_matches_posteam"] = (
            _team(fumbles, "td_team").eq(_team(fumbles, "posteam"))
        )
        fumbles["td_team_matches_defteam"] = (
            _team(fumbles, "td_team").eq(_team(fumbles, "defteam"))
        )

    interceptions = audit.loc[audit["audit_event"].eq("interception")].copy()
    if not interceptions.empty:
        interceptions["return_team_matches_defteam"] = (
            _team(interceptions, "return_team")
            .eq(_team(interceptions, "defteam"))
        )
        interceptions["return_touchdown_flag"] = (
            _numeric(interceptions, "return_touchdown").eq(1)
        )
        interceptions["td_team_matches_posteam"] = (
            _team(interceptions, "td_team").eq(_team(interceptions, "posteam"))
        )
        interceptions["td_team_matches_defteam"] = (
            _team(interceptions, "td_team").eq(_team(interceptions, "defteam"))
        )

    sequence = _next_live_scrimmage_audit(raw_pbp, audit)
    fumble_counts = (
        fumbles["recovery_team_relation"].value_counts(dropna=False)
        if not fumbles.empty else pd.Series(dtype="int64")
    )
    interception_counts = (
        interceptions["return_team_matches_defteam"].value_counts(dropna=False)
        if not interceptions.empty else pd.Series(dtype="int64")
    )

    preferred = [
        "audit_event", "_audit_row_index", "game_id", "play_id", "desc",
        "posteam", "defteam", "fumbled_1_team", "fumble_recovery_1_team",
        "recovery_team_relation", "fumble_context_classification", "fumble_recovery_1_player_name",
        "fumble_recovery_1_yards", "recovery_yards_num", "return_yards",
        "return_yards_num", "recovery_return_yards_equal", "return_team",
        "return_team_matches_defteam", "return_touchdown",
        "return_touchdown_flag", "td_team", "td_team_matches_posteam",
        "td_team_matches_defteam", "posteam_score_delta", "defteam_score_delta",
        "interception_player_id", "qtr", "game_seconds_remaining",
    ]
    present = [c for c in preferred if c in audit.columns]
    compact = audit.loc[:, present].sort_values(
        ["audit_event", "game_id", "play_id"], kind="stable"
    ).reset_index(drop=True)
    compact = compact.merge(
        sequence, on=["_audit_row_index", "audit_event"],
        how="left", validate="one_to_one",
    )

    return {
        "rows": compact,
        "fumbles": fumbles,
        "interceptions": interceptions,
        "fumble_recovery_counts": fumble_counts,
        "fumble_context_counts": (
            fumbles["fumble_context_classification"].value_counts(dropna=False)
            if not fumbles.empty else pd.Series(dtype="int64")
        ),
        "interception_return_team_counts": interception_counts,
        "next_live_scrimmage": sequence,
        "next_live_scrimmage_counts": (
            sequence["next_possession_relation"].value_counts(dropna=False)
            if not sequence.empty else pd.Series(dtype="int64")
        ),
        "note": (
            "Descriptive PBP relationships only. Recovery-yard and return-yard "
            "fields are kept separate. The report does not determine legal "
            "possession after an out-of-bounds fumble, muff, kick recovery, or "
            "return, and does not approve event execution. The next live "
            "scrimmage row is reported for non-return-touchdown turnovers as "
            "an observed sequence diagnostic, not a rule-based inferred spot."
        ),
    }
