"""Compact row-level turnover transition audit for frozen target games.

Research only: extracts already-identified fumble/interception rows by source
row index. It does not infer legal possession, simulate returns, or approve
event execution.
"""
from __future__ import annotations

from typing import Any
import pandas as pd


def _series(frame: pd.DataFrame, name: str, default=None) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    return pd.Series(default, index=frame.index)


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(_series(frame, name), errors="coerce")


def _team(frame: pd.DataFrame, name: str) -> pd.Series:
    return _series(frame, name).astype("string")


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
        "note": (
            "Descriptive PBP relationships only. Recovery-yard and return-yard "
            "fields are kept separate. The report does not determine legal "
            "possession after an out-of-bounds fumble, muff, kick recovery, or "
            "return, and does not approve event execution."
        ),
    }
