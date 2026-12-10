"""Read-only structured special-transition audit helpers.

These helpers summarize raw nflverse PBP flags and pair flagged events to the
next live scrimmage row for manual/source-semantic review. They do not authorize
or execute any empirical transition.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


IDENTITY = ("season", "week", "game_id", "play_id")
FLAG_COLUMNS = (
    "kickoff_attempt", "own_kickoff_recovery", "punt_attempt", "punt_blocked",
    "field_goal_attempt", "return_touchdown", "penalty",
)
DETAIL_COLUMNS = (
    "season_type", "game_date", "play_type", "desc", "description",
    "posteam", "defteam", "return_team", "td_team",
    "kickoff_returner_player_id", "punt_returner_player_id",
    "fumble_recovery_1_team", "fumble_recovery_1_player_id",
    "field_goal_result", "penalty_team", "penalty_type", "penalty_yards",
    "qtr", "game_seconds_remaining", "yardline_100", "down", "ydstogo",
    "no_play", "pass_attempt", "rush_attempt", "sack", "qb_scramble",
)


def _flag(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip().str.lower()
    return numeric.eq(1) | text.isin({"true", "t", "yes", "y"})


def _first_present(frame: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    for name in names:
        if name in frame:
            return frame[name].astype("string")
    return pd.Series(pd.NA, index=frame.index, dtype="string")


def audit_special_transition_rows(raw_pbp: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return structured count reconciliation and row-level next-live context.

    The function deliberately reports archive-wide and regular-season counts
    separately. It retains both structured flags and descriptive-text matches
    so filter/count discrepancies can be traced to exact source rows.
    """
    missing = set(IDENTITY) - set(raw_pbp.columns)
    if missing:
        raise ValueError(f"raw_pbp missing identity columns: {sorted(missing)}")
    frame = raw_pbp.copy()
    frame["_play_id_num"] = pd.to_numeric(frame["play_id"], errors="coerce")
    frame = frame.loc[frame["_play_id_num"].notna()].copy()
    frame["_season_type"] = (
        frame["season_type"].astype("string").str.upper()
        if "season_type" in frame else pd.Series("UNKNOWN", index=frame.index, dtype="string")
    )
    flag_names = [name for name in FLAG_COLUMNS if name in frame]
    for name in flag_names:
        frame[f"_flag_{name}"] = _flag(frame[name])
    desc = _first_present(frame, ("desc", "description")).fillna("").str.lower()
    frame["_description_special_match"] = desc.str.contains(
        r"kickoff|onside|punt|field goal|blocked|muff|recovered|return",
        regex=True,
        na=False,
    )
    frame["_live_scrimmage"] = False
    for name in ("pass_attempt", "rush_attempt", "sack", "qb_scramble"):
        if name in frame:
            frame["_live_scrimmage"] |= _flag(frame[name])
    if "play_type" in frame:
        frame["_live_scrimmage"] |= frame["play_type"].astype("string").str.lower().isin(
            {"pass", "run"}
        )
    if "no_play" in frame:
        frame["_live_scrimmage"] &= ~_flag(frame["no_play"])

    def count(mask: pd.Series) -> int:
        return int(mask.fillna(False).sum())

    summary: dict[str, Any] = {
        "rows_scanned": int(len(frame)),
        "season_type_counts": {
            str(k): int(v) for k, v in frame["_season_type"].value_counts(dropna=False).items()
        },
        "structured_flag_counts_all": {
            name: count(frame[f"_flag_{name}"]) for name in flag_names
        },
        "structured_flag_counts_regular_season": {
            name: count(frame.loc[frame["_season_type"].eq("REG"), f"_flag_{name}"])
            for name in flag_names
        },
        "description_special_match_count_all": count(frame["_description_special_match"]),
        "description_special_match_count_regular_season": count(
            frame.loc[frame["_season_type"].eq("REG"), "_description_special_match"]
        ),
    }
    event_mask = frame[[f"_flag_{name}" for name in flag_names]].any(axis=1) if flag_names else pd.Series(False, index=frame.index)
    event_mask |= frame["_description_special_match"]
    events = frame.loc[event_mask].copy().sort_values(
        ["game_id", "_play_id_num"], kind="stable"
    )
    live = frame.loc[frame["_live_scrimmage"]].sort_values(
        ["game_id", "_play_id_num"], kind="stable"
    )
    live_by_game = {
        game_id: group.reset_index(drop=True)
        for game_id, group in live.groupby("game_id", sort=False)
    }

    output: list[dict[str, Any]] = []
    for event in events.to_dict("records"):
        game_id = event["game_id"]
        event_play = float(event["_play_id_num"])
        is_return_td = bool(event.get("_flag_return_touchdown", False))
        group = live_by_game.get(game_id)
        next_row = None
        if group is not None and not is_return_td:
            ids = group["_play_id_num"].to_numpy(dtype=float)
            pos = int(ids.searchsorted(event_play, side="right"))
            if pos < len(group):
                next_row = group.iloc[pos]
        row = {name: event.get(name) for name in IDENTITY + DETAIL_COLUMNS if name in frame.columns}
        row.update({
            "structured_kickoff_attempt": bool(event.get("_flag_kickoff_attempt", False)),
            "structured_own_kickoff_recovery": bool(event.get("_flag_own_kickoff_recovery", False)),
            "structured_punt_attempt": bool(event.get("_flag_punt_attempt", False)),
            "structured_punt_blocked": bool(event.get("_flag_punt_blocked", False)),
            "structured_field_goal_attempt": bool(event.get("_flag_field_goal_attempt", False)),
            "structured_return_touchdown": is_return_td,
            "structured_penalty": bool(event.get("_flag_penalty", False)),
            "description_special_match": bool(event.get("_description_special_match", False)),
            "next_live_status": (
                "not_paired_return_touchdown" if is_return_td
                else "paired" if next_row is not None
                else "missing_next_live_scrimmage"
            ),
        })
        next_fields = (
            "play_id", "posteam", "defteam", "yardline_100", "down", "ydstogo",
            "qtr", "game_seconds_remaining", "play_type",
        )
        for field in next_fields:
            row[f"next_live_{field}"] = (
                next_row.get(field) if next_row is not None else None
            )
        row["next_live_play_gap"] = (
            float(next_row["_play_id_num"]) - event_play
            if next_row is not None else None
        )
        output.append(row)

    detail = pd.DataFrame(output)
    summary["event_rows_exported"] = int(len(detail))
    summary["next_live_status_counts"] = (
        {str(k): int(v) for k, v in detail["next_live_status"].value_counts().items()}
        if not detail.empty else {}
    )
    summary["flagged_rows_with_multiple_structured_event_flags"] = (
        int((detail[[c for c in detail.columns if c.startswith("structured_") and c != "structured_penalty"]].sum(axis=1) > 1).sum())
        if not detail.empty else 0
    )
    return summary, detail



def audit_penalty_transition_rows(raw_pbp: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return structured penalty inventory and row-level pre/post-play context.

    This is an evidence report only. It deliberately does not label penalties
    accepted, declined, offsetting, live-ball, or dead-ball: those decisions
    require validated source semantics beyond the presence of penalty flags.
    """
    summary, detail = audit_special_transition_rows(raw_pbp)
    if "structured_penalty" not in detail:
        raise ValueError("penalty audit could not construct structured penalty flags")
    penalties = detail.loc[detail["structured_penalty"].fillna(False)].copy()

    source = raw_pbp.copy()
    source["_play_id_num"] = pd.to_numeric(source["play_id"], errors="coerce")
    source = source.loc[source["_play_id_num"].notna()].copy()
    penalty_source = source.loc[
        _flag(source["penalty"])
        if "penalty" in source
        else pd.Series(False, index=source.index)
    ].copy()

    fields = (
        "penalty_team", "penalty_type", "penalty_yards", "no_play",
        "posteam", "defteam", "play_type", "desc", "down", "ydstogo",
        "yardline_100", "yards_gained", "first_down_penalty",
        "game_seconds_remaining", "qtr",
    )
    field_report: dict[str, Any] = {}
    for name in fields:
        if name not in penalty_source:
            field_report[name] = {"present": False, "non_null": 0, "value_counts": {}}
            continue
        values = penalty_source[name]
        counts = values.astype("string").fillna("<NULL>").value_counts().head(30)
        field_report[name] = {
            "present": True,
            "non_null": int(values.notna().sum()),
            "value_counts": {str(k): int(v) for k, v in counts.items()},
        }

    result = {
        "structured_penalty_rows": int(len(penalty_source)),
        "penalty_field_report": field_report,
        "next_live_status_counts": (
            {str(k): int(v) for k, v in penalties["next_live_status"].value_counts().items()}
            if not penalties.empty else {}
        ),
        "classification_policy": (
            "No accepted/declined/offsetting/enforcement classification is inferred."
        ),
    }
    # Preserve literal source-row adjacency. The older next_live_* fields above
    # intentionally skip dead-ball/no-play/special-team rows; they are useful
    # context but are not penalty-enforcement pairings. These source_next_* fields
    # expose the immediate subsequent rows without skipping any intervening event.
    source_order = source.sort_values(
        ["game_id", "_play_id_num"], kind="stable"
    ).reset_index(drop=True)
    source_order["_source_sequence_position"] = range(len(source_order))
    source_fields = (
        "play_id", "posteam", "defteam", "play_type", "desc",
        "penalty", "penalty_team", "penalty_type", "penalty_yards",
        "no_play", "down", "ydstogo", "yardline_100", "yards_gained",
        "first_down_penalty", "qtr", "game_seconds_remaining",
        "pass_attempt", "rush_attempt", "sack", "qb_scramble",
        "interception", "fumble_lost", "touchdown", "safety",
        "return_yards", "punt_attempt", "kickoff_attempt",
        "field_goal_attempt", "extra_point_attempt",
    )
    available_source_fields = [
        name for name in source_fields if name in source_order.columns
    ]
    position_by_identity: dict[tuple[Any, float], int] = {}
    for position, row in source_order[["game_id", "_play_id_num"]].iterrows():
        key = (row["game_id"], float(row["_play_id_num"]))
        if key in position_by_identity:
            raise ValueError(
                "raw_pbp contains duplicate game_id/play_id identities; "
                "cannot construct unambiguous penalty source-row sequence"
            )
        position_by_identity[key] = int(position)

    for offset in range(1, 5):
        penalties[f"source_next_{offset}_position"] = pd.NA
        for field in available_source_fields:
            penalties[f"source_next_{offset}_{field}"] = pd.NA

    penalties["source_sequence_position"] = pd.NA
    for idx, penalty in penalties.iterrows():
        key = (penalty.get("game_id"), float(penalty.get("play_id")))
        position = position_by_identity.get(key)
        if position is None:
            raise ValueError(
                f"penalty row {key!r} is missing from ordered raw_pbp source"
            )
        penalties.at[idx, "source_sequence_position"] = position
        for offset in range(1, 5):
            next_position = position + offset
            if next_position >= len(source_order):
                continue
            next_row = source_order.iloc[next_position]
            if next_row["game_id"] != penalty.get("game_id"):
                continue
            penalties.at[idx, f"source_next_{offset}_position"] = next_position
            for field in available_source_fields:
                penalties.at[idx, f"source_next_{offset}_{field}"] = next_row.get(field)

    result["source_sequence_policy"] = (
        "source_next_1..4 are immediate subsequent rows in stable game_id/play_id "
        "order; no intervening rows are skipped and no enforcement ruling is inferred."
    )
    result["duplicate_game_play_identity_count"] = int(
        source_order.duplicated(["game_id", "_play_id_num"], keep=False).sum()
    )
    return result, penalties
