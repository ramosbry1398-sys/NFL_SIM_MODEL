"""Selected-target-pool event outcome completeness audit (research only).

Counts event support using the same strict pregame cutoff and four-tier
backoff order as EmpiricalEventSampler, then independently counts rows whose
execution-critical outcome fields are populated. It never samples or executes.
"""
from __future__ import annotations

from typing import Any
import pandas as pd

try:
    from special_event_sampler import _EVENT_SPECS
except ImportError:  # package-style import
    from .special_event_sampler import _EVENT_SPECS


# Only fields needed to resolve the event's basic outcome/state transition.
# Player attribution and descriptive flags are profiled but not required.
_REQUIRED = {
    "field_goal": ("field_goal_result", "kick_distance"),
    "punt": ("punt_blocked", "kick_distance", "return_yards", "return_touchdown",
             "punt_inside_twenty", "punt_in_endzone", "punt_out_of_bounds",
             "punt_downed", "punt_fair_catch"),
    # nflverse raw PBP uses return_yards/touchback rather than the
    # kickoff_return_yards/kickoff_touchback names in the exploratory spec.
    "kickoff": ("kick_distance", "kickoff_return_yards", "kickoff_touchback",
                "kickoff_in_endzone", "kickoff_out_of_bounds", "kickoff_downed",
                "kickoff_fair_catch", "return_touchdown"),
    "extra_point": ("extra_point_result",),
    "two_point": ("two_point_conv_result",),
    "penalty": ("penalty_type", "penalty_yards", "penalty_team"),
    "interception": ("return_yards", "return_touchdown"),
    "fumble_lost": ("fumble_recovery_1_team", "return_yards", "return_touchdown"),
}
_NUMERIC = {
    "kick_distance", "return_yards", "touchback", "punt_blocked",
    "penalty_yards", "return_touchdown", "punt_inside_twenty",
    "punt_in_endzone", "punt_out_of_bounds", "punt_downed",
    "punt_fair_catch", "kickoff_in_endzone", "kickoff_out_of_bounds",
    "kickoff_downed", "kickoff_fair_catch",
}
_ALIASES = {
    "kickoff_return_yards": "return_yards",
    "kickoff_touchback": "touchback",
}


def _recent_mask(frame: pd.DataFrame, recent_weeks: int) -> pd.Series:
    keys = pd.to_numeric(frame["season"], errors="coerce") * 100 + pd.to_numeric(
        frame["week"], errors="coerce"
    )
    distinct = sorted(keys.dropna().unique())
    chosen = set(distinct[-recent_weeks:])
    return keys.isin(chosen)


def _tier_frames(rows: pd.DataFrame, team_col: str, team: str,
                 recent: pd.Series) -> dict[str, pd.DataFrame]:
    team_mask = rows[team_col].astype("string").eq(str(team))
    return {
        "team_recent": rows.loc[team_mask & recent],
        "team_full": rows.loc[team_mask],
        "league_recent": rows.loc[recent],
        "league_full": rows,
    }


def _resolved_required(event: str, columns: set[str]) -> tuple[list[str], dict[str, str]]:
    actual, aliases = [], {}
    for field in _REQUIRED[event]:
        resolved = field if field in columns else _ALIASES.get(field)
        if resolved is None or resolved not in columns:
            actual.append(field)
        else:
            actual.append(resolved)
            if resolved != field:
                aliases[field] = resolved
    return actual, aliases


def _usable_mask(frame: pd.DataFrame, required: list[str]) -> pd.Series:
    if not required:
        return pd.Series(True, index=frame.index)
    ok = frame[required].notna().all(axis=1)
    for col in required:
        if col in _NUMERIC:
            values = pd.to_numeric(frame[col], errors="coerce")
            ok &= values.notna()
    return ok


def audit_target_pool_outcomes(
    raw_pbp: pd.DataFrame,
    target_games: pd.DataFrame,
    recent_weeks: int = 8,
    min_sample: int = 30,
    events: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Return 2 * games * events rows, including selected-tier usable counts.

    Same-date rows are excluded conservatively. 'selected_source' mirrors the
    existing sampler's support tier based on event-row count. 'selected_tier
    usable' then reveals whether that selected pool actually has min_sample
    complete rows; no silent promotion to another tier occurs.
    """
    if recent_weeks < 1 or min_sample < 1:
        raise ValueError("recent_weeks and min_sample must be positive")
    target_required = {
        "game_id", "season", "week", "game_date", "home_team", "away_team"
    }
    missing_targets = target_required - set(target_games.columns)
    if missing_targets:
        raise ValueError(f"target_games missing columns: {sorted(missing_targets)}")
    selected = tuple(events or _EVENT_SPECS.keys())
    unknown = set(selected) - set(_EVENT_SPECS)
    if unknown:
        raise ValueError(f"unknown events: {sorted(unknown)}")

    needed = {"season", "week", "game_date", "play_type"}
    for event in selected:
        spec = _EVENT_SPECS[event]
        needed.add(spec["team_col"])
        needed.update(spec["mask_columns"])
        # Required fields may be aliases; include those present in source.
        needed.update(_REQUIRED[event])
        needed.update(v for k, v in _ALIASES.items()
                      if k in _REQUIRED[event])
    missing_raw = needed - set(raw_pbp.columns)
    # Optional outcome columns are profiled as missing rather than causing
    # the whole audit to abort. Event masks and grouping fields are mandatory.
    structural = {"season", "week", "game_date", "play_type"}
    for event in selected:
        structural.add(_EVENT_SPECS[event]["team_col"])
        structural.update(_EVENT_SPECS[event]["mask_columns"])
        structural.update(_EVENT_SPECS[event]["required"])
        structural.update(_EVENT_SPECS[event]["nonnull"])
    missing_structural = structural - set(raw_pbp.columns)
    if missing_structural:
        raise ValueError(f"raw_pbp missing structural columns: {sorted(missing_structural)}")

    compact_cols = [c for c in needed if c in raw_pbp.columns]
    frame = raw_pbp.loc[:, compact_cols].copy()
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["week"] = pd.to_numeric(frame["week"], errors="coerce")
    frame["_date"] = pd.to_datetime(frame["game_date"], errors="coerce").dt.date

    games = target_games.copy()
    games["season"] = pd.to_numeric(games["season"], errors="raise").astype(int)
    games["week"] = pd.to_numeric(games["week"], errors="raise").astype(int)
    games["game_date"] = pd.to_datetime(games["game_date"], errors="raise").dt.strftime("%Y-%m-%d")

    cache: dict[tuple[int, int, str], tuple[pd.DataFrame, pd.Series]] = {}
    output: list[dict[str, Any]] = []
    for game in games.sort_values(["season", "week", "game_date", "game_id"]).itertuples(index=False):
        key = (int(game.season), int(game.week), str(game.game_date))
        if key not in cache:
            cutoff = frame.loc[
                (frame["season"] * 100 + frame["week"] < key[0] * 100 + key[1])
                & (frame["_date"] < pd.Timestamp(key[2]).date())
            ].copy().reset_index(drop=True)
            cache[key] = (cutoff, _recent_mask(cutoff, recent_weeks))
        cutoff, recent = cache[key]

        for role, team in (("home", game.home_team), ("away", game.away_team)):
            for event in selected:
                spec = _EVENT_SPECS[event]
                mask = spec["mask"](cutoff).fillna(False)
                event_rows = cutoff.loc[mask].copy()
                team_col = spec["team_col"]
                required, aliases = _resolved_required(event, set(event_rows.columns))
                missing_required = [f for f in _REQUIRED[event]
                                    if (f not in event_rows.columns
                                        and _ALIASES.get(f) not in event_rows.columns)]
                tiers = _tier_frames(event_rows, team_col, str(team), recent.loc[event_rows.index])
                tier_counts = {name: int(len(part)) for name, part in tiers.items()}
                selected_source = next(
                    (name for name in ("team_recent", "team_full", "league_recent", "league_full")
                     if tier_counts[name] >= min_sample), None
                )
                tier_usable = {
                    name: int(_usable_mask(part, required).sum()) if not missing_required else 0
                    for name, part in tiers.items()
                }
                selected_usable = (
                    tier_usable[selected_source] if selected_source is not None else 0
                )
                profile = {}
                for col in _REQUIRED[event]:
                    resolved = col if col in event_rows.columns else _ALIASES.get(col)
                    if resolved and resolved in event_rows.columns:
                        s = event_rows[resolved]
                        profile[col] = {
                            "source_column": resolved,
                            "non_null": int(s.notna().sum()),
                            "rows": int(len(s)),
                            "non_null_rate": float(s.notna().mean()) if len(s) else 0.0,
                            "examples": s.dropna().astype(str).drop_duplicates().head(6).tolist(),
                        }
                    else:
                        profile[col] = {"source_column": None, "non_null": 0,
                                        "rows": int(len(event_rows)), "non_null_rate": 0.0,
                                        "examples": []}
                gate = "blocked" if missing_required or selected_usable < min_sample else "field_complete"
                if event == "penalty":
                    gate = "blocked_rule_decision_layer"
                output.append({
                    "game_id": str(game.game_id), "season": key[0], "week": key[1],
                    "game_date": key[2], "team_role": role, "team": str(team),
                    "event": event, "event_rows_pregame": int(len(event_rows)),
                    "tier_counts": tier_counts, "selected_source": selected_source,
                    "tier_usable_counts": tier_usable,
                    "selected_tier_usable": int(selected_usable),
                    "min_sample": int(min_sample),
                    "selected_tier_field_complete": bool(
                        selected_source is not None and selected_usable >= min_sample
                        and not missing_required
                    ),
                    "missing_required_columns": missing_required,
                    "resolved_aliases": aliases,
                    "required_field_profile": profile,
                    "execution_gate": gate,
                })
    return pd.DataFrame(output)
