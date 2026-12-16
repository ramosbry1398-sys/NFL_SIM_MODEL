"""Pregame kicker-specific extra-point conversion profiles.

Rates are calculated only from attempts before the target season/week. The
team's most recently used kicker is selected, and that player's prior XP
conversion percentage is used when the player meets the minimum sample.
Teams without a supported kicker profile use the league-wide pregame rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class KickerXPProfileError(ValueError):
    """Raised when historical extra-point data cannot support a profile."""


@dataclass(frozen=True)
class KickerXPProfile:
    team_rates: dict[str, float]
    team_kickers: dict[str, str]
    league_rate: float
    league_attempts: int


def _made_result(value: Any) -> bool | None:
    if value is None or pd.isna(value):
        return None
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"good", "made", "success", "successful", "converted"}:
        return True
    if normalized in {
        "missed", "miss", "blocked", "no_good", "failed",
        "failure", "not_converted", "unsuccessful",
    }:
        return False
    return None


def build_kicker_xp_profile(
    raw_pbp: pd.DataFrame,
    target_season: int,
    target_week: int,
    min_kicker_attempts: int = 10,
) -> KickerXPProfile:
    """Build team-to-current-kicker XP rates using strictly pregame PBP.

    The active kicker for each team is the most recently observed kicker on an
    extra-point attempt. That kicker's historical rate is calculated across
    all teams before the target cutoff. If the kicker has fewer than
    min_kicker_attempts, the team is omitted from team_rates and the caller
    falls back to league_rate.
    """
    if type(target_season) is not int or type(target_week) is not int:
        raise ValueError("target_season and target_week must be integers")
    if type(min_kicker_attempts) is not int or min_kicker_attempts < 1:
        raise ValueError("min_kicker_attempts must be a positive integer")

    required = {
        "season", "week", "posteam", "kicker_player_id",
        "extra_point_attempt", "extra_point_result",
    }
    missing = required - set(raw_pbp.columns)
    if missing:
        raise KickerXPProfileError(
            f"raw_pbp is missing required columns: {sorted(missing)}"
        )

    frame = raw_pbp.copy()
    frame["_season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["_week"] = pd.to_numeric(frame["week"], errors="coerce")
    frame = frame.loc[
        (frame["_season"] * 100 + frame["_week"])
        < (target_season * 100 + target_week)
    ].copy()
    if "season_type" in frame.columns:
        frame = frame.loc[
            frame["season_type"].astype("string").str.upper().eq("REG")
        ].copy()
    attempts = pd.to_numeric(
        frame["extra_point_attempt"], errors="coerce"
    ).fillna(0).eq(1)
    frame = frame.loc[attempts].copy()
    frame["_made"] = frame["extra_point_result"].map(_made_result)
    frame = frame.dropna(subset=["posteam", "kicker_player_id", "_made"]).copy()
    if frame.empty:
        raise KickerXPProfileError(
            "no valid pregame regular-season extra-point attempts remain"
        )

    frame["posteam"] = frame["posteam"].astype(str)
    frame["kicker_player_id"] = frame["kicker_player_id"].astype(str)
    frame["_made"] = frame["_made"].astype(bool)
    league_attempts = int(len(frame))
    league_rate = float(frame["_made"].mean())

    # Sort by explicit chronology where available; input order is the final
    # stable tie-breaker for source rows sharing the same game/play key.
    sort_columns = [
        column for column in
        ("_season", "_week", "game_date", "game_id", "play_id")
        if column in frame.columns
    ]
    if sort_columns:
        frame = frame.sort_values(sort_columns, kind="stable")

    latest_team_rows = frame.dropna(subset=["kicker_player_id"]).groupby(
        "posteam", sort=False
    ).tail(1)
    team_kickers = {
        str(row.posteam): str(row.kicker_player_id)
        for row in latest_team_rows.itertuples(index=False)
    }

    player_rates = (
        frame.groupby("kicker_player_id")["_made"]
        .agg(["size", "mean"])
        .rename(columns={"size": "attempts", "mean": "rate"})
    )
    team_rates: dict[str, float] = {}
    for team, kicker_id in team_kickers.items():
        stats = player_rates.loc[kicker_id]
        if int(stats["attempts"]) >= min_kicker_attempts:
            team_rates[team] = float(stats["rate"])

    return KickerXPProfile(
        team_rates=team_rates,
        team_kickers=team_kickers,
        league_rate=league_rate,
        league_attempts=league_attempts,
    )
