"""DriveSim 2 empirical statline simulator.

A new research-first simulation core. It does not import or wrap DriveSim 1
or the recovered legacy engine. It uses pregame-only historical team
tendencies, situation-specific empirical play outcomes, player usage, and
player-specific outcome pools to generate complete offensive player statlines.

This first core deliberately prioritizes player-statline quality over exact
NFL officiating, special-teams, and clock-rule fidelity. No synthetic play
outcomes are generated: if empirical support is absent, it fails closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd


class SimulationDataError(RuntimeError):
    """Raised when required pregame data or empirical support is unavailable."""


@dataclass(frozen=True)
class SimConfig:
    n_simulations: int = 100
    recent_weeks: int = 8
    recent_team_games: int = 12
    min_situation_plays: int = 20
    min_outcome_pool: int = 20
    min_player_outcomes: int = 20
    recency_decay: float = 0.88
    roster_lookback_weeks: int = 10
    receiver_efficiency_shrinkage: float = 20.0
    min_plays_per_team: int = 35
    max_plays_per_team: int = 90


_STAT_COLUMNS = (
    "pass_attempts", "completions", "passing_yards", "passing_tds",
    "interceptions", "sacks_taken", "carries", "rushing_yards",
    "rushing_tds", "targets", "receptions", "receiving_yards",
    "receiving_tds", "fumbles_lost",
)
_POS_ALIASES = {
    "QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB",
    "WR": "WR", "TE": "TE",
}
_REQUIRED_PBP = {
    "season", "week", "game_id", "game_date", "posteam", "action",
    "down_bucket", "distance_bucket", "field_bucket", "yards_gained",
}
_REQUIRED_PLAYERS = {
    "season", "week", "team", "player_id", "position_clean",
    "carries", "targets", "receptions",
}
_REQUIRED_SITUATION = {
    "season", "week", "posteam", "down_bucket", "distance_bucket",
    "field_bucket", "action", "play_count",
}
_REQUIRED_WEEKLY = {"season", "week", "posteam", "action", "play_count"}
_REQUIRED_POSITION = {"season", "week", "team", "model_position", "carries_sum", "targets_sum"}


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise SimulationDataError(f"{name} missing required columns: {sorted(missing)}")


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _flag(row: pd.Series, column: str) -> bool:
    return _num(row.get(column), 0.0) == 1.0


def _position(value: Any) -> str:
    raw = str(value).strip().upper()
    return _POS_ALIASES.get(raw, raw)


def _week_key(frame: pd.DataFrame) -> pd.Series:
    return (
        pd.to_numeric(frame["season"], errors="coerce") * 100
        + pd.to_numeric(frame["week"], errors="coerce")
    )


def _pregame(frame: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    keys = _week_key(frame)
    target_key = int(season) * 100 + int(week)
    return frame.loc[keys < target_key].copy()


def _recent_filter(frame: pd.DataFrame, recent_weeks: int) -> tuple[pd.DataFrame, dict[int, int]]:
    if frame.empty:
        return frame.copy(), {}
    keys = sorted(int(x) for x in _week_key(frame).dropna().unique())
    chosen = keys[-recent_weeks:]
    rank = {key: len(chosen) - 1 - i for i, key in enumerate(chosen)}
    out = frame.loc[_week_key(frame).isin(chosen)].copy()
    out["_week_key"] = _week_key(out).astype(int)
    out["_age"] = out["_week_key"].map(rank).astype(float)
    return out, rank


def _weighted_count(frame: pd.DataFrame, value_col: str, config: SimConfig) -> float:
    if frame.empty:
        return 0.0
    values = pd.to_numeric(frame[value_col], errors="coerce").fillna(0.0)
    weights = np.power(config.recency_decay, frame["_age"].to_numpy(dtype=float))
    return float(np.sum(values.to_numpy(dtype=float) * weights))


def _bucket_down(value: Any) -> str:
    try:
        down = int(float(value))
    except (TypeError, ValueError):
        return "none"
    return str(down) if down in (1, 2, 3, 4) else "none"


def _bucket_distance(value: Any) -> str:
    yards = _num(value, 10.0)
    if yards <= 2:
        return "short"
    if yards <= 5:
        return "medium"
    if yards <= 10:
        return "long"
    return "very_long"


def _bucket_field(yardline_100: Any) -> str:
    y = _num(yardline_100, 50.0)
    if y <= 10:
        return "goal"
    if y <= 20:
        return "red_zone"
    if y <= 40:
        return "plus"
    if y <= 60:
        return "midfield"
    return "backed_up"


def _normalise_weights(values: Iterable[float]) -> np.ndarray:
    weights = np.asarray(list(values), dtype=float)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if weights.sum() <= 0:
        return np.ones(len(weights), dtype=float) / max(1, len(weights))
    return weights / weights.sum()


def _weighted_choice(frame: pd.DataFrame, weights: Iterable[float], rng: np.random.Generator) -> pd.Series:
    if frame.empty:
        raise SimulationDataError("Cannot select a player from an empty role pool")
    probs = _normalise_weights(weights)
    idx = int(rng.choice(len(frame), p=probs))
    return frame.iloc[idx]


def _make_profiles(
    player_games: pd.DataFrame,
    pbp: pd.DataFrame,
    season: int,
    week: int,
    config: SimConfig,
    roster: pd.DataFrame | None,
) -> pd.DataFrame:
    hist = _pregame(player_games, season, week)
    if hist.empty:
        raise SimulationDataError("No pregame player-game history exists for this target")
    hist, rank = _recent_filter(hist, config.roster_lookback_weeks)
    if hist.empty:
        raise SimulationDataError("No player usage history exists inside the configured lookback")
    hist["player_id"] = hist["player_id"].astype("string")
    hist["team"] = hist["team"].astype("string")
    hist["_position"] = hist["position_clean"].map(_position)
    metric_cols = [
        c for c in ("carries", "targets", "receptions", "passing_yards",
                    "rushing_yards", "receiving_yards", "offense_snaps",
                    "offense_pct", "passing_tds", "rushing_tds", "receiving_tds")
        if c in hist.columns
    ]
    for col in metric_cols:
        hist[col] = pd.to_numeric(hist[col], errors="coerce").fillna(0.0)
    weights = np.power(config.recency_decay, hist["_age"].to_numpy(dtype=float))
    hist["_recency_weight"] = weights
    for col in metric_cols:
        hist[f"_{col}_weighted"] = hist[col] * hist["_recency_weight"]

    grouped = hist.sort_values("_week_key").groupby(["team", "player_id"], dropna=False)
    profiles = grouped.agg(
        player_name=("player_name", "last") if "player_name" in hist else ("player_id", "last"),
        position=("_position", "last"),
        last_week=("_week_key", "max"),
        games=("player_id", "size"),
        **{f"{col}_w": (f"_{col}_weighted", "sum") for col in metric_cols},
    ).reset_index()

    # Player-specific empirical play outcomes and role volume are derived only
    # from pregame PBP rows. The actual target-week player IDs are never sampled.
    pbp_pre = _pregame(pbp, season, week)
    pbp_pre = pbp_pre.loc[pbp_pre["action"].astype("string").str.lower().isin(["pass", "run"])].copy()
    pbp_pre["posteam"] = pbp_pre["posteam"].astype("string")
    pbp_pre["_week_key"] = _week_key(pbp_pre).astype(int)
    recent_pbp, _ = _recent_filter(pbp_pre, config.roster_lookback_weeks)
    if not recent_pbp.empty:
        recent_pbp["posteam"] = recent_pbp["posteam"].astype("string")
        recent_pbp["_passer"] = recent_pbp.get("passer_player_id", pd.Series(index=recent_pbp.index, dtype="string")).astype("string")
        recent_pbp["_rusher"] = recent_pbp.get("rusher_player_id", pd.Series(index=recent_pbp.index, dtype="string")).astype("string")
        recent_pbp["_receiver"] = recent_pbp.get("receiver_player_id", pd.Series(index=recent_pbp.index, dtype="string")).astype("string")
        recent_pbp["_pw"] = np.power(config.recency_decay, recent_pbp["_age"].to_numpy(dtype=float))
        pass_counts = recent_pbp.loc[recent_pbp["action"].eq("pass")].groupby(["posteam", "_passer"])["_pw"].sum()
        rush_counts = recent_pbp.loc[recent_pbp["action"].eq("run")].groupby(["posteam", "_rusher"])["_pw"].sum()
        target_counts = recent_pbp.loc[recent_pbp["action"].eq("pass")].groupby(["posteam", "_receiver"])["_pw"].sum()
        profiles["_pid"] = profiles["player_id"].astype("string")
        profiles["_team"] = profiles["team"].astype("string")
        profiles["passer_plays_w"] = [
            _num(pass_counts.get((t, p), 0)) for t, p in zip(profiles["_team"], profiles["_pid"])
        ]
        profiles["rusher_plays_w"] = [
            _num(rush_counts.get((t, p), 0)) for t, p in zip(profiles["_team"], profiles["_pid"])
        ]
        profiles["targets_pbp_w"] = [
            _num(target_counts.get((t, p), 0)) for t, p in zip(profiles["_team"], profiles["_pid"])
        ]
        profiles = profiles.drop(columns=["_pid", "_team"])
    else:
        profiles["passer_plays_w"] = 0.0
        profiles["rusher_plays_w"] = 0.0
        profiles["targets_pbp_w"] = 0.0

    profiles["position"] = profiles["position"].map(_position)
    profiles["player_name"] = profiles["player_name"].fillna(profiles["player_id"])
    profiles["player_id"] = profiles["player_id"].astype("string")

    if roster is not None:
        _require(roster, {"team", "player_id"}, "pregame_roster")
        allowed = roster.copy()
        allowed["team"] = allowed["team"].astype("string")
        allowed["player_id"] = allowed["player_id"].astype("string")
        if "position" in allowed:
            allowed["position"] = allowed["position"].map(_position)
        profiles = profiles.merge(
            allowed[[c for c in ("team", "player_id", "position", "player_name") if c in allowed.columns]],
            on=["team", "player_id"], how="right", suffixes=("", "_roster"),
        )
        if "position_roster" in profiles:
            profiles["position"] = profiles["position_roster"].fillna(profiles["position"])
            profiles = profiles.drop(columns=["position_roster"])
        if "player_name_roster" in profiles:
            profiles["player_name"] = profiles["player_name_roster"].fillna(profiles["player_name"])
            profiles = profiles.drop(columns=["player_name_roster"])
        profiles["position"] = profiles["position"].fillna("UNK")
        profiles["player_name"] = profiles["player_name"].fillna(profiles["player_id"])
        for col in ("carries_w", "targets_w", "receptions_w", "passing_yards_w",
                    "rushing_yards_w", "receiving_yards_w", "offense_snaps_w",
                    "offense_pct_w", "passing_tds_w", "rushing_tds_w", "receiving_tds_w",
                    "passer_plays_w", "rusher_plays_w", "targets_pbp_w", "games"):
            if col not in profiles:
                profiles[col] = 0.0
            profiles[col] = pd.to_numeric(profiles[col], errors="coerce").fillna(0.0)

    # Keep only the latest team assignment for a player who changed teams.
    profiles = profiles.sort_values("last_week").drop_duplicates("player_id", keep="last")
    return profiles.reset_index(drop=True)


def _position_usage(
    position_week: pd.DataFrame | None,
    team: str,
    season: int,
    week: int,
    metric: str,
    config: SimConfig,
) -> dict[str, float]:
    if position_week is None or position_week.empty:
        return {}
    _require(position_week, _REQUIRED_POSITION, "player_team_week_position")
    frame = _pregame(position_week, season, week)
    frame = frame.loc[frame["team"].astype("string").eq(str(team))].copy()
    frame, _ = _recent_filter(frame, config.recent_weeks)
    col = "targets_sum" if metric == "targets" else "carries_sum"
    if frame.empty:
        return {}
    frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    frame["_position"] = frame["model_position"].map(_position)
    frame["_weight"] = np.power(config.recency_decay, frame["_age"].to_numpy(dtype=float))
    frame["_weighted_usage"] = frame[col] * frame["_weight"]
    result = frame.groupby("_position")["_weighted_usage"].sum()
    return {str(k): float(v) for k, v in result.items() if v > 0}


def _choose_role_player(
    profiles: pd.DataFrame,
    team: str,
    role: str,
    rng: np.random.Generator,
    position_usage: dict[str, float] | None = None,
) -> pd.Series:
    pool = profiles.loc[profiles["team"].astype("string").eq(str(team))].copy()
    if role == "QB":
        pool = pool.loc[pool["position"].eq("QB")]
        weight_col = "passer_plays_w"
        if not (pd.to_numeric(pool[weight_col], errors="coerce").fillna(0).sum() > 0):
            weight_col = "passing_yards_w"
    elif role == "RB":
        pool = pool.loc[pool["position"].isin(["RB", "QB", "WR"])]
        weight_col = "rusher_plays_w"
        if not (pd.to_numeric(pool[weight_col], errors="coerce").fillna(0).sum() > 0):
            weight_col = "carries_w"
    elif role == "REC":
        pool = pool.loc[pool["position"].isin(["WR", "TE", "RB"])]
        weight_col = "targets_pbp_w"
        if not (pd.to_numeric(pool[weight_col], errors="coerce").fillna(0).sum() > 0):
            weight_col = "targets_w"
    else:
        raise ValueError(f"Unknown player role: {role}")
    if pool.empty:
        raise SimulationDataError(f"No pregame {role} candidates for team {team}")

    position_usage = position_usage or {}
    if position_usage:
        pos_weights = np.asarray([position_usage.get(p, 0.0) for p in pool["position"]], dtype=float)
        if pos_weights.sum() > 0:
            player_weights = pd.to_numeric(pool[weight_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            player_weights = np.where(player_weights > 0, player_weights, 0.05)
            combined = player_weights * np.maximum(pos_weights, 0.0)
            if combined.sum() > 0:
                return _weighted_choice(pool, combined, rng)

    weights = pd.to_numeric(pool[weight_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if weights.sum() <= 0 and "offense_pct_w" in pool:
        weights = pd.to_numeric(pool["offense_pct_w"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return _weighted_choice(pool, weights, rng)


def _situation_values(down: int, distance: int, yardline_100: int) -> tuple[str, str, str]:
    return _bucket_down(down), _bucket_distance(distance), _bucket_field(yardline_100)


def _weighted_action(
    source: pd.DataFrame,
    team: str | None,
    down_bucket: str | None,
    distance_bucket: str | None,
    field_bucket: str | None,
    config: SimConfig,
    rng: np.random.Generator,
) -> tuple[str, str]:
    if source.empty:
        return "", ""
    frame = source.copy()
    if team is not None:
        frame = frame.loc[frame["posteam"].astype("string").eq(str(team))]
    if down_bucket is not None:
        frame = frame.loc[pd.to_numeric(frame["down_bucket"], errors="coerce").astype("Int64").astype("string").eq(down_bucket)]
    if distance_bucket is not None:
        frame = frame.loc[frame["distance_bucket"].astype("string").eq(distance_bucket)]
    if field_bucket is not None:
        frame = frame.loc[frame["field_bucket"].astype("string").eq(field_bucket)]
    if frame.empty:
        return "", ""
    frame, _ = _recent_filter(frame, config.recent_weeks)
    if frame.empty:
        return "", ""
    frame["play_count"] = pd.to_numeric(frame["play_count"], errors="coerce").fillna(0.0)
    frame["_weighted"] = frame["play_count"] * np.power(
        config.recency_decay, frame["_age"].to_numpy(dtype=float)
    )
    counts = frame.groupby("action")["_weighted"].sum()
    counts = counts[counts > 0]
    if counts.empty or float(counts.sum()) < config.min_situation_plays:
        return "", ""
    actions = counts.index.astype(str).to_numpy()
    probs = _normalise_weights(counts.to_numpy(dtype=float))
    return str(rng.choice(actions, p=probs)), "weighted_empirical_counts"


def _choose_action(
    team: str,
    down: int,
    distance: int,
    yardline_100: int,
    situation_playcalling: pd.DataFrame,
    weekly_playcalling: pd.DataFrame,
    config: SimConfig,
    rng: np.random.Generator,
    target_season: int,
    target_week: int,
) -> tuple[str, str]:
    down_b, dist_b, field_b = _situation_values(down, distance, yardline_100)
    pre_sit = _pregame(situation_playcalling, target_season, target_week)
    action, source = _weighted_action(pre_sit, team, down_b, dist_b, field_b, config, rng)
    if action:
        return action, f"team_situation:{source}"
    pre_week = _pregame(weekly_playcalling, target_season, target_week)
    action, source = _weighted_action(pre_week, team, None, None, None, config, rng)
    if action:
        return action, f"team_week:{source}"
    action, source = _weighted_action(pre_sit, None, down_b, dist_b, field_b, config, rng)
    if action:
        return action, f"league_situation:{source}"
    action, source = _weighted_action(pre_week, None, None, None, None, config, rng)
    if action:
        return action, f"league_week:{source}"
    raise SimulationDataError(f"No empirical pass/run tendency found for {team} at {down_b}/{dist_b}/{field_b}")


def _sample_team_play_count(
    pbp_pre: pd.DataFrame,
    team: str,
    config: SimConfig,
    rng: np.random.Generator,
) -> tuple[int, str]:
    frame = pbp_pre.loc[pbp_pre["action"].astype("string").str.lower().isin(["pass", "run"])].copy()
    counts = frame.groupby(["season", "week", "game_id", "posteam"]).size().rename("plays").reset_index()
    counts["_week_key"] = _week_key(counts).astype(int)
    all_keys = sorted(counts["_week_key"].unique())
    age_map = {key: len(all_keys) - 1 - i for i, key in enumerate(all_keys)}
    counts["_age"] = counts["_week_key"].map(age_map).astype(float)
    team_rows = counts.loc[counts["posteam"].astype("string").eq(str(team))]
    if not team_rows.empty:
        team_keys = sorted(team_rows["_week_key"].unique())
        recent_keys = set(team_keys[-config.recent_team_games:])
        team_rows = team_rows.loc[team_rows["_week_key"].isin(recent_keys)]
    if len(team_rows) >= 4:
        vals = pd.to_numeric(team_rows["plays"], errors="coerce").to_numpy(dtype=float)
        probs = _normalise_weights(np.power(config.recency_decay, team_rows["_age"].to_numpy(dtype=float)))
        return int(np.clip(rng.choice(vals, p=probs), config.min_plays_per_team, config.max_plays_per_team)), "team_recent_game_volume"
    if counts.empty:
        raise SimulationDataError("No historical team play-volume data available")
    vals = pd.to_numeric(counts["plays"], errors="coerce").to_numpy(dtype=float)
    probs = _normalise_weights(np.power(config.recency_decay, counts["_age"].to_numpy(dtype=float)))
    return int(np.clip(rng.choice(vals, p=probs), config.min_plays_per_team, config.max_plays_per_team)), "league_game_volume_fallback"


def _draw_empirical_row(pool: pd.DataFrame, rng: np.random.Generator, config: SimConfig) -> pd.Series:
    if "_age" in pool:
        probs = _normalise_weights(np.power(config.recency_decay, pool["_age"].to_numpy(dtype=float)))
    else:
        probs = None
    idx = int(rng.choice(len(pool), p=probs))
    return pool.iloc[idx]


def _sample_outcome(
    pbp_pre: pd.DataFrame,
    team: str,
    action: str,
    down: int,
    distance: int,
    yardline_100: int,
    player_id: str | None,
    config: SimConfig,
    rng: np.random.Generator,
) -> tuple[pd.Series, str, int]:
    frame = pbp_pre.loc[pbp_pre["action"].astype("string").str.lower().eq(action)].copy()
    down_b, dist_b, field_b = _situation_values(down, distance, yardline_100)
    recent = frame.loc[frame["_age"].lt(config.recent_weeks)] if "_age" in frame else frame
    player_col = "passer_player_id" if action == "pass" else "rusher_player_id"
    if player_id and player_col in frame.columns:
        player_pool = frame.loc[frame[player_col].astype("string").eq(str(player_id))]
        if len(player_pool) >= config.min_player_outcomes:
            return _draw_empirical_row(player_pool, rng, config), f"player_{action}", int(len(player_pool))

    def situation_pool(source: pd.DataFrame, selected_team: str | None) -> pd.DataFrame:
        mask = (
            source["down_bucket"].astype("string").eq(down_b)
            & source["distance_bucket"].astype("string").eq(dist_b)
            & source["field_bucket"].astype("string").eq(field_b)
        )
        if selected_team is not None:
            mask &= source["posteam"].astype("string").eq(str(selected_team))
        return source.loc[mask]

    def action_pool(source: pd.DataFrame, selected_team: str | None) -> pd.DataFrame:
        if selected_team is None:
            return source
        return source.loc[source["posteam"].astype("string").eq(str(selected_team))]

    tiers = [
        ("team_recent_situation", situation_pool(recent, team)),
        ("team_full_situation", situation_pool(frame, team)),
        ("league_recent_situation", situation_pool(recent, None)),
        ("league_full_situation", situation_pool(frame, None)),
        ("team_recent_action", action_pool(recent, team)),
        ("team_full_action", action_pool(frame, team)),
        ("league_recent_action", action_pool(recent, None)),
        ("league_full_action", action_pool(frame, None)),
    ]
    for source, pool in tiers:
        if len(pool) >= config.min_outcome_pool:
            return _draw_empirical_row(pool, rng, config), source, int(len(pool))
    usable = max(tiers, key=lambda item: len(item[1]))
    if len(usable[1]) < 1:
        raise SimulationDataError(f"No empirical outcome rows for {team} {action}")
    return _draw_empirical_row(usable[1], rng, config), f"{usable[0]}_low_support", int(len(usable[1]))


def _receiver_yard_factor(
    receiver: pd.Series,
    profiles: pd.DataFrame,
    shrinkage: float,
) -> float:
    rec = _num(receiver.get("receptions_w"), 0.0)
    yds = _num(receiver.get("receiving_yards_w"), 0.0)
    if rec <= 0:
        return 1.0
    team_pos = profiles.loc[
        profiles["position"].eq(receiver.get("position"))
        & profiles["team"].astype("string").eq(str(receiver.get("team")))
    ]
    pos_rec = pd.to_numeric(team_pos.get("receptions_w", 0), errors="coerce")
    pos_yds = pd.to_numeric(team_pos.get("receiving_yards_w", 0), errors="coerce")
    baseline = float(pos_yds.sum() / pos_rec.sum()) if float(pos_rec.sum()) > 0 else 10.0
    player_ypr = yds / rec
    reliability = rec / (rec + max(1.0, shrinkage))
    shrunk = reliability * player_ypr + (1.0 - reliability) * baseline
    return float(np.clip(shrunk / max(1.0, baseline), 0.80, 1.20))


def _outcome_reference(
    outcomes: pd.DataFrame | None,
    season: int,
    week: int,
    teams: tuple[str, str],
    config: SimConfig,
) -> pd.DataFrame:
    """Weighted pregame reference rates from the archived outcome summary.

    Raw PBP rows remain the source of simulated outcomes; this aggregate table
    is retained as an independent calibration reference, never as synthetic
    per-play data.
    """
    if outcomes is None or outcomes.empty:
        return pd.DataFrame()
    required = {
        "season", "week", "posteam", "action", "sample_count", "mean_yards",
        "completion_rate", "sack_rate", "interception_rate", "fumble_lost_rate",
        "historical_td_rate", "historical_first_down_rate",
    }
    _require(outcomes, required, "team_situation_outcomes")
    frame = _pregame(outcomes, season, week)
    frame = frame.loc[frame["posteam"].astype("string").isin([str(t) for t in teams])].copy()
    frame, _ = _recent_filter(frame, config.recent_weeks)
    if frame.empty:
        return pd.DataFrame()
    frame["sample_count"] = pd.to_numeric(frame["sample_count"], errors="coerce").fillna(0.0)
    frame["_weight"] = frame["sample_count"] * np.power(
        config.recency_decay, frame["_age"].to_numpy(dtype=float)
    )
    metrics = [
        "mean_yards", "completion_rate", "sack_rate", "interception_rate",
        "fumble_lost_rate", "historical_td_rate", "historical_first_down_rate",
    ]
    rows = []
    for (team, action), group in frame.groupby(["posteam", "action"], dropna=False):
        weights = group["_weight"].to_numpy(dtype=float)
        total = float(weights.sum())
        if total <= 0:
            continue
        row = {"team": str(team), "action": str(action), "weighted_sample_count": total}
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
            row[metric] = float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _new_player_stats(profile: pd.Series, sim_id: int) -> dict[str, Any]:
    row = {
        "simulation_id": int(sim_id),
        "team": str(profile["team"]),
        "player_id": str(profile["player_id"]),
        "player_name": str(profile.get("player_name", profile["player_id"])),
        "position": str(profile.get("position", "UNK")),
    }
    row.update({col: 0 for col in _STAT_COLUMNS})
    return row


def _update_down_state(
    state: dict[str, int],
    yards: int,
    first_down: bool,
    turnover: bool,
    touchdown: bool,
) -> None:
    if turnover or touchdown:
        state.update(down=1, distance=10, yardline_100=75)
        return
    state["yardline_100"] = int(np.clip(state["yardline_100"] - yards, 1, 99))
    if first_down or yards >= state["distance"]:
        state.update(down=1, distance=10)
    else:
        state["down"] += 1
        state["distance"] = max(1, state["distance"] - yards)
        if state["down"] > 4:
            state.update(down=1, distance=10, yardline_100=75)




def _attach_week_age(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach an integer age rank for every pregame week, newest week = 0."""
    out = frame.copy()
    keys = _week_key(out)
    unique = sorted(int(x) for x in keys.dropna().unique())
    age_map = {key: len(unique) - 1 - i for i, key in enumerate(unique)}
    out["_age"] = keys.astype("Int64").map(age_map).astype(float)
    return out


def _group_index(frame: pd.DataFrame, columns: list[str]) -> dict[tuple[str, ...], np.ndarray]:
    if frame.empty:
        return {}
    if not columns:
        return {(): frame.index.to_numpy(dtype=np.int64)}
    result = {}
    for key, group in frame.groupby(columns, sort=False, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        result[tuple(str(v) for v in key)] = group.index.to_numpy(dtype=np.int64)
    return result


class _PlayCallingIndex:
    """Precompute weighted action distributions once; O(1) lookup per play."""

    def __init__(self, situation, weekly, season, week, config):
        self.config = config
        self.maps = {}
        for name, source, columns in (
            ("team_sit", situation, ["posteam", "_down", "distance_bucket", "field_bucket"]),
            ("league_sit", situation, ["_down", "distance_bucket", "field_bucket"]),
            ("team_week", weekly, ["posteam"]),
            ("league_week", weekly, []),
        ):
            frame = _attach_week_age(_pregame(source, season, week))
            frame["posteam"] = frame["posteam"].astype("string").fillna("")
            frame["action"] = frame["action"].astype("string").str.lower()
            frame = frame.loc[frame["action"].isin(["pass", "run"])].copy()
            frame["_down"] = frame["down_bucket"].map(_bucket_down) if "down_bucket" in frame else "none"
            frame["distance_bucket"] = frame.get("distance_bucket", pd.Series("none", index=frame.index)).astype("string").fillna("none")
            frame["field_bucket"] = frame.get("field_bucket", pd.Series("none", index=frame.index)).astype("string").fillna("none")
            frame["play_count"] = pd.to_numeric(frame["play_count"], errors="coerce").fillna(0.0)
            for period, mask in (
                ("recent", frame["_age"].lt(config.recent_weeks)),
                ("full", pd.Series(True, index=frame.index)),
            ):
                part = frame.loc[mask].copy()
                # Recent maps use recency weights; full-history maps retain
                # raw counts so a sparse recent situation can still back off
                # to a statistically supported historical tendency.
                part["_weighted"] = (
                    part["play_count"] * np.power(config.recency_decay, part["_age"].to_numpy(dtype=float))
                    if period == "recent" else part["play_count"]
                )
                grouped = part.groupby(columns + ["action"], dropna=False)["_weighted"].sum().reset_index()
                if columns:
                    maps = {}
                    for key, group in grouped.groupby(columns, sort=False, dropna=False):
                        if not isinstance(key, tuple):
                            key = (key,)
                        counts = group.groupby("action")["_weighted"].sum()
                        maps[tuple(str(v) for v in key)] = (
                            counts.index.astype(str).to_numpy(),
                            counts.to_numpy(dtype=float),
                        )
                else:
                    counts = grouped.groupby("action")["_weighted"].sum()
                    maps = {(): (counts.index.astype(str).to_numpy(), counts.to_numpy(dtype=float))}
                self.maps[(name, period)] = maps

    def choose(self, team, down, distance, yardline_100, rng):
        down_b, dist_b, field_b = _situation_values(down, distance, yardline_100)
        checks = [
            ("team_situation_recent", "team_sit", "recent", (str(team), down_b, dist_b, field_b)),
            ("team_week_recent", "team_week", "recent", (str(team),)),
            ("league_situation_recent", "league_sit", "recent", (down_b, dist_b, field_b)),
            ("league_week_recent", "league_week", "recent", ()),
            ("team_situation_full", "team_sit", "full", (str(team), down_b, dist_b, field_b)),
            ("team_week_full", "team_week", "full", (str(team),)),
            ("league_situation_full", "league_sit", "full", (down_b, dist_b, field_b)),
            ("league_week_full", "league_week", "full", ()),
        ]
        for label, name, period, key in checks:
            item = self.maps[(name, period)].get(key)
            if item is None:
                continue
            actions, weights = item
            if len(actions) and float(weights.sum()) >= self.config.min_situation_plays:
                return str(rng.choice(actions, p=_normalise_weights(weights))), label
        raise SimulationDataError(
            f"No supported empirical play-call distribution for {team} at {down_b}/{dist_b}/{field_b}"
        )


class _EmpiricalOutcomeIndex:
    """Index historical PBP rows once, then draw outcomes without repeated scans."""

    def __init__(self, pbp_pre: pd.DataFrame, config: SimConfig):
        self.config = config
        self.frame = pbp_pre.reset_index(drop=True).copy()
        self.frame["action"] = self.frame["action"].astype("string").str.lower()
        self.frame["posteam"] = self.frame["posteam"].astype("string").fillna("")
        self.frame["_down"] = self.frame["down_bucket"].map(_bucket_down)
        self.frame["distance_bucket"] = self.frame["distance_bucket"].astype("string").fillna("none")
        self.frame["field_bucket"] = self.frame["field_bucket"].astype("string").fillna("none")
        if "_age" not in self.frame:
            self.frame = _attach_week_age(self.frame)
        self.age = self.frame["_age"].to_numpy(dtype=float)
        self.maps = {}
        for period, mask in (
            ("recent", self.frame["_age"].lt(config.recent_weeks)),
            ("full", pd.Series(True, index=self.frame.index)),
        ):
            part = self.frame.loc[mask]
            self.maps[("team_sit", period)] = _group_index(
                part, ["posteam", "action", "_down", "distance_bucket", "field_bucket"]
            )
            self.maps[("league_sit", period)] = _group_index(
                part, ["action", "_down", "distance_bucket", "field_bucket"]
            )
            self.maps[("team_action", period)] = _group_index(part, ["posteam", "action"])
            self.maps[("league_action", period)] = _group_index(part, ["action"])
        self.player_maps = {}
        for action, column in (("pass", "passer_player_id"), ("run", "rusher_player_id")):
            if column not in self.frame:
                self.player_maps[action] = {}
                continue
            rows = self.frame.loc[self.frame["action"].eq(action) & self.frame[column].notna()].copy()
            rows["_player_key"] = rows[column].astype("string")
            self.player_maps[action] = _group_index(rows, ["_player_key"])

    def _draw(self, indices, rng):
        weights = np.power(self.config.recency_decay, self.age[indices])
        probs = _normalise_weights(weights)
        selected = int(rng.choice(indices, p=probs))
        return self.frame.iloc[selected]

    def sample(self, team, action, down, distance, yardline_100, player_id, rng):
        down_b, dist_b, field_b = _situation_values(down, distance, yardline_100)
        player_pool = self.player_maps.get(action, {}).get((str(player_id),)) if player_id else None
        if player_pool is not None and len(player_pool) >= self.config.min_player_outcomes:
            return self._draw(player_pool, rng), f"player_{action}", int(len(player_pool))

        checks = [
            ("team_recent_situation", "team_sit", "recent", (str(team), action, down_b, dist_b, field_b)),
            ("team_full_situation", "team_sit", "full", (str(team), action, down_b, dist_b, field_b)),
            ("league_recent_situation", "league_sit", "recent", (action, down_b, dist_b, field_b)),
            ("league_full_situation", "league_sit", "full", (action, down_b, dist_b, field_b)),
            ("team_recent_action", "team_action", "recent", (str(team), action)),
            ("team_full_action", "team_action", "full", (str(team), action)),
            ("league_recent_action", "league_action", "recent", (action,)),
            ("league_full_action", "league_action", "full", (action,)),
        ]
        pools = []
        for label, name, period, key in checks:
            indices = self.maps[(name, period)].get(key)
            if indices is None or len(indices) == 0:
                continue
            pools.append((label, indices))
            if len(indices) >= self.config.min_outcome_pool:
                return self._draw(indices, rng), label, int(len(indices))
        if not pools:
            raise SimulationDataError(f"No empirical outcome rows for {team} {action}")
        label, indices = max(pools, key=lambda item: len(item[1]))
        return self._draw(indices, rng), f"{label}_low_support", int(len(indices))


class _TeamPlayVolumeIndex:
    """Precompute recent team game-play distributions once per matchup."""

    def __init__(self, pbp_pre: pd.DataFrame, config: SimConfig):
        self.config = config
        rows = pbp_pre.loc[pbp_pre["action"].astype("string").str.lower().isin(["pass", "run"])]
        counts = rows.groupby(["season", "week", "game_id", "posteam"]).size().rename("plays").reset_index()
        if counts.empty:
            raise SimulationDataError("No historical team play-volume data available")
        counts["_week_key"] = _week_key(counts).astype(int)
        unique = sorted(counts["_week_key"].unique())
        age_map = {int(key): len(unique) - 1 - i for i, key in enumerate(unique)}
        counts["_age"] = counts["_week_key"].map(age_map).astype(float)
        self.league = counts["plays"].to_numpy(dtype=float)
        self.league_weights = np.power(config.recency_decay, counts["_age"].to_numpy(dtype=float))
        self.teams = {}
        for team, group in counts.groupby("posteam", sort=False):
            group = group.sort_values("_week_key").tail(config.recent_team_games)
            self.teams[str(team)] = (
                group["plays"].to_numpy(dtype=float),
                np.power(config.recency_decay, group["_age"].to_numpy(dtype=float)),
            )

    def sample(self, team, rng):
        values, weights = self.teams.get(str(team), (np.asarray([]), np.asarray([])))
        if len(values) >= 4:
            source = "team_recent_game_volume"
        else:
            values, weights = self.league, self.league_weights
            source = "league_game_volume_fallback"
        value = rng.choice(values, p=_normalise_weights(weights))
        return int(np.clip(value, self.config.min_plays_per_team, self.config.max_plays_per_team)), source

def _simulate_team(
    team: str,
    defense: str,
    sim_id: int,
    profiles: pd.DataFrame,
    play_index: _PlayCallingIndex,
    outcome_index: _EmpiricalOutcomeIndex,
    volume_index: _TeamPlayVolumeIndex,
    position_usage_cache: dict[str, dict[str, dict[str, float]]],
    config: SimConfig,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    team_profiles = profiles.loc[profiles["team"].astype("string").eq(str(team))]
    if team_profiles.empty:
        raise SimulationDataError(f"No eligible pregame players for team {team}")
    stats = {str(r["player_id"]): _new_player_stats(r, sim_id)
             for _, r in team_profiles.iterrows()}
    usage = position_usage_cache.get(str(team), {})
    qb_usage = usage.get("QB", {})
    rb_usage = usage.get("RB", {})
    rec_usage = usage.get("REC", {})
    plays, volume_source = volume_index.sample(team, rng)
    state = {"down": 1, "distance": 10, "yardline_100": 75}
    audit = {
        "team": team, "opponent": defense, "simulated_scrimmage_plays": plays,
        "play_volume_source": volume_source, "play_call_sources": {},
        "outcome_sources": {}, "outcome_pool_min_n": None,
        "action_counts": {"pass": 0, "run": 0},
        "team_turnovers": 0, "team_touchdowns": 0,
    }

    for _ in range(plays):
        action, call_source = play_index.choose(
            team, state["down"], state["distance"], state["yardline_100"], rng,
        )
        audit["play_call_sources"][call_source] = audit["play_call_sources"].get(call_source, 0) + 1
        audit["action_counts"][action] += 1
        if action == "pass":
            qb = _choose_role_player(team_profiles, team, "QB", rng, qb_usage)
            receiver = _choose_role_player(team_profiles, team, "REC", rng, rec_usage)
            row, source, pool_n = outcome_index.sample(
                team, "pass", state["down"], state["distance"],
                state["yardline_100"], str(qb["player_id"]), rng,
            )
            qb_stats = stats[str(qb["player_id"])]
            rec_stats = stats[str(receiver["player_id"])]
            sack = _flag(row, "sack")
            attempt = _flag(row, "pass_attempt") or _flag(row, "complete_pass") or _flag(row, "incomplete_pass") or _flag(row, "interception")
            completed = _flag(row, "complete_pass") and not _flag(row, "interception")
            turnover = _flag(row, "interception") or _flag(row, "fumble_lost")
            touchdown = _flag(row, "pass_touchdown") or (_flag(row, "touchdown") and completed)
            yards = int(round(_num(row.get("yards_gained"), _num(row.get("passing_yards"), 0.0))))
            if sack:
                qb_stats["sacks_taken"] += 1
            elif attempt:
                qb_stats["pass_attempts"] += 1
                rec_stats["targets"] += 1
                if completed:
                    qb_stats["completions"] += 1
                    rec_stats["receptions"] += 1
                    factor = _receiver_yard_factor(receiver, team_profiles, config.receiver_efficiency_shrinkage)
                    yards = int(round(yards * factor))
                    qb_stats["passing_yards"] += yards
                    rec_stats["receiving_yards"] += yards
                    if touchdown:
                        qb_stats["passing_tds"] += 1
                        rec_stats["receiving_tds"] += 1
                if _flag(row, "interception"):
                    qb_stats["interceptions"] += 1
            if _flag(row, "fumble_lost"):
                (rec_stats if completed else qb_stats)["fumbles_lost"] += 1
            first_down = _flag(row, "first_down") or (completed and yards >= state["distance"])
            if touchdown:
                audit["team_touchdowns"] += 1
            if turnover:
                audit["team_turnovers"] += 1
        else:
            rusher = _choose_role_player(team_profiles, team, "RB", rng, rb_usage)
            row, source, pool_n = outcome_index.sample(
                team, "run", state["down"], state["distance"],
                state["yardline_100"], str(rusher["player_id"]), rng,
            )
            r_stats = stats[str(rusher["player_id"])]
            yards = int(round(_num(row.get("yards_gained"), _num(row.get("rushing_yards"), 0.0))))
            turnover = _flag(row, "fumble_lost")
            touchdown = _flag(row, "rush_touchdown") or (_flag(row, "touchdown") and not turnover)
            r_stats["carries"] += 1
            r_stats["rushing_yards"] += yards
            if touchdown:
                r_stats["rushing_tds"] += 1
                audit["team_touchdowns"] += 1
            if turnover:
                r_stats["fumbles_lost"] += 1
                audit["team_turnovers"] += 1
            first_down = _flag(row, "first_down") or yards >= state["distance"]

        audit["outcome_sources"][source] = audit["outcome_sources"].get(source, 0) + 1
        audit["outcome_pool_min_n"] = pool_n if audit["outcome_pool_min_n"] is None else min(audit["outcome_pool_min_n"], pool_n)
        _update_down_state(state, yards, first_down, turnover, touchdown)

    return list(stats.values()), audit


def simulate_matchup(
    home_team: str,
    away_team: str,
    target_season: int,
    target_week: int,
    target_date: str,
    scrimmage_pbp: pd.DataFrame,
    player_games: pd.DataFrame,
    team_situation_playcalling: pd.DataFrame,
    team_week_playcalling: pd.DataFrame,
    player_team_week_position: pd.DataFrame | None = None,
    pregame_roster: pd.DataFrame | None = None,
    team_situation_outcomes: pd.DataFrame | None = None,
    config: SimConfig | None = None,
    seed: int = 20261119,
) -> dict[str, Any]:
    """Generate seeded player statline simulations for one matchup.

    Only rows from weeks strictly before the target season/week are eligible.
    A pregame_roster is optional but recommended; if supplied it must represent
    players known to be available before kickoff, not target-game participants.
    Without it, recent historical participation is used as a roster proxy.
    """
    config = config or SimConfig()
    if config.n_simulations < 1:
        raise ValueError("n_simulations must be positive")
    _require(scrimmage_pbp, _REQUIRED_PBP, "scrimmage_pbp")
    _require(player_games, _REQUIRED_PLAYERS, "player_games")
    _require(team_situation_playcalling, _REQUIRED_SITUATION, "team_situation_playcalling")
    _require(team_week_playcalling, _REQUIRED_WEEKLY, "team_week_playcalling")
    if player_team_week_position is not None:
        _require(player_team_week_position, _REQUIRED_POSITION, "player_team_week_position")

    pbp_pre = _pregame(scrimmage_pbp, target_season, target_week)
    pbp_pre = pbp_pre.loc[
        pbp_pre["action"].astype("string").str.lower().isin(["pass", "run"])
        & pbp_pre["season_type"].astype("string").str.upper().eq("REG")
    ].copy() if "season_type" in pbp_pre else pbp_pre.loc[
        pbp_pre["action"].astype("string").str.lower().isin(["pass", "run"])
    ].copy()
    if pbp_pre.empty:
        raise SimulationDataError("No pregame empirical scrimmage plays available")

    pbp_pre = pbp_pre.copy()
    all_week_keys = sorted(int(x) for x in _week_key(pbp_pre).dropna().unique())
    age_map = {key: len(all_week_keys) - 1 - i for i, key in enumerate(all_week_keys)}
    pbp_pre["_age"] = _week_key(pbp_pre).astype(int).map(age_map).astype(float)
    profiles = _make_profiles(
        player_games, pbp_pre, target_season, target_week, config, pregame_roster,
    )
    # Build all empirical indexes once per matchup. This avoids repeatedly
    # scanning hundreds of thousands of PBP rows for every simulated play.
    play_index = _PlayCallingIndex(
        team_situation_playcalling, team_week_playcalling,
        int(target_season), int(target_week), config,
    )
    outcome_index = _EmpiricalOutcomeIndex(pbp_pre, config)
    volume_index = _TeamPlayVolumeIndex(pbp_pre, config)
    position_usage_cache = {}
    for team in (str(home_team), str(away_team)):
        position_usage_cache[team] = {
            "QB": _position_usage(player_team_week_position, team, int(target_season), int(target_week), "targets", config),
            "RB": _position_usage(player_team_week_position, team, int(target_season), int(target_week), "carries", config),
            "REC": _position_usage(player_team_week_position, team, int(target_season), int(target_week), "targets", config),
        }

    rng = np.random.default_rng(seed)
    all_rows: list[dict[str, Any]] = []
    all_audits: list[dict[str, Any]] = []
    for sim_id in range(config.n_simulations):
        for team, opponent in ((home_team, away_team), (away_team, home_team)):
            rows, audit = _simulate_team(
                str(team), str(opponent), sim_id, profiles,
                play_index, outcome_index, volume_index, position_usage_cache,
                config, rng,
            )
            all_rows.extend(rows)
            all_audits.append({"simulation_id": sim_id, **audit})

    statlines = pd.DataFrame(all_rows)
    if statlines.empty:
        raise SimulationDataError("Simulation produced no player statlines")
    audit_frame = pd.DataFrame(all_audits)
    outcome_reference = _outcome_reference(
        team_situation_outcomes, int(target_season), int(target_week),
        (str(home_team), str(away_team)), config,
    )
    return {
        "statlines": statlines,
        "team_audit": audit_frame,
        "outcome_reference": outcome_reference,
        "summary": summarize_statlines(statlines),
        "metadata": {
            "model": "drivesim2_empirical_statline_core",
            "version": "0.1.1",
            "target": {"season": int(target_season), "week": int(target_week),
                       "date": str(target_date), "home": str(home_team), "away": str(away_team)},
            "seed": int(seed),
            "n_simulations": int(config.n_simulations),
            "pregame_cutoff": f"season/week strictly before {target_season}/{target_week}",
            "outcome_source": "historical scrimmage_pbp empirical rows; pre-indexed once per matchup with recency-weighted backoff",
            "playcalling_source": "team_situation_playcalling with team_week and league backoff",
            "player_usage_source": "player_games pregame history plus team-position usage priors",
            "outcome_calibration_reference": "team_situation_outcomes weighted pregame rates; raw PBP remains the sampled outcome source",
            "roster_policy": "pregame_roster" if pregame_roster is not None else "recent_participation_proxy",
            "special_teams_and_conversion_model": "not included in v0.1 statline core",
            "clock_and_exact_possession_model": "not included in v0.1 statline core",
        },
    }


def summarize_statlines(statlines: pd.DataFrame) -> pd.DataFrame:
    """Return per-player mean and selected quantiles across simulation draws."""
    if statlines.empty:
        return pd.DataFrame()
    metrics = [c for c in _STAT_COLUMNS if c in statlines.columns]
    grouped = statlines.groupby(["team", "player_id", "player_name", "position"], dropna=False)[metrics]
    out = grouped.agg(["mean", "median", lambda x: x.quantile(0.1), lambda x: x.quantile(0.9)])
    out.columns = [
        f"{metric}_{stat}" if stat not in ("<lambda_0>", "<lambda_1>") else
        f"{metric}_q{10 if stat == '<lambda_0>' else 90}"
        for metric, stat in out.columns
    ]
    return out.reset_index()
