"""Build one coherent pregame empirical DriveSim 2 game bundle."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

import pandas as pd

try:
    from drivesim2_empirical import (
        SimConfig, _EmpiricalOutcomeIndex, _pregame, _regular_season,
        _eligible_scrimmage_rows, _make_profiles, _position_usage,
    )
    from empirical_phase_resolver import EmpiricalPhaseResolver
    from empirical_scrimmage_resolver import EmpiricalScrimmageResolver
    from game_loop import EmpiricalGameLoop, GameSimulationResult
    from game_model_context import EmpiricalGameContext, GameModelConfig
    from special_event_sampler import EmpiricalEventSampler
    from turnover_transition_index import EmpiricalTurnoverTransitionIndex
    from kickoff_transition_index import EmpiricalKickoffTransitionIndex
    from special_transition_index import EmpiricalSpecialTransitionIndex
except ImportError:
    from .drivesim2_empirical import (
        SimConfig, _EmpiricalOutcomeIndex, _pregame, _regular_season,
        _eligible_scrimmage_rows, _make_profiles, _position_usage,
    )
    from .empirical_phase_resolver import EmpiricalPhaseResolver
    from .empirical_scrimmage_resolver import EmpiricalScrimmageResolver
    from .game_loop import EmpiricalGameLoop, GameSimulationResult
    from .game_model_context import EmpiricalGameContext, GameModelConfig
    from .special_event_sampler import EmpiricalEventSampler
    from .turnover_transition_index import EmpiricalTurnoverTransitionIndex
    from .kickoff_transition_index import EmpiricalKickoffTransitionIndex
    from .special_transition_index import EmpiricalSpecialTransitionIndex


@dataclass(frozen=True)
class EmpiricalGameRunResult:
    """One game's state trace plus player outputs and empirical-source audits."""

    simulation: GameSimulationResult
    statlines: pd.DataFrame
    scrimmage_audit: pd.DataFrame
    try_audit: pd.DataFrame
    kickoff_audit: pd.DataFrame
    sampled_outcome_rows: tuple[dict[str, Any], ...]
    event_sample_audit: pd.DataFrame
    turnover_index_audit: dict[str, int]
    kickoff_index_audit: dict[str, int]
    special_audit: pd.DataFrame
    special_attribution_audit: pd.DataFrame
    special_index_audit: dict[str, int]


def _audit_frame(items: list[Any]) -> pd.DataFrame:
    rows = [
        asdict(item) if is_dataclass(item)
        else dict(item) if isinstance(item, dict)
        else vars(item)
        for item in items
    ]
    return pd.DataFrame(rows)


@dataclass
class EmpiricalGameBundle:
    """All pregame indexes and resolvers for one target matchup cutoff."""

    context: EmpiricalGameContext
    loop: EmpiricalGameLoop
    resolver: EmpiricalPhaseResolver
    scrimmage_resolver: EmpiricalScrimmageResolver
    outcome_index: Any
    turnover_index: EmpiricalTurnoverTransitionIndex
    kickoff_index: EmpiricalKickoffTransitionIndex
    special_index: EmpiricalSpecialTransitionIndex
    event_sampler: EmpiricalEventSampler

    def run(
        self, home_team: str, away_team: str, seed: int,
        simulation_id: int | None = None,
    ) -> EmpiricalGameRunResult:
        """Run one seeded game and return player statlines plus source audits."""
        self.scrimmage_resolver.reset(simulation_id)
        self.resolver.reset()
        self.event_sampler.audit.clear()
        simulation = self.loop.run(home_team, away_team, seed, self.resolver)
        return EmpiricalGameRunResult(
            simulation=simulation,
            statlines=self.scrimmage_resolver.statlines.copy(),
            scrimmage_audit=_audit_frame(self.scrimmage_resolver.audit),
            try_audit=_audit_frame(self.resolver.try_audit),
            kickoff_audit=_audit_frame(self.resolver.kickoff_audit),
            sampled_outcome_rows=tuple(self.scrimmage_resolver.sampled_rows),
            event_sample_audit=_audit_frame(self.event_sampler.audit),
            turnover_index_audit=dict(self.turnover_index.audit),
            kickoff_index_audit={
                **dict(self.kickoff_index.audit),
                **{f"free_kick_{key}": value for key, value in getattr(self.kickoff_index, "free_kick_pair_audit", {}).items()},
            },
            special_audit=_audit_frame(self.scrimmage_resolver.special_audit),
            special_attribution_audit=_audit_frame(
                self.scrimmage_resolver.special_attribution_audit
            ),
            special_index_audit=dict(self.special_index.audit),
        )



    def run_many(
        self,
        home_team: str,
        away_team: str,
        seeds: list[int] | tuple[int, ...],
        first_simulation_id: int = 0,
    ) -> tuple[EmpiricalGameRunResult, ...]:
        """Run independent seeded games while reusing the pre-indexed data."""
        if not isinstance(seeds, (list, tuple)) or not seeds:
            raise ValueError("seeds must be a non-empty list or tuple")
        if any(type(seed) is not int for seed in seeds):
            raise ValueError("every seed must be an integer")
        if type(first_simulation_id) is not int or first_simulation_id < 0:
            raise ValueError("first_simulation_id must be a non-negative integer")
        return tuple(
            self.run(
                home_team, away_team, seed,
                simulation_id=first_simulation_id + index,
            )
            for index, seed in enumerate(seeds)
        )



_OUTCOME_POOL_REQUIRED = {
    "season", "week", "game_id", "play_id", "game_date", "posteam", "defteam",
    "action", "down_bucket", "distance_bucket", "field_bucket",
    "passer_player_id", "rusher_player_id", "pass_attempt", "rush_attempt", "sack",
    "complete_pass", "receiver_player_id", "rushing_yards",
    "receiving_yards", "yards_gained", "pass_touchdown", "rush_touchdown",
    "touchdown", "interception", "fumble_lost", "play_type",
}



def _restore_rush_attempt_from_raw(
    scrimmage_pbp: pd.DataFrame,
    raw_pbp: pd.DataFrame | None,
) -> pd.DataFrame:
    """Restore missing rush flags and source play IDs from canonical raw PBP.

    The enriched pool may contain repeated, otherwise-identical plays. Match
    those rows by their stable within-key occurrence order only when the
    duplicate group is complete in both frames. If the enriched frame is a
    filtered subset of an ambiguous raw group, fail closed rather than assign
    an arbitrary play_id.
    """
    targets = [
        column for column in ("rush_attempt", "play_id")
        if column not in scrimmage_pbp.columns
    ]
    if not targets:
        return scrimmage_pbp
    if raw_pbp is None:
        raise ValueError(
            "scrimmage_pbp is missing required source provenance fields "
            f"{targets}; raw_pbp is required to restore them"
        )
    missing_raw = set(targets) - set(raw_pbp.columns)
    if missing_raw:
        raise ValueError(
            "cannot restore scrimmage source provenance; raw_pbp is missing "
            f"{sorted(missing_raw)}"
        )

    keys = [
        column for column in scrimmage_pbp.columns
        if column in raw_pbp.columns and column not in targets
    ]
    required_identity = {"season", "week", "game_id", "posteam", "play_type"}
    if not required_identity.issubset(keys) or len(keys) < 10:
        raise ValueError(
            "cannot safely restore source provenance: insufficient shared source columns "
            f"(shared={len(keys)}, identity_missing={sorted(required_identity - set(keys))})"
        )

    source = raw_pbp.loc[:, keys + targets].copy()
    if "rush_attempt" in targets:
        source["rush_attempt"] = pd.to_numeric(source["rush_attempt"], errors="coerce")

    # A non-RangeIndex on the enriched frame can preserve original raw-row
    # labels after filtering. Two default RangeIndexes can arise independently
    # after reset_index(), so never treat those alone as source provenance.
    index_is_provenance = (
        source.index.is_unique
        and scrimmage_pbp.index.is_unique
        and not isinstance(scrimmage_pbp.index, pd.RangeIndex)
        and scrimmage_pbp.index.isin(raw_pbp.index).all()
    )
    if index_is_provenance:
        aligned = source.reindex(scrimmage_pbp.index)
        same_keys = aligned.loc[:, keys].reset_index(drop=True).equals(
            scrimmage_pbp.loc[:, keys].reset_index(drop=True)
        )
        if same_keys:
            restored = scrimmage_pbp.copy()
            for target in targets:
                restored[target] = aligned[target].to_numpy()
            if "rush_attempt" in targets:
                flags = pd.to_numeric(restored["rush_attempt"], errors="coerce")
                if flags.isna().any() or not flags.isin([0, 1]).all():
                    raise ValueError(
                        "cannot safely restore rush_attempt: matched raw PBP rows "
                        "contain missing or non-binary official flags"
                    )
                restored["rush_attempt"] = flags.astype("int8")
            if "play_id" in targets:
                ids = pd.to_numeric(restored["play_id"], errors="coerce")
                if ids.isna().any():
                    raise ValueError(
                        "cannot safely restore play_id: matched raw PBP rows contain missing IDs"
                    )
                restored["play_id"] = ids
            return restored

    # Disambiguate duplicate natural keys by source order. This is safe only
    # when every conflicting raw key has the same multiplicity in the
    # enriched frame; otherwise a filtered subset could select the wrong ID.
    source = source.reset_index(drop=True)
    target_rows = scrimmage_pbp.loc[:, keys].copy().reset_index(drop=True)
    source_counts = source.groupby(keys, dropna=False, sort=False).size()
    target_counts = target_rows.groupby(keys, dropna=False, sort=False).size()
    conflicts = source.groupby(keys, dropna=False, sort=False)[targets].nunique(
        dropna=False
    ).gt(1).any(axis=1)
    # Ignore raw duplicate groups absent from the enriched pool: they
    # cannot make an enriched row ambiguous. Only compare multiplicities for
    # conflicting keys that are actually represented in both frames.
    ambiguous_keys = conflicts[conflicts].index
    represented_ambiguous_keys = ambiguous_keys.intersection(target_counts.index)
    if len(represented_ambiguous_keys):
        raw_n = source_counts.reindex(represented_ambiguous_keys)
        enriched_n = target_counts.reindex(represented_ambiguous_keys)
        incomplete = raw_n.ne(enriched_n)
        if incomplete.any():
            examples = [
                {
                    "raw_rows": int(raw_n.iloc[i]),
                    "enriched_rows": int(enriched_n.iloc[i]),
                }
                for i in range(min(3, int(incomplete.sum())))
            ]
            raise ValueError(
                "cannot safely restore source provenance: "
                f"{int(incomplete.sum())} represented conflicting raw PBP keys are only "
                "partially represented in scrimmage_pbp; occurrence order "
                f"cannot disambiguate them (examples={examples})"
            )

    source["_source_occurrence"] = source.groupby(
        keys, dropna=False, sort=False
    ).cumcount()
    target_rows["_source_occurrence"] = target_rows.groupby(
        keys, dropna=False, sort=False
    ).cumcount()
    lookup = source.loc[:, keys + targets + ["_source_occurrence"]]
    # Merge against the keyed target frame, not the original scrimmage frame:
    # the occurrence discriminator exists only on target_rows.
    target_frame = scrimmage_pbp.reset_index(drop=True).copy()
    target_frame["_source_occurrence"] = target_rows["_source_occurrence"].to_numpy()
    restored = target_frame.merge(
        lookup,
        on=keys + ["_source_occurrence"],
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    unmatched = int(restored["_merge"].ne("both").sum())
    if unmatched:
        raise ValueError(
            "cannot safely restore source provenance: "
            f"{unmatched} enriched scrimmage rows did not match raw PBP"
        )
    restored = restored.drop(columns=["_merge", "_source_occurrence"])
    if "rush_attempt" in targets:
        flags = pd.to_numeric(restored["rush_attempt"], errors="coerce")
        if flags.isna().any() or not flags.isin([0, 1]).all():
            raise ValueError(
                "cannot safely restore rush_attempt: matched raw PBP rows contain "
                "missing or non-binary official flags"
            )
        restored["rush_attempt"] = flags.astype("int8")
    if "play_id" in targets:
        ids = pd.to_numeric(restored["play_id"], errors="coerce")
        if ids.isna().any():
            raise ValueError(
                "cannot safely restore play_id: matched raw PBP rows contain missing IDs"
            )
        restored["play_id"] = ids
    return restored


def _pregame_outcome_pool(
    scrimmage_pbp: pd.DataFrame,
    target_season: int,
    target_week: int,
    raw_pbp: pd.DataFrame | None = None,
) -> pd.DataFrame:
    scrimmage_pbp = _restore_rush_attempt_from_raw(scrimmage_pbp, raw_pbp)
    missing = _OUTCOME_POOL_REQUIRED - set(scrimmage_pbp.columns)
    if missing:
        raise ValueError(
            "scrimmage_pbp must be the enriched pass/run outcome pool; "
            f"missing columns: {sorted(missing)}"
        )
    pregame = _regular_season(
        _pregame(scrimmage_pbp, target_season, target_week)
    )
    pool = _eligible_scrimmage_rows(pregame)
    if pool.empty:
        raise ValueError("no pregame eligible scrimmage outcome rows remain")
    keep = [
        column for column in pool.columns
        if column in _OUTCOME_POOL_REQUIRED
    ]
    return pool.loc[:, keep].copy()


def build_empirical_game_bundle(
    raw_pbp: pd.DataFrame,
    scrimmage_pbp: pd.DataFrame,
    player_profiles: pd.DataFrame,
    target_season: int,
    target_week: int,
    sim_config: SimConfig | None = None,
    game_config: GameModelConfig | None = None,
    position_usage: dict[str, dict[str, dict[str, float]]] | None = None,
    simulation_id: int = 0,
    min_event_sample: int = 30,
    game_date: str | None = None,
) -> EmpiricalGameBundle:
    """Build the connected empirical path from pregame source data.

    raw_pbp supplies the complete event sequence; scrimmage_pbp must be the
    enriched pass/run outcome pool with action and situation buckets. The
    builder does not infer those fields from raw play_type or relax support
    thresholds. Return touchdowns, safeties/free kicks, and overtime remain
    explicitly unsupported.
    """
    sim_cfg = sim_config or SimConfig()
    game_cfg = game_config or GameModelConfig(
        recent_weeks=sim_cfg.recent_weeks,
        recency_decay=sim_cfg.recency_decay,
    )
    if (
        game_cfg.recent_weeks != sim_cfg.recent_weeks
        or game_cfg.recency_decay != sim_cfg.recency_decay
    ):
        raise ValueError(
            "game_config and sim_config must share recent_weeks and recency_decay"
        )
    if type(min_event_sample) is not int or min_event_sample < 1:
        raise ValueError("min_event_sample must be a positive integer")
    if type(target_season) is not int or type(target_week) is not int:
        raise ValueError("target_season and target_week must be integers")

    context = EmpiricalGameContext(
        raw_pbp, target_season, target_week, game_cfg
    )
    pbp_pre = _pregame_outcome_pool(
        scrimmage_pbp, target_season, target_week, raw_pbp=raw_pbp
    )
    outcome_index = _EmpiricalOutcomeIndex(pbp_pre, sim_cfg)
    turnover_index = EmpiricalTurnoverTransitionIndex(
        raw_pbp, target_season, target_week, game_date=game_date
    )
    kickoff_index = EmpiricalKickoffTransitionIndex(
        raw_pbp, target_season, target_week, game_date=game_date
    )
    special_index = EmpiricalSpecialTransitionIndex(
        raw_pbp, target_season, target_week, game_date=game_date
    )
    event_sampler = EmpiricalEventSampler(
        raw_pbp,
        target_season,
        target_week,
        recent_weeks=sim_cfg.recent_weeks,
        min_sample=min_event_sample,
        game_date=game_date,
    )
    scrimmage_resolver = EmpiricalScrimmageResolver(
        context,
        outcome_index,
        player_profiles,
        position_usage=position_usage,
        simulation_id=simulation_id,
        receiver_efficiency_shrinkage=sim_cfg.receiver_efficiency_shrinkage,
        turnover_index=turnover_index,
        special_event_sampler=event_sampler,
        special_transition_index=special_index,
    )
    resolver = EmpiricalPhaseResolver(
        context, scrimmage_resolver, event_sampler,
        kickoff_index=kickoff_index,
    )
    loop = EmpiricalGameLoop(context)
    return EmpiricalGameBundle(
        context=context,
        loop=loop,
        resolver=resolver,
        scrimmage_resolver=scrimmage_resolver,
        outcome_index=outcome_index,
        turnover_index=turnover_index,
        kickoff_index=kickoff_index,
        special_index=special_index,
        event_sampler=event_sampler,
    )


def _restrict_profiles_to_matchup(
    profiles: pd.DataFrame,
    home_team: str,
    away_team: str,
) -> pd.DataFrame:
    """Keep only eligible pregame profiles for the two teams in this game.

    A player traded between the matchup teams can have historical rows for
    both. In that case, retain the latest pregame team assignment; if the
    latest assignment is tied, fail closed rather than assign the player to
    an arbitrary team.
    """
    required = {"team", "player_id", "position"}
    missing = required - set(profiles.columns)
    if missing:
        raise ValueError(
            f"player profiles missing required columns: {sorted(missing)}"
        )

    home = str(home_team).strip().upper()
    away = str(away_team).strip().upper()
    if not home or not away or home == away:
        raise ValueError("home_team and away_team must be distinct non-empty teams")

    scoped = profiles.copy()
    scoped["team"] = scoped["team"].astype("string").str.strip().str.upper()
    scoped["player_id"] = scoped["player_id"].astype("string").str.strip()
    scoped["position"] = scoped["position"].astype("string").str.strip().str.upper()
    scoped = scoped.loc[
        scoped["team"].isin([home, away])
        & scoped["player_id"].notna()
        & scoped["player_id"].ne("")
        & scoped["position"].notna()
        & scoped["position"].ne("")
    ].copy()

    missing_teams = [team for team in (home, away) if not scoped["team"].eq(team).any()]
    if missing_teams:
        raise ValueError(
            "no eligible pregame player profiles for matchup team(s): "
            f"{missing_teams}; refusing to construct an incomplete roster"
        )

    # _make_profiles groups by team and player. A player traded between these
    # two teams can therefore appear twice; resolve only with an unambiguous
    # latest pregame week, never with target-week participation.
    duplicated = scoped["player_id"].duplicated(keep=False)
    if duplicated.any():
        if "last_week" not in scoped.columns:
            ids = sorted(scoped.loc[duplicated, "player_id"].astype(str).unique())
            raise ValueError(
                "player IDs have multiple matchup-team profiles without "
                f"last_week provenance: {ids[:10]}"
            )
        scoped["_profile_last_week"] = pd.to_numeric(
            scoped["last_week"], errors="coerce"
        )
        if scoped.loc[duplicated, "_profile_last_week"].isna().any():
            raise ValueError(
                "cannot resolve multi-team player profiles: last_week is missing "
                "or non-numeric"
            )
        keep_indices = []
        for player_id, rows in scoped.loc[duplicated].groupby("player_id", sort=False):
            latest = rows["_profile_last_week"].max()
            latest_rows = rows.loc[rows["_profile_last_week"].eq(latest)]
            if latest_rows["team"].nunique() != 1:
                raise ValueError(
                    "cannot resolve player team assignment: latest pregame week "
                    f"is tied across matchup teams for player_id={player_id}"
                )
            keep_indices.append(latest_rows.index[0])
        duplicate_ids = set(scoped.loc[duplicated, "player_id"].astype(str))
        scoped = scoped.loc[
            ~scoped["player_id"].astype(str).isin(duplicate_ids)
        ].copy()
        scoped = pd.concat([scoped, profiles.loc[keep_indices]], axis=0)
        scoped["team"] = scoped["team"].astype("string").str.strip().str.upper()
        scoped["player_id"] = scoped["player_id"].astype("string").str.strip()
        scoped["position"] = scoped["position"].astype("string").str.strip().str.upper()
        scoped = scoped.drop(columns=["_profile_last_week"], errors="ignore")

    if scoped["player_id"].duplicated().any():
        raise ValueError("matchup profiles contain duplicate player IDs after team resolution")
    if set(scoped["team"].dropna().astype(str)) != {home, away}:
        raise ValueError("matchup profile restriction did not retain both matchup teams")
    return scoped.reset_index(drop=True)


def _pregame_specialist_profiles(
    raw_pbp: pd.DataFrame,
    home_team: str,
    away_team: str,
    target_season: int,
    target_week: int,
    game_date: str | None = None,
) -> pd.DataFrame:
    """Return latest pregame kicker/punter identities for the matchup only.

    Historical event samples supply outcomes, never player identities. These
    profiles are sourced independently from raw PBP strictly before cutoff.
    """
    if raw_pbp.empty:
        return pd.DataFrame(columns=[
            "team", "player_id", "player_name", "position", "last_week"
        ])
    required = {"season", "week", "posteam", "game_date", "play_id",
                "kicker_player_id", "punter_player_id"}
    missing = required - set(raw_pbp.columns)
    if missing:
        raise ValueError(
            "raw_pbp missing columns required for pregame specialist profiles: "
            f"{sorted(missing)}"
        )
    pre = _regular_season(_pregame(raw_pbp, target_season, target_week)).copy()
    if game_date is not None:
        dates = pd.to_datetime(pre["game_date"], errors="coerce").dt.date
        pre = pre.loc[dates < pd.Timestamp(game_date).date()].copy()
    pre["posteam"] = pre["posteam"].astype("string").str.strip().str.upper()
    pre["season"] = pd.to_numeric(pre["season"], errors="coerce")
    pre["week"] = pd.to_numeric(pre["week"], errors="coerce")
    pre["play_id"] = pd.to_numeric(pre["play_id"], errors="coerce")
    pre["_game_date"] = pd.to_datetime(pre["game_date"], errors="coerce")
    pre = pre.loc[pre["posteam"].isin([home_team, away_team])].copy()
    records: list[dict[str, Any]] = []
    for team in (home_team, away_team):
        team_rows = pre.loc[pre["posteam"].eq(team)].copy()
        for role, id_column, name_column in (
            ("K", "kicker_player_id", "kicker_player_name"),
            ("P", "punter_player_id", "punter_player_name"),
        ):
            if id_column not in team_rows:
                continue
            rows = team_rows.loc[
                team_rows[id_column].notna()
                & team_rows[id_column].astype("string").str.strip().ne("")
            ].copy()
            if rows.empty:
                continue
            rows = rows.sort_values(
                ["season", "week", "_game_date", "play_id"],
                kind="mergesort",
            )
            latest = rows.iloc[-1]
            player_id = str(latest[id_column]).strip()
            player_name = (
                str(latest[name_column]).strip()
                if name_column in rows and pd.notna(latest.get(name_column))
                else player_id
            )
            records.append({
                "team": team, "player_id": player_id, "player_name": player_name,
                "position": role, "last_week": int(latest["season"]) * 100
                             + int(latest["week"]),
            })
    return pd.DataFrame(records, columns=[
        "team", "player_id", "player_name", "position", "last_week"
    ])


def _merge_specialist_profiles(
    profiles: pd.DataFrame, specialist_profiles: pd.DataFrame
) -> pd.DataFrame:
    """Add K/P profiles without overwriting an existing player's team identity."""
    if specialist_profiles.empty:
        return profiles.copy()
    out = profiles.copy()
    for _, specialist in specialist_profiles.iterrows():
        player_id = str(specialist["player_id"])
        existing = out.loc[out["player_id"].astype("string").eq(player_id)]
        if not existing.empty:
            teams = set(existing["team"].astype("string").str.upper())
            if teams != {str(specialist["team"]).upper()}:
                raise ValueError(
                    f"specialist {player_id!r} has conflicting pregame team profiles"
                )
            out.loc[out["player_id"].astype("string").eq(player_id), "position"] = str(
                specialist["position"]
            )
            continue
        out = pd.concat([out, pd.DataFrame([specialist])], ignore_index=True, sort=False)
    return out


def build_empirical_game_bundle_from_tables(
    raw_pbp: pd.DataFrame,
    scrimmage_pbp: pd.DataFrame,
    player_games: pd.DataFrame,
    player_team_week_position: pd.DataFrame | None,
    home_team: str,
    away_team: str,
    target_season: int,
    target_week: int,
    sim_config: SimConfig | None = None,
    game_config: GameModelConfig | None = None,
    pregame_roster: pd.DataFrame | None = None,
    simulation_id: int = 0,
    min_event_sample: int = 30,
    game_date: str | None = None,
) -> EmpiricalGameBundle:
    """Build profiles, position priors, and the connected game bundle.

    This mirrors the empirical core's pregame profile/position-usage setup,
    then adds the shared state and special-event transition indexes. No
    target-game player participation or outcomes are read.
    """
    if type(target_season) is not int or type(target_week) is not int:
        raise ValueError("target_season and target_week must be integers")
    if not str(home_team).strip() or not str(away_team).strip() or str(home_team) == str(away_team):
        raise ValueError("home_team and away_team must be distinct non-empty teams")
    sim_cfg = sim_config or SimConfig()
    pbp_pre = _pregame_outcome_pool(
        scrimmage_pbp, target_season, target_week, raw_pbp=raw_pbp
    )
    profiles = _make_profiles(
        player_games,
        pbp_pre,
        target_season,
        target_week,
        sim_cfg,
        pregame_roster,
    )
    # The profile universe is matchup-scoped even when no explicit roster is
    # supplied. This prevents zero-volume statlines for unrelated NFL teams.
    home_team = str(home_team).strip().upper()
    away_team = str(away_team).strip().upper()
    profiles = _restrict_profiles_to_matchup(profiles, home_team, away_team)
    specialists = _pregame_specialist_profiles(
        raw_pbp, home_team, away_team, target_season, target_week,
        game_date=game_date,
    )
    profiles = _merge_specialist_profiles(profiles, specialists)
    position_usage = {}
    for team in (home_team, away_team):
        position_usage[team] = {
            "QB": _position_usage(
                player_team_week_position, team, target_season, target_week,
                "targets", sim_cfg,
            ),
            "RB": _position_usage(
                player_team_week_position, team, target_season, target_week,
                "carries", sim_cfg,
            ),
            "REC": _position_usage(
                player_team_week_position, team, target_season, target_week,
                "targets", sim_cfg,
            ),
        }
    return build_empirical_game_bundle(
        raw_pbp,
        scrimmage_pbp,
        profiles,
        target_season,
        target_week,
        sim_config=sim_cfg,
        game_config=game_config,
        position_usage=position_usage,
        simulation_id=simulation_id,
        min_event_sample=min_event_sample,
        game_date=game_date,
    )
