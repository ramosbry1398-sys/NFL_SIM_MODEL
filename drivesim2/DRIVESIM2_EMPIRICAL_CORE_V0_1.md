# DriveSim 2 empirical statline core — v0.1.3

## Purpose

This is the new research-first DriveSim 2 simulation core. It is an independent
implementation and does **not** import, wrap, or depend on DriveSim 1 or the
recovered legacy engine.

The output target is a distribution of player statlines for a matchup:
passing attempts/completions/yards/TDs/INTs, carries/rushing yards/TDs,
targets/receptions/receiving yards/TDs, sacks taken, and fumbles lost.

The first milestone is a repeatable, empirical player-statline generator. It
does not claim full NFL clock, special-teams, penalty, or possession-rule
fidelity. Those mechanics can be added after the player outputs are measured.

## Research translated into model components

| Research artifact | Use in v0.1 |
|---|---|
| `scrimmage_pbp.parquet` (429,335 x 57) | Source of joint, row-level pass/run outcomes; only credited rushing plays and attributable completions enter player outcome pools; legitimate negative yards remain eligible |
| `team_situation_playcalling.csv.gz` | Primary team pass/run probabilities by down, distance, and field position |
| `team_week_playcalling.csv.gz` | Team-level action fallback when a situation pool is sparse |
| `team_situation_outcomes.csv.gz` | Independent pregame calibration reference for mean yards, completion, sack, turnover, TD, and first-down rates; not used to fabricate individual play rows |
| `player_games_trimmed.parquet` | Player-level pregame usage and production priors |
| `player_team_week_position.csv.gz` | Team positional carry/target shares used to stabilize role allocation |

The archive schema was profiled in GitHub Actions. In particular,
`player_team_week_position` is aggregated by team and position; it is not a
player-identity table. Player identities and historical usage come from
`player_games_trimmed.parquet` and player IDs in pregame PBP.

## Core flow

1. Apply a strict season/week cutoff. No target-week player stats or PBP rows
   enter player profiles, play-calling tendencies, outcome pools, or volume.
2. Build recent player profiles from prior player games and prior PBP
   participation. Use a supplied pregame roster to restrict eligibility when
   available; otherwise use recent participation as an explicitly imperfect
   roster proxy.
3. Sample team scrimmage-play volume from that team's recent historical games,
   with a league fallback.
4. Choose pass/run using recency-weighted empirical team situation counts,
   then team-week, league-situation, and league-week backoffs.
5. Select the passer, rusher, and receiver using player-specific usage, with
   team-position usage shares as a stabilizing prior.
6. Sample actual historical play rows. Prefer the selected player's own
   historical passer/rusher pool when it has adequate support; otherwise use
   recency-weighted offense-team, opponent-defense, and league situation
   backoffs. Sampling
   indexes are built once per matchup, not rescanned for every simulated play.
7. Distinguish dropbacks, pass attempts, and receiver targets. QB role usage
   counts pass attempts plus sacks as dropbacks. A pass attempt with no
   identifiable receiver (for example, a throwaway) counts for the QB but does
   not create a receiver target. Receiver target usage requires an actual pass
   attempt and receiver ID. Completed passes must have a receiver ID and
   dedicated receiving-yard value before entering the outcome pool.
8. Require a rusher ID and dedicated rushing-yard value for a sampled carry.
   Use dedicated receiving/rushing yard columns for player attribution; do not
   substitute generic play yards when a credited player-stat field is absent.
9. Allocate each completed pass consistently to QB passing yards and receiver
   receiving yards. TDs and receptions remain coherent.
10. Return per-simulation player statlines, per-team source audits, and a
    weighted pregame outcome-rate reference.

## Important safeguards

- No target-game or target-week PBP rows are sampled.
- When a source contains `season_type`, model histories are restricted to
  regular-season (`REG`) rows. This applies consistently to player profiles,
  playcalling, outcomes, opening-drive initialization, clock intervals, and
  special-event pools.
- Pass outcomes require an actual pass-attempt or sack event. Target attribution
  requires a non-null receiver ID; completed passes without receiver identity or
  dedicated receiving yards are excluded.
- Run outcomes require a non-null rusher ID and dedicated rushing yards.
- No-play and penalty-no-play rows are excluded when their flags are present.
  Extra-point and two-point conversion attempts are also excluded from
  scrimmage pass/run outcome pools. A generic penalty flag is not used to
  discard all penalty-marked plays because accepted penalties can accompany
  valid credited statistics.
- The row-level simulator now requires passer identity and explicit interception,
  fumble-lost, touchdown, passing-touchdown, and rushing-touchdown flags.
  Missing event-attribution fields fail at schema validation rather than
  silently producing zero turnovers or touchdowns.
- Zero-support sampling weights are rejected; they are never converted into a
  uniform distribution. Outcome pools below `min_outcome_pool` also fail closed.
- Legitimate negative rushing and receiving yards are preserved.
- No synthetic yardage or generic 50/50 pass/run fallback is generated.
- Insufficient empirical play support raises an error.
- All simulation draws are seeded and repeatable.
- Player-level outcome pools are used only above a minimum sample threshold.
- Receiver efficiency is shrunk toward the team's positional baseline and
  bounded to avoid overreacting to small samples.
- The default roster proxy is not equivalent to a pregame inactive/active list.
  Historical validation should use a true pregame depth chart/roster when one
  is available.

## Shared game-state and event-transition foundation

The research branch now contains two isolated layers that are not yet wired
into the empirical player-statline loop:

- `game_state.py` defines immutable shared state for both teams, including
  possession, period clock, score, down, distance, field position, and drive
  counters. Its scrimmage transition covers only ordinary non-scoring,
  non-turnover plays and fourth-down failures.
- `event_transitions.py` applies a caller-supplied, fully normalized event
  resolution. It now includes explicit offensive touchdown, safety, and
  turnover-on-downs contracts in addition to kick, turnover, and penalty
  events. The caller must provide next possession, next offense-relative
  yardline, elapsed clock, points/scoring team, and next event phase. Penalties
  also require explicitly enforced next down and distance.
- `drive_decision_index.py` estimates pregame situation-conditioned pass/run/
  punt/field-goal decisions from raw PBP. It is not yet connected to the
  player-statline loop.
- `empirical_clock.py` estimates time between successive live-play starts
  within a period. It is not yet connected to the shared game-state loop.
- `opening_drive_index.py` samples the first live scrimmage row from prior
  games to initialize opening possession and offense-relative field position.
  It avoids interpreting kickoff team labels.
- `game_model_context.py` binds opening-drive initialization, drive decisions,
  and empirical clock sampling to one matchup cutoff and a shared RNG
  interface.
- `game_loop.py` runs the common `GameState` through explicit scrimmage,
  try, kickoff, free-kick, period-end, and game-over phases. Its resolver
  callback must return fully normalized event transitions.
- `scrimmage_outcome_adapter.py` converts ordinary sampled pass/run rows
  into scrimmage, offensive touchdown, and turnover-on-downs transitions.
  Interceptions and lost fumbles are resolved separately by paired historical
  next-live-play transitions; safeties and defensive return touchdowns remain
  blocked.
- `try_decision_index.py` models extra-point versus two-point choice by team
  and period; `try_outcome_adapter.py` converts the sampled conversion result
  into points and the pending kickoff phase.
- `empirical_scrimmage_resolver.py` consumes the shared decision, player-role,
  empirical outcome, and play-clock indexes, then calls the normalized
  scrimmage adapter. It accumulates passing/rushing/receiving player statlines
  with passing yards equal to receiving yards and passing TDs equal to
  receiving TDs. It records the selected backoff tier and support count.
  Punt and field-goal decisions now use the special-event sampler and
  next-live-play continuation index; interceptions/lost fumbles use the
  turnover continuation index.
- `empirical_phase_resolver.py` routes scrimmage, conversion, and ordinary
  kickoff phases. Kickoffs are sampled from the league pool because historical
  kickoff-row team labels are ambiguous; the paired next live scrimmage row
  supplies observed next possession and field position. Kickoff return
  touchdowns and free-kick phases still fail closed.
- `turnover_transition_index.py` pairs pregame interception/lost-fumble rows
  with the next live scrimmage row from the same historical game. It uses the
  observed next offense and offense-relative field position rather than
  reconstructing return rules. Return touchdowns and unpaired rows are blocked.
- `empirical_game_factory.py` assembles the cutoff-consistent game context,
  pass/run outcome index, turnover/kickoff/special continuation indexes,
  special-event sampler, scrimmage/phase resolvers, and shared game loop into
  one reusable matchup bundle. It supports repeatable seeded `run` and
  `run_many` calls while reusing indexes and resetting per-game outputs.
  Successful runs return player statlines, game trace, sampled rows, and
  source/support audits.

The historical special-event sampler does not itself provide all resolved
values. The new transition indexes pair sampled event rows with the next live
scrimmage row from the same historical game, using observed next possession
and offense-relative spot instead of converting kick distance or return yards
into a guessed spot. Return touchdowns, safeties/free kicks, penalty
enforcement, and overtime remain unsupported. The indexes are unit-tested on
synthetic sequences but still require an archive-wide audit against the frozen
raw PBP before their empirical transition rates are considered validated.

## Deliberate v0.1 simplifications

- Team play volume is sampled from historical game-level scrimmage play counts.
- Down/distance/field state is tracked approximately to condition subsequent
  play calls; turnovers, touchdowns, and failed fourth downs reset the
  simplified team-side drive state.
- The original v0.1.3 statline-only core still simulates the two teams'
  scrimmage distributions independently. The newer shared-state game path
  couples possession, score, clock, tries, kickoffs, punts, and field goals,
  but does not yet add score-conditioned playcalling or overtime.
- Punter, kicker, and returner statlines, return touchdowns, safeties/free
  kicks, and penalty enforcement remain outside the connected path.
- This is a research game-simulation path, not yet a calibrated or complete
  NFL game replay model.

## Immediate validation sequence

1. Run 10 seeded simulations for a single game in the already-frozen 50-game
   manifest (initial smoke test only).
2. Inspect player participation, team play volume, QB/receiver stat coherence,
   usage concentration, and output ranges.
3. Compare simulated distributions with actual player statlines for that
   frozen target game. Do not use the target game's outcomes as inputs.
4. Fix systematic errors in opportunity allocation, playcalling, player
   selection, and outcome distributions.
5. Only after the single-game smoke test passes, prepare a small multi-game
   validation batch. The 500-game batch remains separately gated.

## Files

- `drivesim2_empirical.py`: independent simulation core (v0.1.3, pre-indexed offense/defense sampling with stat-attribution filters)
- `game_state.py` and `test_game_state.py`: pure shared game-state primitives and regression tests
- `event_transitions.py` and `test_event_transitions.py`: explicit resolved-event contract and state transition tests
- `kickoff_transition_audit.py` and `test_kickoff_transition_audit.py`: frozen-pool kickoff source-field and team-label diagnostics; execution remains blocked until source semantics are validated
- `drive_decision_index.py` and `test_drive_decision_index.py`: pregame four-action drive-decision index
- `empirical_clock.py` and `test_empirical_clock.py`: pregame same-period play-cycle clock model
- `opening_drive_index.py` and `test_opening_drive_index.py`: empirical first-possession and opening field-position initializer
- `game_model_context.py` and `test_game_model_context.py`: shared opening/decision/clock context
- `game_loop.py` and `test_game_loop.py`: phase-aware shared game loop
- `scrimmage_outcome_adapter.py` and `test_scrimmage_outcome_adapter.py`: normalized pass/run state transitions
- `try_decision_index.py` and `test_try_decision_index.py`: empirical conversion choice
- `try_outcome_adapter.py` and `test_try_outcome_adapter.py`: conversion scoring transition
- `empirical_scrimmage_resolver.py` and `test_empirical_scrimmage_resolver.py`: integrated pass/run game-state and player-statline resolution
- `empirical_phase_resolver.py` and `test_empirical_phase_resolver.py`: composite scrimmage/try/kickoff phase routing
- `turnover_transition_index.py` and `test_turnover_transition_index.py`: observed next-live-play turnover continuation
- `empirical_game_factory.py` and `test_empirical_game_factory.py`: matchup bundle wiring
- `COLAB_RUN_CONNECTED_GAME.md`: one-game connected engine smoke test from full raw PBP and pregame player tables
- `COLAB_KICKOFF_TRANSITION_AUDIT.md`: reproducible audit cell for the frozen 50-game target set
- `test_drivesim2_empirical.py`: deterministic and coherence tests
- `profile_research_archive.py`: archive schema profiler
- `COLAB_RUN_EMPIRICAL_CORE.md`: one-cell Colab smoke-test instructions

All work is on `research/drivesim2-adapter-preflight-v1`. Canonical `main`,
production data, and deployments are untouched.
