# NFL_SIM_MODEL — DriveSim 2

DriveSim 2 is a research-first rebuild intended to generate believable
NFL player statlines for prop projections. The project is not trying to
perfectly replay every NFL rule before producing player outcomes.

## Current development direction

The new independent empirical core (v0.1.2, with pre-indexed offense/defense empirical sampling) is:

- `drivesim2_empirical.py`
- `test_drivesim2_empirical.py`
- `DRIVESIM2_EMPIRICAL_CORE_V0_1.md`
- `COLAB_RUN_EMPIRICAL_CORE.md`

It does not import or wrap the legacy engine. It uses the frozen research
archive's team-week and team-situation play-calling tendencies, row-level
historical scrimmage outcomes, player-level historical usage, and
team-position usage priors to generate seeded player statline distributions.

The current build connects the empirical player-outcome model to a shared
game-state loop. It is still research-stage: the next validation target is a
controlled single-game smoke test using the frozen 50-game manifest, not the
500-game validation batch.

The new research-only game-model components are:
- `game_state.py` / `test_game_state.py`: pure shared game-state primitives,
  with strict state validation and regulation-only clock boundaries.
- `event_transitions.py` / `test_event_transitions.py`: applies only fully
  resolved event outcomes supplied by a caller. It now has explicit contracts
  for offensive touchdowns, safeties, and turnovers on downs, including their
  scoring, possession, and next-phase requirements. It does not translate raw
  historical kick/return/penalty fields into NFL rule decisions.
- `kickoff_transition_audit.py` / `test_kickoff_transition_audit.py`:
  audits the kickoff sampler's pregame source pools and records the unresolved
  source-field semantics. The execution path does not infer receiving team
  from kickoff-row labels.
- `kickoff_transition_index.py` / `test_kickoff_transition_index.py`:
  pairs a kickoff sample with the next live scrimmage row from the same
  historical game. It uses observed next possession and field position,
  conditions the kickoff draw at league level, blocks return touchdowns, and
  requires an explicit structured own-kickoff-recovery flag. Explicit own
  recoveries, same-team continuations, and missing/invalid recovery flags fail
  closed; no own-recovery transition is enabled.
- `source_transition_reconciliation.py` /
  `test_source_transition_reconciliation.py`: read-only audit of structured
  kickoff, punt, field-goal, return-touchdown, and penalty source flags, with
  archive-wide/regular-season count splits and next-live-scrimmage row context.
  `COLAB_SPECIAL_TRANSITION_RECONCILIATION.md` loads the exact branch helper,
  hashes the raw Drive PBP, and saves a row-level evidence export. It does not
  authorize or enable any transition.
- `special_transition_index.py` / `test_special_transition_index.py`:
  resolves punts and field goals from observed next-live-play continuations.
  Made field goals enter the kickoff phase; missed field goals and punts use
  the observed next offense/spot. A blocked punt or blocked field goal
  recovered by the kicking team uses observed next down/distance. A non-blocked
  punt recovery by the kicking team is accepted only when the structured
  `fumble_recovery_1_team` field and paired next-live offense independently
  identify that same team; missing or conflicting recovery evidence remains
  unsupported.
- `drive_decision_index.py` / `test_drive_decision_index.py`: learns
  pregame situation-conditioned pass/run/punt/field-goal decision frequencies
  from raw PBP. It excludes no-play rows, fails closed below the configured
  support threshold, and is consumed by the empirical scrimmage resolver.
- `empirical_clock.py` / `test_empirical_clock.py`: learns action-specific
  elapsed time between successive live-play starts in the same period. It
  excludes period-boundary intervals and fails closed below clock support.
- `opening_drive_index.py` / `test_opening_drive_index.py`: samples the first
  live scrimmage row from pregame historical games to initialize both opening
  possession and offense-relative field position, without assuming kickoff
  team-label semantics.

- `game_model_context.py` / `test_game_model_context.py`: binds opening-drive,
  pass/run/special decision, try-choice, and clock indexes to one matchup
  cutoff and seeded RNG interface.
- `game_loop.py` / `test_game_loop.py`: runs a phase-aware shared-state loop
  through scrimmage, try, kickoff, free-kick, period-end, and game-over phases.
- `scrimmage_outcome_adapter.py` / `test_scrimmage_outcome_adapter.py`:
  converts ordinary sampled pass/run rows into scrimmage, touchdown, and
  turnover-on-downs transitions. Interceptions and lost fumbles are resolved
  separately through paired historical continuations; safeties and defensive
  return touchdowns remain blocked.
- `try_decision_index.py` / `test_try_decision_index.py` and
  `try_outcome_adapter.py` / `test_try_outcome_adapter.py`: estimate
  extra-point versus two-point choice by team and period, then normalize the
  sampled conversion result and scoring.
- `empirical_scrimmage_resolver.py` / `test_empirical_scrimmage_resolver.py`:
  connects the situation decision index, player role selection, empirical
  pass/run outcome index, play-clock sampler, and normalized state adapter.
  It accumulates QB/RB/receiver statlines and preserves the empirical source
  and support counts for every resolved scrimmage sample. It also routes punt
  and field-goal decisions through the special-event sampler and observed
  next-live-play transition index. Explicit kicker, punter, kickoff-returner,
  and punt-returner IDs and dedicated source yardage fields are credited to
  matchup player statlines; incomplete or contradictory player attribution
  fails closed. Return touchdowns and free-kick outcomes remain unsupported.
- `empirical_phase_resolver.py` / `test_empirical_phase_resolver.py`:
  routes scrimmage, conversion, and ordinary kickoff phases through their
  empirical indexes and normalized adapters. Kickoff return touchdowns and
  free-kick phases remain blocked.
- `turnover_transition_index.py` / `test_turnover_transition_index.py`:
  pairs each pregame interception/lost-fumble row with the next live scrimmage
  row in that historical game. It uses the observed next offense and
  offense-relative field position, skips return touchdowns, and fails closed
  for missing or contradictory continuations.
- `empirical_game_factory.py` / `test_empirical_game_factory.py`: builds
  player profiles and QB/RB/receiver position priors from pregame tables, then
  assembles the pregame context, outcome/transition indexes, special-event
  sampler, player statline resolver, phase resolver, and shared game loop
  under one consistent recency/cutoff configuration. The bundle supports
  repeatable seeded `run` and `run_many` calls while reusing pre-indexed
  historical data and resetting per-simulation outputs.
- `COLAB_RUN_CONNECTED_GAME.md`: single-game smoke-test instructions using
  full raw PBP, enriched scrimmage outcome pool, and frozen player-game and
position-week archives. It saves
  complete or fail-closed partial outputs without starting a batch run.

The shared game path now connects opening possession/field position, drive
and try decisions, empirical play-clock sampling, pass/run outcomes, player
statline accumulation, turnovers, punts, field goals, kickoffs, and period
advancement. Successful bundle runs return the game trace, player statlines,
sampled outcome rows, and empirical-source/support audits.

This is not yet a complete or calibrated game simulator. The shared transition layer now has tested contracts for safeties/free kicks, defensive return touchdowns, and a bounded overtime possession sequence. The empirical event samplers still fail closed for unsupported return-touchdown, free-kick, and special-teams continuation cases; overtime kicking-play opportunity rules are not independently tracked. The current statline accumulator covers QB/RB/receiver offense; punter, kicker, and returner statlines are not yet implemented.

The next-live-play indexes are unit-tested against synthetic sequences. A read-only raw-PBP inventory and a targeted special-teams row audit have been completed, but count reconciliation and row-level next-live pairing remain incomplete. The printed targeted examples show multiple recovery/return variants; they do not establish complete empirical support or authorize enabling unsupported transition classes. The kickoff source-pool audit remains descriptive and does not establish return-team field semantics by itself.

The empirical statline core now also validates its configuration, derives
first downs from simulated yards gained rather than historical first-down
flags, respects goal-to-go distance after a first down, and refuses to sample
an outcome pool below `min_outcome_pool`. These are regression-tested on the
research branch.

## Research archive

The compact versioned archive is under
`research_data/2026-11-18_v1`. Full parquet files remain in Google Drive at
`NFL_Model/drivesim_v1_research/research_archive/2026-11-18_v1`.

The committed archive includes team-week play calling, team-situation play
calling, team-situation outcome references, player-team-week-position
aggregates, game index, and schema manifest. The larger row-level scrimmage
PBP and player-game parquet files remain in Drive.

## Research branch and safety

Current development branch:
`research/drivesim2-adapter-preflight-v1`

The frozen 50-game manifest is preserved. All changes are research-only.
Canonical `main`, production database, publishing, and deployment are
untouched. The 500-game batch remains separately gated.

## Legacy engine

The recovered legacy engine and its adapter/audit work remain in the
repository as historical research artifacts. The new empirical statline core
does not depend on them. Do not treat legacy engine readiness as a prerequisite
for developing or validating the new core.
