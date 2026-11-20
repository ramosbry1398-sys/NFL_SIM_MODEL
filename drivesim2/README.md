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

The current build is establishing a shared game-state layer and an explicit
event-resolution contract before connecting special events to the empirical
statline generator. The immediate target remains a controlled single-game
smoke test from the frozen 50-game manifest, not the 500-game validation batch.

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
  conditions the kickoff draw at league level, and blocks return touchdowns.
- `special_transition_index.py` / `test_special_transition_index.py`:
  resolves punts and field goals from observed next-live-play continuations.
  Made field goals enter the kickoff phase; missed field goals and punts use
  the observed next offense/spot. A blocked punt recovered by the kicking team
  uses observed next down/distance.
- `drive_decision_index.py` / `test_drive_decision_index.py`: learns
  pregame situation-conditioned pass/run/punt/field-goal decision frequencies
  from raw PBP. It excludes no-play rows and fails closed below the configured
  support threshold. This decision index is not yet wired into the statline
  simulation loop.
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
  converts sampled pass/run rows into ordinary scrimmage, touchdown, and
  turnover-on-downs transitions. It fails closed on interceptions, lost
  fumbles, safeties, and unattributed touchdowns until their return/possession
  semantics are resolved.
- `try_decision_index.py` / `test_try_decision_index.py` and
  `try_outcome_adapter.py` / `test_try_outcome_adapter.py`: estimate
  extra-point versus two-point choice by team and period, then normalize the
  sampled conversion result and scoring.
- `empirical_scrimmage_resolver.py` / `test_empirical_scrimmage_resolver.py`:
  connects the situation decision index, player role selection, empirical
  pass/run outcome index, play-clock sampler, and normalized state adapter.
  It accumulates QB/RB/receiver statlines and preserves the empirical source
  and support counts for every resolved scrimmage sample. It fails closed when
  the decision index selects a punt or field goal because special-team
  transition semantics are not yet resolved.
- `empirical_phase_resolver.py` / `test_empirical_phase_resolver.py`:
  routes scrimmage, conversion, and ordinary kickoff phases through their
  empirical indexes and normalized adapters. Kickoff return touchdowns and
  free-kick phases remain blocked.
- `turnover_transition_index.py` / `test_turnover_transition_index.py`:
  pairs each pregame interception/lost-fumble row with the next live scrimmage
  row in that historical game. It uses the observed next offense and
  offense-relative field position, skips return touchdowns, and fails closed
  for missing or contradictory continuations.
- `empirical_game_factory.py` / `test_empirical_game_factory.py`: assembles
  the pregame context, pass/run outcome index, turnover/kickoff/special-event continuation indexes,
  special-event sampler, player statline resolver, phase resolver, and shared
  game loop under one consistent recency/cutoff configuration.

The phase-aware loop and ordinary scrimmage adapter are now connected by a
stable transition contract, but the adapter is not yet wired to the existing
player-statline sampler. Special-team resolution, turnovers, coupled player
outcomes, and overtime remain model-building work.

The shared loop now binds opening possession/field position, drive and try
decisions, empirical clock sampling, ordinary pass/run progression, touchdown
tries, kickoffs, and period advancement. Remaining integration work is to wire
the existing player-statline sampler into the loop and resolve punt, field-goal
miss, kickoff/free-kick return, interception, fumble, and overtime transitions.

The kickoff and turnover audits also report the first subsequent live
scrimmage row and observed team/field-position labels; return-touchdown rows are
skipped when an intervening try and kickoff make the next scrimmage row
non-immediate. These diagnostics do not approve event execution.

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
