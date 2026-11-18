# DriveSim 2 — Adapter Screen and Contract v1

Date: 2026-11-18
Branch: research/drivesim2-adapter-preflight-v1
Canonical engine: drivesim2/drivesim2_engine.py
Canonical engine blob: f4c562654c4b4c2e8183ecefef001e36c6bb1e46

## Scope and protection

This is a research-only adapter track. Do not edit the canonical engine or its original copy. Do not run the 500-game batch until the user explicitly authorizes it and all preflight gates pass.

## Repository screen

The current `drivesim2/` directory contains the canonical engine, an identical original copy, a standalone smoke-test gate, a reconnect handoff, requirements, and the research-data archive. There is no adapter implementation or empirical preflight test module yet.

The existing `test_engine_gate.py` is a smoke test only. Its standalone run configures no empirical assets, so it exercises synthetic fallbacks. It does not establish historical-data integrity or empirical simulation validity.

## Confirmed engine contracts and blockers

### 1. Historical roster cutoff

`build_roster(team, season=2025)` filters by team and season only, then takes the last 100 team rows. It has no week or kickoff cutoff. The adapter must provide a strictly pregame-filtered player frame and bind the target season when calling the builder. For same-week player-game rows, use a conservative exclusion unless a reliable game-level timestamp is available.

### 2. NFL quarter boundary handling — critical

`execute_play()` calls `advance_clock()` before it applies the sampled play result. `advance_clock()` calls `end_quarter()` as soon as the quarter clock reaches zero. At halftime, `end_quarter()` changes possession to the second-half kickoff team. The still-unresolved prior play is then applied after that transition.

Also, `advance_clock()` loops while elapsed seconds remain. If a play's elapsed time exceeds the time left in the quarter, the excess is incorrectly subtracted from the next quarter. NFL rules do not carry the excess play duration into the next quarter: the play finishes, the clock is at 00:00, and the period transition occurs after the play is complete.

Adapter requirement: replace clock advancement at the instance/runtime layer so it consumes no more than the remaining current-quarter time and defers `end_quarter()` until the engine's run loop regains control after the completed play. Verify Q1/Q2/Q3/Q4 boundaries, halftime possession, scoring on the final play, and overtime separately. Do not modify the canonical engine.

### 3. Outcome sampling

`sample_outcome()` uses exact `OUTCOME_GROUPS`, then `GLOBAL_OUTCOME_GROUPS`, then synthetic `fallback_outcome()`. The adapter must replace this with a fail-closed empirical sampler and record source, relaxation level, and sample count for each sampled play.

Use the already-verified bucket definitions. Normalize down keys to the engine's string values (`"1"` through `"4"`, or `"none"`). The 412 previously sparse exact buckets were resolved by dropping field position in the league pool at MIN_SAMPLE=30. Keep the full hierarchy:
- team_recent
- team_full
- league_recent
- league_full

Within each source, try exact action/down/distance/field, then drop field position. Preserve action. Never use a synthetic outcome when empirical support is insufficient.

The exact recent-window definition used in the successful audit must be carried forward from its audit configuration; do not silently choose a new window.

### 4. Two-point conversion rows

The 1,091 missing-down pass rows identified in the audit are conversion attempts (ydstogo=0, clustered at the opponent 1–2 yard line). Exclude them from ordinary pass outcome pools. If conversion attempts are modeled, use a separate conversion process and data pool. Do not classify them as ordinary pass plays.

### 5. Action selection

`model_action()` does not use `home_pass_rate` or `away_pass_rate`; it uses the global action model or 50/50 fallback. `go_play_action()` is hardcoded. The adapter must provide team-specific, situation-specific empirical action probabilities, weighted by play counts (not unweighted averages of weekly rates), and use them for both normal decisions and fourth-down go decisions.

### 6. Special teams and scoring

The current engine generates field goals, punts, punt returns, kickoffs, PATs, and two-point conversions synthetically or deterministically. The blocked-field-goal draw is calculated but does not affect the result. These paths cannot be treated as empirically validated.

The compact `scrimmage_pbp.parquet` archive schema includes field-goal and punt indicators/results but omits several required special-teams fields (e.g. full kickoff/return/PAT/two-point outcome detail). Before full-game preflight, expand the derived archive from the original PBP source with the required special-teams event fields, or explicitly fail the full-game gate. Do not silently accept synthetic special-teams behavior.

### 7. Simulated event flags

The engine uses sampled historical `touchdown` and `first_down` flags in state transitions. Historical flags must not be copied into a simulated game as if they were outcomes of the new simulated state. Derive first downs and touchdowns from the sampled yardage and current simulated state, with explicit treatment of interception, fumble, penalty, and goal-line cases.

### 8. Opening possession

The constructor initializes possession and first-half kickoff to the away team, and `run()` kicks off to the current possession. Opening possession must be randomized independently of the target game's realized result (or supplied as a pregame coin-toss input where historically available). Do not infer it from the target game's opening result.

## Adapter architecture

Keep the adapter outside the canonical engine and attach per-game behavior to each simulator instance. Avoid mutating shared module globals across concurrently executing games. For sequential execution, snapshot and restore any module globals in a `try/finally` block.

Each target game must receive:
1. A pregame-only player-games frame.
2. A pregame-only team play-calling frame.
3. A pregame-only empirical play-outcome frame.
4. Explicit data-cutoff metadata and source hashes.
5. A per-game audit log of every action/outcome source and fallback level.

The cutoff must be strict. Exclude same-date PBP games unless actual kickoff timestamps prove they finished before the target kickoff. Exclude target-game and later-week player usage.

## Preflight gates (all required)

- Canonical engine SHA matches the screened blob.
- All source frames and required columns validate.
- Target game, same-day, and later-week rows are absent from every input frame.
- Both team rosters are populated and contain a usable QB.
- Team-specific action probabilities are available for required situations or a declared, audited league fallback is used.
- Every run/pass outcome has empirical support at or above the configured minimum after documented relaxation.
- Conversion rows are excluded from normal pass pools.
- No synthetic run/pass fallback is reachable.
- Special-teams paths are empirical or the full-game gate fails.
- Quarter-boundary and halftime tests prove play resolution occurs before period transition, with no excess play time carried into the next quarter.
- Repeated seeded runs are deterministic.
- Audit logs contain no unreported source fallback.

No 500-game batch may start until all gates pass and the user explicitly authorizes it.


## Implementation progress — 2026-11-18

Research-only files added:
- `drivesim2/research_adapter.py`
- `drivesim2/test_research_adapter.py`
- `.github/workflows/drivesim2-adapter-tests.yml`

Automated test result for adapter commit `ec69ddcb4952bccb611db71017fde23337d28fb1`: **6 passed**. CI validates strict pregame filtering, same-date PBP exclusion, empirical elapsed-clock construction, play-level sampling, conversion-row exclusion, fail-closed sparse pools, period-end clock capping, post-play quarter transition, halftime possession reset, and kickoff gating.

The sampler now pre-indexes its empirical pools instead of repeatedly scanning the full PBP table on every simulated snap. Recent windows are based on the last N distinct pregame season/week values; `recent_weeks` remains a required explicit parameter and must be set from the validated audit configuration.

The clock adapter caps elapsed time at the current period boundary, records discarded excess time, and defers `end_quarter()` until the wrapped `execute_play()` has returned. The live play's score, possession change, and PAT branch therefore resolve before halftime/period transition.

The adapter currently blocks unsupported event paths rather than substituting synthetic outcomes: kickoff/returns, field goals, punts, PATs, two-point conversions, penalties, interception returns, and fumble returns. This is intentional. A full-game run is not yet supported and must fail closed until these empirical event models are added.

Historical `first_down` and `touchdown` labels are zeroed on sampled rows so the engine derives them from the simulated state and yardage. Player touchdown attribution still requires a separate verified correction before box-score validation.

Canonical engine blob remains `f4c562654c4b4c2e8183ecefef001e36c6bb1e46`; no canonical engine edits, production changes, or simulations have been made.


### Latest verification — commit `398913c8ae82c40259c738f46e1583753b2f2c64`

- Research adapter CI: **11 passed in 0.55s**.
- Canonical engine gate: **success**.
- Integration tests execute the real canonical engine's `execute_play()` across Q1, halftime, and Q3 boundaries. They verify the play log remains in the period where the play began, the period clock is capped at zero, excess play duration is not carried into the next quarter, and halftime possession changes only after play resolution.
- Roster integration test confirms the target season is explicitly bound rather than accidentally using the engine's 2025 default.
- TD attribution now follows the simulated scoring event and the players selected for the simulated play, not the source PBP touchdown flag.

Elapsed-clock values are derived from the difference between successive snap clocks where observable; same-clock/terminal rows use a five-second lower-bound estimate, and period-crossing rows use the remaining period clock. This is an explicit approximation that must be included in the model validation report.

The branch remains research-only. The engine source hash is unchanged. Full-game simulation remains blocked because special teams, penalty, and turnover-return outcome models are not yet implemented.


### Follow-on fixes and latest CI — commit `c5659d4baf6b5872708ce43b3cfadb9e92e6696c`

- Adapter tests: **13 passed in 0.97s**.
- Canonical engine gate: **success**.
- Added an indexed sampler so each play samples from prebuilt team/league, recent/full, exact/drop-field pools without rescanning all 429k rows.
- Added strict roster aggregation-column validation and a test proving the constructor uses the target season rather than the engine's default 2025.
- Added simulated-score-based QB/RB/receiver touchdown attribution.
- Added raw PBP special-teams/penalty/turnover schema discovery via `special_teams_column_audit()`. It reports exact available columns, event coverage, examples, and play-type counts without assuming the 372-column raw schema.
- Fixed regular-season overtime expiry: the single 10-minute overtime period now ends after its final live play; a tied expiry does not restart another overtime period. This has a real-engine integration test.

The next required data step is to run `special_teams_column_audit(pbp_raw)` against the existing Drive-mounted raw PBP dataframe, then implement empirical special-team, penalty, and return samplers against the actual source columns. No new download is needed; use the already archived raw Parquet in Drive. Do not start simulations while these event models are blocked.
