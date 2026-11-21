# DriveSim 2 — Authoritative Chat Handoff
**Prepared:** 2026-11-21  
**Purpose:** Reset a ChatGPT conversation and continue this project without losing its mission, constraints, research history, current state, or next decision path.  
**Repository:** `ramosbry1398-sys/NFL_SIM_MODEL`  
**Active branch:** `research/drivesim2-adapter-preflight-v1`  
**Last verified simulator source commit at handoff:** `2655b87450b235fc8dcd94457add85852be28c1f`  
**Latest completed smoke-test run:** `/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/simulation_outputs/connected_game_v0_4_runs/20261121T175749Z_1795283869742449576_seed20261120`

---

## 1. New-chat startup instruction

Read this entire document before taking action. Treat it as the authoritative continuation record, but verify live repository state before editing code because the branch may have advanced since this document was committed.

Continue building **DriveSim 2**, an independent NFL game and player-statline simulation model. Do not redirect the work to the separate NFL props model. Do not revive, wrap, copy, or retrofit DriveSim 1 / legacy simulator logic. The point of DriveSim 2 is to build a better simulator from the user's accumulated research, source data, and statistically defensible methods.

Work autonomously through research, GitHub inspection, code audits, fixes, and tests. Do not pause for confirmation between ordinary research tests or bug fixes. The user executes Colab cells; the assistant cannot directly execute their Colab runtime or read their mounted Drive. When the user posts a Colab output—even if the message has no accompanying question—treat it as the latest run result, inspect it, diagnose it, and continue. Never ask what the pasted output is.

Maintain a rigorous distinction between:
1. **Data support:** suitable source rows exist.
2. **Semantic validity:** source fields and team/player/event labels mean what the model assumes.
3. **Rule/state-transition validity:** the event can be executed correctly in the shared game state.
4. **Statistical validity:** the resulting simulated distributions resemble held-out historical games.
5. **Operational validity:** runs are reproducible, fully captured, and restartable.

A completed run is not proof of model accuracy. Do not expand to multi-game validation until the single-game result passes the required semantic, state, and statline audits.

Keep work on the research branch. Never change `main`, merge, deploy, publish, run production migrations, or write to production databases. Do not change the frozen target manifest. Do not relax minimum-support thresholds or add generic fallback behavior merely to make a run complete. Do not discard audit evidence. Do not delegate to Gemini or incur large batch execution without explicit authorization. Do not expose the Colab GitHub token.

When finished with the immediate investigation, keep this handoff current with the new commit, run path, test status, decisions, and next action.

## 2. Mission and success criteria

### Mission
Build a new, statistically grounded NFL full-game simulator that generates coherent game state transitions and player statlines. Use the accumulated NFL research and source archives to construct and improve DriveSim 2. This is not an exercise in salvaging DriveSim 1.

### What success requires
- Coherent regulation and overtime state progression under explicitly supported rules.
- Correct possession, field position, down/distance, period, and clock behavior.
- Complete, rule-valid scoring sequences: touchdowns, tries, kickoffs, safeties/free kicks, defensive and return scores, and field goals.
- Correct offensive, defensive, and special-teams player attribution.
- Team-level and player-level box-score accounting that reconciles with game score and event trace.
- Realistic distributions across game outcomes, play calls, player usage, and statlines, validated against held-out historical games.
- Leakage-safe pregame inputs: target-game events, target-week outcomes, and post-target information must not enter model fitting or sampling.
- Frozen, reproducible evaluation across the exact 50-game manifest, with explicit per-game and aggregate diagnostics.
- Persistent artifacts for every run, including source commit, hashes, inputs, config, seeds, outputs, trace, audits, and exceptions.

A successful smoke test is only an execution gate. It is not a calibration or accuracy gate.

## 3. User's explicit working instructions and boundaries

### Autonomy and communication
- Proceed through useful tests and audits without asking for permission between each step.
- Inspect GitHub directly when useful; the user has authorized repository fixes in the research project.
- If code can be improved using the research, improve it rather than merely describing issues.
- Provide complete, directly runnable Colab cells when the user needs to execute something.
- Prefer one robust run cell over repeated isolated probes.
- After a user posts Colab output, automatically inspect and diagnose it.
- Be direct and technically precise. Do not ask the user to repeat known project context.
- Preserve exact run evidence and explain whether a test was actually executed and passed. Never report a commit as tested if it only contains a test that has not run.

### Research and production boundaries
- All work stays on `research/drivesim2-adapter-preflight-v1` unless the user explicitly changes that instruction.
- Do not modify `main`.
- No production DB writes, migrations, deployment, publication, or production refresh.
- Do not change or regenerate the frozen 50-game manifest.
- Do not launch 10-game, 50-game, or 500-game batches until the user-facing gates in this document are met.
- Do not introduce generic fallbacks, silently skip unsupported events, weaken sample thresholds, or suppress audit records to force completion.
- Preserve rejected-candidate and failure evidence; make sampling eligibility explicit and auditable.
- Do not confuse this project with the separate NFL player-props prediction model.

### Execution capture
The user explicitly emphasized that run history and evidence must be saved so the same probes do not need to be repeated. Every Colab execution should save:
- Git commit SHA and branch;
- exact source file hashes and loaded-module verification;
- frozen target and seed;
- configuration and runtime versions;
- input file sizes and SHA-256 hashes;
- output directory and timestamp;
- run status and failure stage;
- exception traceback;
- partial and final statlines;
- state trace;
- scrimmage, special-event, try, kickoff, turnover, and event-sample audits;
- index support counts and sampled source-row identifiers wherever possible;
- validation results and failed assertions.

A failure during bundle build is still a run and must be persisted. A failure during simulation must preserve partial outputs and last committed state/trace. Do not overwrite prior run folders.

## 4. Repository, branch, and execution environment

- GitHub repository: `ramosbry1398-sys/NFL_SIM_MODEL`
- Branch: `research/drivesim2-adapter-preflight-v1`
- Last verified simulator commit used by the latest completed run: `2655b87450b235fc8dcd94457add85852be28c1f`
- Notebook: https://colab.research.google.com/drive/1iToM_GVQJF-RdP-UgKFw8GwBHrg379Rx
- Colab secret: `GITHUB` (never print or expose its value)
- Drive mount: `/content/gdrive`
- Local downloaded module folder: `/content/drivesim2_connected`

### Current Drive paths
Research root:
`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research`

Frozen source archive:
`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/research_archive/2026-11-18_v1`

Raw PBP:
`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet`

Enriched scrimmage outcome pool:
`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/research_archive/2026-11-18_v1/scrimmage_pbp.parquet`

Player-game archive:
`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/research_archive/2026-11-18_v1/player_games_trimmed.parquet`

Position-week archive:
`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/research_archive/2026-11-18_v1/player_team_week_position.csv.gz`

Latest run:
`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/simulation_outputs/connected_game_v0_4_runs/20261121T175749Z_1795283869742449576_seed20261120`

### Dataset dimensions confirmed in latest run
- Raw PBP: `(603827, 372)`
- Enriched scrimmage PBP: `(429335, 57)`
- Player games: `(85404, 35)`
- Position-week: `(30431, 40)`

Do not substitute raw PBP for the enriched scrimmage pool. Raw PBP supplies full event sequencing and special-team transitions; the enriched pool supplies pass/run action and situation buckets plus outcome fields.

## 5. Frozen evaluation target set

Manifest path:
`drivesim2/target_games_50_manifest_v1.json`

Manifest name:
`drivesim2_historical_50_game_target_set_v1`

It is frozen and must not be regenerated or relabeled. It contains exactly 50 regular-season games selected from seasons 2022–2025:
- 2022: 13
- 2023: 13
- 2024: 12
- 2025: 12

Selection metadata:
- Sort by season, week, game date, game ID.
- Sample independently within each season using pandas `DataFrame.sample`.
- Random state: `20261118`.
- Final sort by season, week, game date, game ID.

Important: the manifest freezes the sample; it does not imply the events are complete or simulation-ready.

Current smoke-test target:
`['2025_11_DET_PHI', 2025, 11, '2025-11-16', 'PHI', 'DET']`
Home: PHI. Away: DET. Do not change this target for the current debugging sequence.

## 6. Current model architecture and data flow

### High-level design
- `EmpiricalGameContext` owns pregame historical context and decision indexes.
- `GameState` is a pure validated representation of current game state.
- `EmpiricalGameLoop` owns phase sequencing, state transition application, period advancement, and trace preservation.
- `EmpiricalPhaseResolver` routes scrimmage, try, and kickoff phases.
- `EmpiricalScrimmageResolver` samples pass/run outcomes and assigns offensive player statistics.
- `EmpiricalEventSampler` samples source rows for supported special event categories. Sampling a historical row is not itself rule execution.
- Dedicated transition indexes resolve turnovers, kickoffs, punts, and field goals.
- `empirical_game_factory.py` builds all pregame indexes and resolvers using strict target-week cutoffs.

### Key source files
- `drivesim2/drivesim2_empirical.py`
- `drivesim2/empirical_game_factory.py`
- `drivesim2/game_state.py`
- `drivesim2/event_transitions.py`
- `drivesim2/game_loop.py`
- `drivesim2/game_model_context.py`
- `drivesim2/empirical_scrimmage_resolver.py`
- `drivesim2/empirical_phase_resolver.py`
- `drivesim2/scrimmage_outcome_adapter.py`
- `drivesim2/try_decision_index.py`
- `drivesim2/try_outcome_adapter.py`
- `drivesim2/special_event_sampler.py`
- `drivesim2/turnover_transition_index.py`
- `drivesim2/kickoff_transition_index.py`
- `drivesim2/special_transition_index.py`
- `drivesim2/target_games_50_manifest_v1.json`
- `drivesim2/COLAB_RUN_CONNECTED_GAME.md`
- `drivesim2/STATIC_INTEGRATION_AUDIT_2026-11-20.md`

### Leakage policy
- Inputs and player profiles must be strictly pregame for the target season/week.
- Target-week target-game participation/outcomes cannot be used to create the target roster or player usage.
- Any roster source must have a defensible pregame timestamp/cutoff.
- Historical player/team assignment must be resolved as of the target cutoff.
- Preserve the frozen manifest and target identity.

## 7. Latest completed run — facts and interpretation

### Run identity
- Status: `completed`
- Stage: `complete`
- Commit: `2655b87450b235fc8dcd94457add85852be28c1f`
- Target: `2025_11_DET_PHI`
- Seed: `20261120`
- Final state:
  - home team PHI
  - away team DET
  - possession PHI
  - period 4
  - seconds remaining 0
  - home score 14
  - away score 34
  - down 2
  - distance 7
  - yardline_100 83
  - drive_id 25
  - plays_in_drive 1
  - game_over true

### Trace and audit counts
- Game trace: 140 rows.
- Scrimmage audit: 118 rows.
- Special-event audit: 8 rows.
- Try audit: 6 rows.
- Kickoff audit: 8 rows.
- Event sample audit: 22 rows.
- Scrimmage audit includes pass and run decisions; decision and outcome sample counts shown in the Colab output.
- Special-event samples included punts and field goals.
- Try samples shown were extra points.
- Kickoff samples used league-level recent pool with 1,195 historical rows.
- Rejected unsupported counts displayed as zero for the sampled events in this run.

### Reconciliations shown
Passing and receiving yards matched by team:
- DET: 231 passing yards = 231 receiving yards; 2 passing TD = 2 receiving TD.
- PHI: 153 passing yards = 153 receiving yards; 1 passing TD = 1 receiving TD.
All other teams in the printed aggregation showed zero for those metrics.

The code assertions for passing yards, receiving yards, passing TDs, receiving TDs, duplicate `simulation_id/team/player_id` rows, and one-team-per-player passed in this run.

### Critical interpretation
This is the first completed connected-game smoke run in this debugging sequence. It demonstrates that this particular seeded run reached a terminal regulation state without raising an exception. It does **not** demonstrate statistical accuracy, a valid score distribution, complete NFL rules, or readiness for batch evaluation.

### Immediate discovered defect: 573-player / 32-team statline output
The statline table contains 573 rows and includes players from all 32 teams, despite this being a PHI–DET game. Most are zero-volume rows. This is a confirmed output-scope defect.

Source diagnosis:
- `build_empirical_game_bundle_from_tables` calls `_make_profiles(player_games, ...)`.
- `_make_profiles` groups the full pregame player-game history by team and player.
- When `pregame_roster=None` (as in the current Colab cell), no roster restriction is applied.
- The resolver initializes a zero statline for every profile in `EmpiricalScrimmageResolver.__init__`.
- The builder later creates position usage only for PHI and DET, but does not filter `profiles` to those two teams.
- Thus the output statlines contain all historical team profiles.

Required fix:
1. In `build_empirical_game_bundle_from_tables`, after `_make_profiles`, filter profiles to the exact two game teams (home and away) regardless of whether a roster argument was supplied. Normalize team values consistently and validate that both teams have eligible profiles.
2. Do not use target-week or target-game outcomes to fill missing players.
3. Preserve all legitimate pregame-supported players for the two target teams unless a separate pregame roster source is proven safe.
4. Add regression tests asserting that profiles/statlines from a PHI–DET bundle contain no third-team players and that all emitted teams belong to the matchup.
5. Add a test for the case where one or both matchup teams have no eligible pregame profiles; fail clearly rather than silently creating an invalid roster.
6. Re-run the same target and seed after the fix. Confirm the statline row count and teams are restricted to PHI/DET.

Do not merely hide the extra rows in display code. Fix the profile universe at model construction.

### Other required audits of this run
- Reconcile final points with scoring events and player attribution. A score of 34–14 must be decomposed into passing/rushing/defensive/return touchdowns, extra/two-point tries, field goals, and safeties as applicable. The current statline output does not yet establish complete scoring reconciliation.
- Validate each touchdown and try sequence in the trace; ensure exactly one try after each eligible touchdown, and the correct kickoff after the try.
- Validate field-goal scoring and kicker attribution.
- Validate that punts and kickoffs set possession, field position, down, distance, and drive state correctly.
- Validate the last play and period-end sequence. The trace ends with a punt at 1 second and a period-end transition; final state retains down 2 and distance 7. Determine whether this is an acceptable terminal-state residue or evidence that a post-punt/new-drive state was incompletely initialized.
- Check whether `plays_in_drive=1` and `drive_id=25` are consistent with the last transition.
- The passing/receiving equality checks are necessary but insufficient. Add score reconciliation, rushing attribution, turnover attribution, player-team eligibility, and special-team/defensive stat checks.

## 8. Historical bugs and fixes already made

The following sequence is important context. Do not repeat old debugging probes or revert the fixes without evidence.

1. Kickoff role-mapping and unsupported filtering work:
   - `4533b5a08d292e1724a47293d2dc21393c73bd1d`
   - `d0734ff16d7a95f73be06903797beb6f4ac246ac`
2. Game-loop trace preservation:
   - `a7b589978a32707356c14f75a31fb8e9c0efe20e`
3. Run capture / pinned source work:
   - `6ab890afc0bc26296d55302426ca473db00d9c6e`
   - `f77fec65cfc77920e3a526332b468773ed514606`
4. Kickoff missing posteam must not be misclassified as onside recovery:
   - `0601d5af5ada465b6e7c574f6f6bfacc59cc706a`
5. Special-event team-role mapping and unsupported filtering:
   - `2fc8f7f7b2451f8cdf4a76e82bb97a1182d89c4f`
   - `4151977af0153b11c092a8ca0f6f4da0a828834d`
   - `ab73f0b138c32e023e39cf659d5e3aadfcd78f34`
   - `a54a185fdeba512ca19ac5c3e78b81f41003b99b`
6. Source play IDs restored to outcome pool:
   - `3c0bb2b51e4e49674dc84cf7db85a61e4c2d2070`
7. Turnover team-role mapping and unsupported filtering:
   - `ebee65d354f414c3cab65107c3ce58be9375247a`
   - `a6eb428c2b149a032117688fb20b34df76c38ada`
   - `3c6c05ddef0343c935e856ee03f54554b443be35`
8. Duplicate-aware source provenance restoration:
   - `bf1dde3551aa4a7631ccaaec30bfc16d5ff894d`
   - `23fe69ec55d71356c34582980a09359a68b53ca5`
   - `99af3c86472a06c29fc75a90359913118a85f8f4`
9. Persistent bundle-build failure capture:
   - `a6b46dfe9fa3c00e5079f37575a1397644153b9a`
10. Ignore raw duplicate-key groups absent from enriched pool:
   - `ad5bf7017d98b6db413f6ed1d8b7280e82078531`
11. Regression test for unrelated raw duplicate groups:
   - `25de588c97f785419dd057b2f1d0ca1f205256c4`
12. Fix source-occurrence merge KeyError:
   - `cd58a21a7742e60dedc86293a34aad8f1f02d8a7`
   - `2655b87450b235fc8dcd94457add85852be28c1f`
   - Latest run confirms module source verification and successful bundle/run on the latter commit.

### Source provenance restoration logic
In `_restore_rush_attempt_from_raw`:
- Missing `rush_attempt` and/or `play_id` columns are restored from raw PBP.
- Prefer preserved filtered raw index only when indexes are unique, enriched index is not a RangeIndex, labels exist in raw index, and shared keys match.
- Otherwise use shared natural keys and within-key occurrence counts.
- Conflicting raw keys absent from enriched data are ignored.
- A conflicting key represented only partially in enriched data fails closed.
- Both raw and target frames receive `_source_occurrence` before merge.
- Regression coverage includes complete duplicate mapping, preserved-index mapping, ambiguous partial groups, and unrelated conflicting raw keys.
- Keep fail-closed semantics; do not assign arbitrary play IDs.

## 9. Known simulator integration gaps — not resolved by the completed run

The existing `drivesim2/STATIC_INTEGRATION_AUDIT_2026-11-20.md` identified these major gaps. They remain open unless subsequent code/tests explicitly resolve them:

### P0 — rule/state correctness
- Free kick: phase is admitted by the game loop, but `EmpiricalPhaseResolver` has no free-kick resolver. Safety → free kick → possession chain is not implemented.
- Turnover return TD: currently unsupported/blocked in turnover transition handling.
- Kickoff and punt return TD: blocked in kickoff/special transition indexes.
- Penalties: no full shared-path penalty decision and enforcement layer for accept/decline/offset, replayed downs, automatic first downs, enforcement spot, and clock rules.
- Overtime: `GameState` restricts period to 1–4 and regulation ties raise; overtime state and rules are not implemented.
- Defensive/return scoring chain: scoring team, try, and ensuing kickoff need a dedicated validated path.

### P1 — transition and attribution correctness
- Punt/field-goal transition edge cases: blocked kicks, muffed punts, recoveries, same-team recoveries, ambiguous continuations, and unusual next-live-play relationships need source-level classification.
- Kickoff semantics: raw kickoff `posteam`, `defteam`, and `return_team` aliases are ambiguous. Do not assume their meaning without row-level validation.
- Special-team attribution: kicker, punter, returner, and defensive player statlines are incomplete.
- Current special event sampler samples historical rows; it does not implement NFL rules.
- Rejection handling currently uses `.audit.pop()` in special-event and kickoff sampling loops, which erases rejected draw audit entries. Replace with explicit supported-candidate sampling or preserve a separate rejected-candidate log. Do not hide rejection evidence.
- Turnover resolver retries may repeatedly sample unsupported candidates. Prefer filtering/indexing supported candidates before sampling, with auditable support counts.

### P2 — validation
- Existing component tests do not establish full-game validity.
- The 50-game manifest is a frozen test population, not proof of support.
- A full game must reconcile state, events, team score, player box score, and clock.
- No accuracy/holdout metrics have been established for this shared simulator path.

## 10. Historical event support context

Previously audited raw-PBP counts:
- Turnover rows: 8,102; paired 6,942; compound 18; return TD blocked 720; missing next live 103; unexpected next possession 319.
- Kickoff rows: 30,997; paired 30,886; return TD blocked 81; missing next live 30; invalid next spot 0.
- Punt rows: 25,542.
- Missed FG paired: 1,713.
- Made FG: 9,913.
- Punt/FG return TD blocked: 104.
- Unsupported continuations: 455.

These are historical source-row counts, not independent game counts. Recompute only when needed and retain the previous report for comparison.

## 11. Current Colab run cell and execution protocol

Canonical run-cell document:
`drivesim2/COLAB_RUN_CONNECTED_GAME.md`

The user was given a complete single-cell runner in chat on 2026-11-21. It:
- mounts Drive;
- fetches current branch head through the GitHub API using Colab secret `GITHUB`;
- downloads the module list and frozen manifest at the exact SHA;
- clears stale flat-module imports and loads the source snapshot;
- verifies imported module paths and SHA-256 hashes;
- loads the four source datasets;
- checks the 50-game manifest count and selects `2025_11_DET_PHI`;
- uses seed `20261120` and the current SimConfig;
- hashes input files;
- creates a unique output folder before bundle construction;
- persists run metadata and status;
- captures bundle-build or simulation failures and tracebacks;
- saves statlines, summaries, audits, sampled outcome rows, trace, and index audits.

### Important runner caveats to improve
- The cell writes the initial run metadata only after input hashing and metadata construction. An exception during file hashing/metadata creation can still occur before persistent run status exists. Move run-folder creation and a minimal status write earlier, then incrementally enrich metadata.
- The cell does not yet save a dedicated comprehensive validation JSON covering score/statline/roster/clock/possession invariants.
- It only displays passing/receiving reconciliation; extend it to save all validation outcomes and not rely on assertions that abort before all artifacts are written.
- It currently captures all 32-team player profiles due to the builder defect; fix model construction, not output formatting.
- It uses one fixed seed. For deterministic regression, retain it; for stochastic distribution tests, use a declared seed set and record every seed.
- It records module files in the manifest but should ensure every dependency imported transitively is included and verified. Avoid stale package submodule imports.

### Current configuration
```python
SimConfig(
    recent_weeks=8,
    recent_team_games=12,
    min_situation_plays=20,
    min_outcome_pool=20,
    min_player_outcomes=20,
    recency_decay=0.88,
    roster_lookback_weeks=10,
)
```
Factory call uses `min_event_sample=30` and `game_date="2025-11-16"`.

Do not change configuration or target while diagnosing the 573-player scope bug unless a test demonstrates a separate issue.

## 12. Required next decision path

### Step 1 — correct the player-profile universe
- Inspect `_make_profiles`, `build_empirical_game_bundle_from_tables`, and existing factory tests.
- Filter the final profile set to home and away teams in the factory, independent of optional roster presence.
- Ensure both matchup teams have eligible pregame player profiles and valid role candidates.
- Add regression tests for no third-team players, correct team membership, and empty/missing team profile failures.
- Run available tests locally if the tool/runtime permits; otherwise state that tests were authored but not executed.
- Inspect diff and commit on the research branch.
- Do not claim test pass without actual test output or CI.

### Step 2 — rerun exact same smoke test
- Keep target `2025_11_DET_PHI`.
- Keep seed `20261120` for reproducibility.
- Fetch latest branch head automatically.
- Verify only PHI/DET statline teams appear.
- Confirm roster row count is plausible and no player is assigned to both teams.
- Save all artifacts to a new run folder.

### Step 3 — add full-game invariants before broader simulation
At minimum validate:
- score decomposition by scoring event and scoring team;
- touchdown → exactly one valid try → kickoff/free kick chain;
- team passing yards = team receiving yards;
- passing TD = receiving TD;
- rushing attempts and rushing yards credited to eligible players;
- player team belongs to the matchup;
- no duplicate player-team statline;
- all player IDs and positions valid;
- possession and field position after punts, kickoffs, turnovers, field goals, and touchdowns;
- down/distance and drive counters after every play;
- no play begins with expired clock;
- clock is monotonic within periods and never crosses a period boundary incorrectly;
- period-end handling and terminal state are valid;
- all state score changes have a corresponding scoring event;
- player scoring stats reconcile to the game trace;
- all sampled events meet declared support thresholds.

Do not let an assertion prevent artifact persistence. Record each invariant as pass/fail with details, save the validation report, then set the run's validation status.

### Step 4 — complete unsupported rule paths
Prioritize P0 gaps:
1. Return TD scoring chain (defensive, kickoff, punt).
2. Free-kick sequence after safety.
3. Rule-aware penalty enforcement.
4. Overtime.
Then P1 special-team edge cases and player attribution.

For every path: source semantic audit → support eligibility → rule implementation → unit/regression tests → integration test → frozen-game test. Never jump from row availability directly to event execution.

### Step 5 — one-game validity, then frozen 50-game preflight
- Repeat smoke tests across selected targets only after current game invariants pass.
- Run source support preflight across the frozen manifest.
- Determine which games are fully supportable and why unsupported events remain blocked.
- Do not silently drop difficult games; report coverage and explicit exclusion reasons.
- Only after all P0 correctness gaps are implemented or formally scoped out should a small multi-seed/multi-game research batch be considered.
- Do not run 10/50/500 simulation batches without the user explicitly authorizing the next scale-up gate.

## 13. Test and CI reporting policy

- Previous repository history had an older commit `4ab7e94...` with 281 tests passing. This does not apply to the current branch head.
- For commits `25de588...` and `2655b874...`, GitHub status/workflow queries returned no CI statuses or workflow runs.
- No local pytest execution was established for the latest source-occurrence fix.
- Therefore, do not describe the latest regression test as independently passing.
- Inspect test files and add focused regression tests; execute only where the available environment supports it.
- Report separately: tests added, tests executed, tests passed, tests skipped/not run, CI status.

## 14. Separate NFL props-model context — do not conflate

The user has a separate NFL player-props prediction project. Its dataset and model benchmark decisions are unrelated to DriveSim 2. Do not import its model or architecture into DriveSim 2 without an explicit request.

Separate props project context:
- Colab research dataset: `df_model.csv.gz`, shape 22,702 × 123, seasons 2022–2026.
- Baseline predictions: 73,188 rows.
- Benchmarks previously selected: Passing ExtraTrees FULL; Rushing ExtraTrees FULL; Receiving Ridge FULL; Receptions ExtraTrees FULL.
- No experimental feature/calibration adjustment approved for production.
- Production DB access was read-only.
This is background only and is not part of the current DriveSim 2 task.

## 15. Conversation continuity checklist

At the start of a new chat:
1. Read this handoff.
2. Inspect current branch head and confirm whether it differs from `2655b87450b235fc8dcd94457add85852be28c1f` or the handoff-document commit.
3. Inspect the current run cell, factory, profile builder, resolver, game loop, tests, and static integration audit.
4. Pick up at **Step 1: filter player profiles to the two matchup teams and add regression tests** unless the branch already contains a verified fix.
5. Do not ask the user to repeat their goals, rules, or the current run output.
6. Continue autonomous code audit/fix/test work, preserving all research-only boundaries.
7. When the user posts another Colab output, inspect it automatically and update this record.

---

## 16. Exact latest run result in one line

**The first connected DET–PHI smoke run completed on commit `2655b87450b235fc8dcd94457add85852be28c1f` with a 140-row trace and final score PHI 14–DET 34, but the 573-row/32-team statline output proves the player-profile universe is not restricted to the matchup; fix that in the factory before treating the run as a valid game simulation or expanding evaluation.**
