# DriveSim 2 handoff — 2026-12-04

## Current repository state

- Repository: `ramosbry1398-sys/NFL_SIM_MODEL`
- Research branch: `research/drivesim2-adapter-preflight-v1`
- Keep DriveSim 2 separate from the NFL props model and DriveSim 1/legacy engine.
- Latest validated code commit: `7274cbe2c40b901b0eefd8d4444afbf7682eb244`.
- Connected-core gate: PASS (run `47446829194`).
- Full research suite: **355 passed, 0 failed, 0 skipped** (run `47446829265`, 38.78 seconds).
- CI artifact: `15899688315`; SHA-256 `65b10a385a6a3e3acc0724787ca5a7463b4aaca596d2f3f14c31bf38b46ddc75`.
- A subsequent documentation commit also reran the suite successfully: run `47447010501`, **355 passed**; artifact `15901470694`, SHA-256 `0b4f5f9f9cc96c1b7dd5d0594ed28d15c6bfe4fe97669a3b758267820e408b07`.
- Documentation-only commits after the validated code do not alter the simulator implementation. Latest readiness audit header points to the 355-test code validation.

## Work completed on the research branch

1. Cleaned the scripted safety → free kick → next scrimmage test; no unreachable duplicate branch remains.
2. Verified matchup profile restriction: only home/away teams survive; missing eligible team profiles fail closed; traded players use the latest pregame team; tied latest team assignments fail closed.
3. Added a read-only raw-PBP special-transition reconciliation helper and synthetic tests. It reports archive-wide and regular-season structured flag counts separately and exports row-level next-live-play context.
4. Added a single Colab cell that hashes the canonical raw PBP and exact helper source, then saves a timestamped JSON summary and compressed CSV to Drive.
5. Tightened empirical kickoff support: the structured `own_kickoff_recovery` column is required; own recoveries are blocked even when kickoff `posteam` is missing; same-team continuations and missing/invalid flag values are blocked.
6. Added an explicit test that the empirical phase resolver rejects free kicks until a validated empirical free-kick sampler exists.
7. CI currently covers the complete discovered research test suite plus the connected-core gate.

## Run these Colab checks when back at the Drive runtime

**First: source reconciliation (read-only).**

Open `COLAB_SPECIAL_TRANSITION_RECONCILIATION.md` and run its single cell. It reads:

`/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet`

It saves `reconciliation_summary.json` and `special_transition_rows.csv.gz` under:

`simulation_outputs/source_transition_audits/<timestamp_run_id>/`

Use that output to reconcile the previous raw inventory versus targeted audit differences:
- Own kickoff recoveries: 83 versus 80.
- Return touchdowns: 974 versus 943.

Review recovery/return flags, scoring and recovery teams/players, next-live possession/spot/down/distance, penalties, and overtime kicking-play cases. Text descriptions are not authoritative event classifications.

**Second: one connected empirical smoke test.**

Open `COLAB_RUN_CONNECTED_GAME.md` and run the single-game cell for the frozen target `2025_11_DET_PHI`, seed `20261120`. It fetches the research branch code, records exact commit/module/input hashes, and saves complete or fail-closed partial outputs. Inspect the trace, state invariants, statline reconciliation, and source audits.

Do not start the frozen 50-game multi-seed evaluation until the source reconciliation and single-game preflight have been reviewed and the user authorizes that batch.

## Still not implemented or empirically validated

- Empirical safety free-kick sampling and outcomes.
- Kickoff, punt, and blocked-field-goal return touchdowns, including returner attribution and next-possession/try handling.
- Full punt muff/recovery and blocked kick classification outside the narrowly supported punt recovery case.
- Full penalty enforcement: accepted/declined/offsetting, no-play, replay down, automatic first down, penalty team and spot.
- Overtime kicking-play opportunity tracking distinct from offensive possession completion.
- Kicker, punter, and returner statline accumulation and full box-score reconciliation.
- Historical full-game empirical execution and predeclared multi-seed validation over the frozen manifest.

The shared game-loop contracts for some of these paths are scripted and tested, but that does not enable empirical sampling. Keep unsupported empirical paths fail-closed. Do not claim full-game readiness based on CI count alone.

## Scope guardrails

- No main-branch change, production DB write, publish/deploy, manifest modification, threshold relaxation, or large-batch simulation.
- No source archives were changed by repository-side work.
- Preserve all Colab outputs, hashes, traces, audits, and exceptions.
