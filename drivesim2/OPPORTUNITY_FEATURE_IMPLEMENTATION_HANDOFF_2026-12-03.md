# DriveSim 2 opportunity-first implementation handoff — 2026-12-03

## Scope

This work remains inside DriveSim 2's empirical player-allocation and game-simulation architecture. It does not create a separate NFL betting model, reuse DriveSim 1, change the frozen 50-game manifest, touch production databases, or deploy anything.

## Research branch

`research/drivesim2-adapter-preflight-v1`

The opportunity-first work is committed on this branch. Relevant commits in chronological order:

- `d3e0f524ea98fe854fd9861305df49a7d3943b33` — initial recency-weighted snap-share and team opportunity-share features.
- `2c58f30a33d5e6f293aa3acb88dc32fb21d1fa1d` — kickoff unsupported-transition audit correction.
- `481cf53662c2065fdbf254495c29537e6e978c23` — transition resolver test doubles aligned to the supports protocol.
- `5cc006d3278eeb0f94906da9f8e4050a9b4c9df6` — factory test fixture updated to supply both matchup teams.
- `58130d9110adfd56b25a58869bd36a91124b17b5` — apply snap-share adjustment to hierarchical within-position allocation.
- `9c8e4acc826f35fb941c27ac2fd7564c35e54e8d` — opportunity feature regression tests.
- `d78b787b62f4e1973cf25f477e6509dacef3c2e3` — correct same-team kickoff recovery status precedence and factory test roster.
- `a2dbd68405ffde8eeb4590affce2342edc9138b1` — latest code/test fix commit before CI evidence workflow enhancement.
- `6a2fa7ce5e79d9d62d9cf9a7fdec3d2ec5966f50` — persist CI environment, archive profile, JUnit XML, and pytest log as 90-day workflow artifact.

## Implemented

1. Recency-weighted offensive snap share from pregame player-game history. The profile calculation accepts source percentages encoded as either 0–1 or 0–100 and clips the normalized result to [0, 1].
2. Pregame team opportunity shares for passing involvement, rushing involvement, and targets.
3. Player allocation retains historical role volume as the primary signal and adjusts it by the square root of snap share:
   `allocation_weight = role_usage * sqrt(snap_share)`.
4. The adjusted weight is now used both in flat player selection and in hierarchical within-position selection. This is important: applying it only to the flat allocator would silently bypass the adjustment whenever position priors are available.
5. Missing snap-share history falls back to the prior role-usage behavior.
6. Receiver efficiency shrinkage remains unchanged. Air yards, first-read targets, and routes are not added because the committed DriveSim 2 input tables have not yet been shown to support those fields reliably.

## Test fixes and coverage

The previous research workflow reported 284 passed and 8 failed. Failures included transition test doubles that did not implement the supports protocol, a missing turnover-index error being delayed until repeated rejected samples, a kickoff same-team recovery audit inconsistency, and an incomplete mock matchup roster.

The research branch now:
- Fails immediately and explicitly when a turnover is sampled without a turnover transition index.
- Uses optional `supports` methods compatibly with lightweight test doubles while production indexes retain their explicit support checks.
- Counts only supported kickoff continuations as paired.
- Supplies both teams in the factory integration fixture.
- Tests team opportunity-share sums, snap-share normalization/missing-data behavior, and the snap-share effect inside hierarchical position allocation.

## Validation status

**GitHub Actions research suite passed:** 302 passed in 24.90 seconds on commit `6a2fa7ce5e79d9d62d9cf9a7fdec3d2ec5966f50`. The committed research archive profiling step also passed.

**Connected-core gate passed:** commit `a2dbd68405ffde8eeb4590affce2342edc9138b1`. The only subsequent commit before the passing research run changed the CI workflow to save test evidence; it did not change simulator source or tests.

Durable evidence artifact (90-day retention):
- Run: https://github.com/ramosbry1398-sys/NFL_SIM_MODEL/actions/runs/47159034828
- Artifact: https://github.com/ramosbry1398-sys/NFL_SIM_MODEL/actions/runs/47159034828/artifacts/15752941598
- Contents: CI commit/Python/dependency record, archive-profile log, pytest console log, and JUnit XML.
- Artifact SHA-256: `19be60ed78eb653ee37eb42e4690a97a383d2357d207a2407392c4f81f9f9260`

The research workflow now saves these files on future runs as well.

## Not run from this environment

The full historical DET–PHI simulation and multi-seed 50-game manifest evaluation require the user's Colab-mounted raw PBP, enriched scrimmage PBP, player-game archive, and position-week data. Those files/runtime are not available through GitHub Actions in this workspace. No claim is made that those data-dependent simulations have run or that model quality improved.

## Return checklist

1. In Colab, sync exact research branch commit `6a2fa7ce5e79d9d62d9cf9a7fdec3d2ec5966f50` and verify the source SHA.
3. Run the frozen `2025_11_DET_PHI` target with seed `20261120` for deterministic before/after comparison, then a predeclared multi-seed batch.
4. Save inputs, commit SHA, configuration, seeds, profile/share diagnostics, statlines, traces, source audits, exceptions, and output hashes in a new run directory. Do not overwrite the prior run.
5. Evaluate player-level opportunity distributions and team-level totals separately. Do not promote based on arithmetic reconciliation alone.
6. Only after these pass, research air yards/first-read/routes and defensive matchup adjustments from verified archived columns.

## Safety boundaries

Research branch only. No main-branch changes, production migrations, deployment, manifest changes, threshold relaxation, synthetic fallback outcomes, or unapproved large batches.
