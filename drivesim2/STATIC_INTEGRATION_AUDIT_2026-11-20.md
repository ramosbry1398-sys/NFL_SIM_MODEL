# DriveSim 2 — Static Integration Audit

Date: 2026-11-20  
Branch: research/drivesim2-adapter-preflight-v1  
Scope: shared phase-aware empirical simulator, current transition indexes, and audit tooling. Research-only. No canonical engine, production, or frozen manifest changes.

## Executive result

The shared simulator is not yet end-to-end complete. The immediate kickoff failure is a real unclassified continuation case, but it is only one item in a larger list of missing or deliberately blocked NFL event paths. The existing tests validate component contracts; they do not yet demonstrate a complete historical game across all scoring and possession branches.

## Confirmed static findings

| Priority | Area | Finding | Consequence | Required work |
|---|---|---|---|---|
| P0 | Kickoff continuation | KickoffTransitionIndex pairs each sampled kickoff to the next live pass/run, then requires next offense to be the opponent of kickoff row posteam. Same-team continuations are counted as unexpected but still stored as paired; resolve rejects them. | Onside recoveries, ambiguous labels, or a bad sequence pairing can fail at kickoff. | Use the new mismatch diagnostics to inspect exact source row. Audit kickoff source semantics and special cases before deciding whether same-team continuation is legal. |
| P0 | Free kick | Game loop explicitly admits free_kick phase, and EventResolution permits it, but EmpiricalPhaseResolver has no free_kick branch and ends with no validated resolver. | A safety cannot complete its required free-kick sequence. | Build and audit a dedicated free-kick outcome/continuation index; test safety → free kick → next possession, including return TD and period expiry. |
| P0 | Turnover return TD | TurnoverTransitionIndex marks every return_touchdown as unsupported. | Defensive interception/fumble return TD cannot complete try and kickoff chain. | Resolve scoring team from verified td_team/return-team evidence, then model try and kickoff chain. |
| P0 | Kick/punt return TD | KickoffTransitionIndex and SpecialTransitionIndex block return TDs. | Kickoff/punt return TDs cannot complete scoring sequence. | Separate return-TD transition path; validate scorer, try, and ensuing kickoff from source rows. |
| P0 | Penalties | Penalty appears in game-loop event set and EventResolution requires explicit next_down/next_distance, but EmpiricalScrimmageResolver only supports pass/run/punt/FG decisions. No penalty resolver is wired into the shared path. | Penalty decisions, enforcement, replayed downs, offsets, declined penalties, and automatic first downs are not executable. | Keep blocked until a rule-aware penalty decision/enforcement layer is implemented and tested. |
| P0 | Overtime | GameState restricts period to 1–4; EmpiricalGameLoop raises when regulation ends tied. | Tied regulation games cannot complete. | Add explicit overtime state/rules and empirical opening/possession logic, or explicitly exclude tied targets from a declared scope. |
| P1 | Field goals / punts | SpecialTransitionIndex uses next live scrimmage pairing and blocks return TD/unsupported continuations; it has limited same-team recovery handling. | Blocked kicks, muffed punts, recoveries, and ambiguous transitions may fail. | Audit every transition class against actual source event/next-play relationships and add dedicated paths. |
| P1 | Kickoff semantics | Kickoff audit explicitly reports posteam/defteam/return_team aliases without assigning their meaning. The transition index still keys unexpected-possession diagnostics against kickoff posteam. | A sampled kickoff can select a row whose team labels do not represent the kicking team as assumed. | Compare row-level team fields, descriptions, next offense, and kickoff context before defining a canonical mapping. |
| P1 | Special-team attribution | Current offensive statline builder initializes offensive profiles; kicker, punter, returner, and defensive player statlines are not comprehensively attributed. | Box scores are incomplete even if game state advances. | Expand player-level event attribution and reconcile against official source fields. |
| P1 | Event sampling vs event execution | SpecialEventSampler samples intact source rows; its module documentation explicitly says it does not execute NFL rules. | A supported sample pool does not prove a valid state transition. | Maintain separate data support, semantic validation, and state-transition gates. |
| P1 | End-of-period event ordering | GameLoop defers period_end after a resolved event and handles pending kickoff/free_kick phase; tests cover kickoff and touchdown ordering, but there is no corresponding free-kick integration test. | The free-kick path is unverified at quarter/half boundaries. | Add period-boundary tests after free-kick resolver exists. |
| P2 | Full-game validation | Existing connected smoke test aborts on the first unsupported transition; previous output has partial player statlines and empty later-phase audits. | No distributional or full-game validation can be inferred from partial runs. | First pass deterministic component tests and historical preflight; then repeat one-game smoke test. |

## Immediate kickoff diagnosis

The latest Colab run shows:
- PHI passing yards and receiving yards reconcile at 21.
- One passing TD and one receiving TD reconcile.
- One extra point was sampled.
- The following kickoff failed because the paired next live offense was not the opponent of the sampled kickoff row's posteam.

This does not yet prove an onside kick. The next run should use the newly committed kickoff diagnostics to identify the source game, kickoff play, next live play, and kickoff posteam/defteam/return_team values. Do not weaken the possession check until that row is understood.

## Existing audit tooling and limitations

The repository already contains separate tools for:
- whole-archive event schema/outcome coverage;
- target-team selected-pool field completeness;
- selected-pool semantic distributions and co-occurrence;
- target-game anomaly extraction;
- kickoff source-label/next-live-play diagnostics;
- turnover recovery and next-live-play diagnostics.

The new master preflight document orchestrates these existing audits against the frozen 50-game manifest in one Colab pass. It does not run simulations or authorize event execution.

## Gate policy

Do not start a multi-game simulation batch. Do not change the canonical engine, main branch, production data, or frozen target manifest. Keep all event types blocked until source semantics and transition rules are validated. A complete one-game smoke test is necessary but not sufficient for model-quality approval.
