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
7. Distinguish pass attempts from receiver targets. A pass attempt with no
   identifiable receiver (for example, a throwaway) counts for the QB but does
   not create a receiver target. Completed passes must have a receiver ID and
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
- Pass outcomes require an actual pass-attempt or sack event. Target attribution
  requires a non-null receiver ID; completed passes without receiver identity or
  dedicated receiving yards are excluded.
- Run outcomes require a non-null rusher ID and dedicated rushing yards.
- If an explicit `no_play` field exists, no-play rows are excluded. A generic
  penalty flag is not used to discard all penalty-marked plays because accepted
  penalties can accompany valid credited statistics; the compact 57-column
  archive does not include the full raw penalty/no-play field set.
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

## Deliberate v0.1 simplifications

- Team play volume is sampled from historical game-level scrimmage play counts.
- Down/distance/field state is tracked approximately to condition subsequent
  play calls; turnovers, touchdowns, and failed fourth downs reset the
  simplified team-side drive state.
- The two teams' drives are simulated independently. There is no coupled
  score/clock game script yet.
- Special teams, PAT/two-point attempts, penalty enforcement, and defensive
  return statlines are outside this first statline core.
- This is a statline simulation layer, not a claim of complete game replay.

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
- `test_drivesim2_empirical.py`: deterministic and coherence tests
- `profile_research_archive.py`: archive schema profiler
- `COLAB_RUN_EMPIRICAL_CORE.md`: one-cell Colab smoke-test instructions

All work is on `research/drivesim2-adapter-preflight-v1`. Canonical `main`,
production data, and deployments are untouched.
