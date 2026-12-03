# RotoBot 2026 stat predictability chart — research use

Source: user-provided image, “Which NFL betting stats actually matter?”, branded RotoBot AI, 2026 season. The complete structured transcription is in `rotobot_2026_stat_predictability_chart.json`.

## How to interpret the two values

- `predicts`: chart's Weeks 1–6 to Weeks 7–12 predictive relationship.
- `steady`: chart's week-to-week repeatability.
- Both are chart-reported relationship scores on a 0-to-1 scale, with 1 described as perfect and 0 as no link.
- The x-axis position is “predicts less” to “predicts more”; y-axis is “random week to week” to “steady week to week”.

The chart reports sample counts of 27 QBs, 37 RBs, 117 WRs/TEs, and 32 defenses. It says blitz rate and play-action rate are scored by strength either way, and that plotted positions are approximate while numeric values are exact.

## Integration policy for DriveSim 2

This is external-model evidence, not ground truth, and it is not a set of ready-made model coefficients.

1. Preserve the chart's exact values and labels without silently changing definitions.
2. Treat `predicts` as a candidate prior for feature usefulness / temporal transfer, not as a direct multiplier on player yards, attempts, snaps, or scoring.
3. Treat `steady` as a candidate prior for week-to-week reliability / shrinkage, not as a direct multiplier on simulated outcomes.
4. Use the category field to scope candidates: QB, RB, WR/TE, defense/scheme, or any-prop.
5. Evaluate candidate transformations only with leakage-safe, expanding walk-forward tests on DriveSim 2 source archives. Compare against the current baseline and ablate each feature group.
6. Check feature definitions, sample size, role/position coverage, season effects, and whether the target is a team tendency, player usage, or realized production before adopting a feature.
7. Do not assume that “predicts more” means causal impact. Blitz rate and play-action rate may have strength in either direction; encode directional/absolute-strength semantics only after inspecting the source definition.
8. Do not import RotoBot's reported correlations as calibrated probabilities or as validation metrics for our simulator.

## Suggested research groups

- High predictability and high stability: target share, air yards per game, RB snap share, first-read targets, season average, rush share, last-three-games, yards per route run, blitz rate, average depth of target, play-action rate.
- Lower persistence / exploratory: catch rate, pass attempts, YAC per catch, yards after contact, pressure rate, pass yards allowed, last-game form, touchdowns, completion percentage, yards per carry, 10+ yard run rate, yards per carry allowed, hit rate vs line.

These group labels are descriptive of the chart's coordinates only. They are not adoption decisions. The numerical source of record remains the JSON transcription.

## Provenance

Original uploaded image filename: `8A246B15-89BB-49E5-9857-7AAF493AC124.jpeg`.
