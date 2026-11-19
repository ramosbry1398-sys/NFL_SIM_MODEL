# Colab — frozen target-pool event semantic and distribution audit

Date: 2026-11-18  
Branch: research/drivesim2-adapter-preflight-v1

This is the next research-only audit after the selected-pool completeness audit. It reuses the exact frozen 50-game manifest and the already-mounted raw PBP Parquet. It does not regenerate targets, download data, write data files, sample outcomes, execute the simulator, or run simulations.

For every target game, both teams, and all eight event classes, it:
- applies the same strict pregame cutoff, including exclusion of all same-date rows;
- applies the sampler's existing weak non-null filter and team-recent / team-full / league-recent / league-full backoff order;
- records the selected source and selected-pool size for each target-team-event check;
- profiles distributions from the deduplicated union of historical rows that appear in selected pools;
- reports categorical counts, numeric quantiles/ranges, missingness, non-integer numeric values, and non-binary values in fields treated as flags;
- reports observed fumble recovery-team relationships and kickoff source aliases without asserting their meanings;
- adds row-level co-occurrence diagnostics: return-yard sign/range versus touchdown flags, kickoff touchback/return flag combinations, punt fair-catch/return combinations, fumble recovery-yards versus return-yards comparisons, penalty first-down flag cross-tabs, and field-goal probability-bin outcomes;
- keeps every event execution gate blocked pending separate state-transition/rules validation. Penalties remain blocked on the rule-decision layer.

## Run this single Colab cell

```python
import base64
import json
import sys
import types
import pandas as pd
import requests
from google.colab import userdata

REPO = "ramosbry1398-sys/NFL_SIM_MODEL"
BRANCH = "research/drivesim2-adapter-preflight-v1"
API = f"https://api.github.com/repos/{REPO}/contents/"
token = userdata.get("GITHUB")
if not token:
    raise RuntimeError("Colab secret GITHUB is unavailable; token value was not printed.")
headers = {
    "Authorization": f"Bearer {token}",
    "Accept": "application/vnd.github+json",
}

def github_text(path):
    response = requests.get(
        API + path, params={"ref": BRANCH}, headers=headers, timeout=30
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("encoding") != "base64":
        raise RuntimeError(f"Unexpected GitHub encoding for {path}")
    return base64.b64decode(payload["content"]).decode("utf-8")

# Import the exact research-branch event definitions used by the sampler.
sampler_module = types.ModuleType("special_event_sampler")
sampler_source = github_text("drivesim2/special_event_sampler.py")
exec(compile(sampler_source, "special_event_sampler.py", "exec"),
     sampler_module.__dict__)
sys.modules["special_event_sampler"] = sampler_module

audit_module = types.ModuleType("event_semantic_distribution_audit")
audit_source = github_text("drivesim2/event_semantic_distribution_audit.py")
exec(compile(audit_source, "event_semantic_distribution_audit.py", "exec"),
     audit_module.__dict__)

# Load the immutable frozen target set; do not resample.
manifest = json.loads(github_text("drivesim2/target_games_50_manifest_v1.json"))
if manifest["validation"]["actual_game_count"] != 50:
    raise RuntimeError("Frozen manifest does not validate to exactly 50 games.")
target_games = pd.DataFrame(
    manifest["games"],
    columns=["game_id", "season", "week", "game_date", "home_team", "away_team"],
)
if target_games["game_id"].nunique() != 50:
    raise RuntimeError("Frozen target manifest contains duplicate game IDs.")
expected_counts = {2022: 13, 2023: 13, 2024: 12, 2025: 12}
actual_counts = target_games.groupby("season").size().to_dict()
if actual_counts != expected_counts:
    raise RuntimeError(f"Unexpected frozen season counts: {actual_counts}")

# Reuse the current raw dataframe, or read the already-mounted Drive archive.
raw_pbp = globals().get("pbp")
if not isinstance(raw_pbp, pd.DataFrame) or raw_pbp.shape[1] < 300:
    raw_pbp = pd.read_parquet(
        "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet"
    )
if raw_pbp.shape[1] < 300:
    raise RuntimeError(f"Expected full raw PBP schema; got {raw_pbp.shape}")

report = audit_module.audit_selected_event_distributions(
    raw_pbp=raw_pbp,
    target_games=target_games,
    recent_weeks=8,
    min_sample=30,
)

checks = pd.DataFrame(report["target_checks"])
incomplete = checks.loc[
    checks["selected_source"].notna()
    & checks["missing_required_fields"].map(bool)
]
unsupported = checks.loc[checks["selected_source"].isna()]

print("FROZEN MANIFEST:", manifest["manifest_name"])
print("TARGET GAMES:", report["target_games"])
print("TARGET SEASON COUNTS:", actual_counts)
print("RAW PBP SHAPE:", raw_pbp.shape)
print("TARGET-TEAM-EVENT CHECKS:", report["target_team_event_checks"])
print("CHECKS WITH NO SUPPORTED BACKOFF TIER:", len(unsupported))
print("SELECTED POOLS MISSING REQUIRED FIELDS:", len(incomplete))
print("\nSELECTED POOL SUMMARY:")
print(json.dumps(report["event_check_summary"], indent=2, default=str))
print("\nEVENT FIELD DISTRIBUTIONS AND STRUCTURAL CHECKS:")
print(json.dumps(report["event_distributions"], indent=2, default=str))
if len(incomplete):
    print("\nINCOMPLETE SELECTED POOLS (first 50):")
    print(incomplete.head(50).to_json(orient="records", indent=2, default_handler=str))
if len(unsupported):
    print("\nUNSUPPORTED TARGET-TEAM-EVENT CHECKS (first 50):")
    print(unsupported.head(50).to_json(orient="records", indent=2, default_handler=str))
print("\nAUDIT LIMITATION:", report["global_note"])
```

## Interpretation rules

- Distribution summaries describe the deduplicated union of source rows that appeared in at least one selected target pool. They are not independent samples and should not be interpreted as forecast calibration.
- Numeric summaries and categorical counts describe observed values only. Unusual values are diagnostic flags for review, not automatic proof of invalid data.
- Non-binary flag values identifies values outside 0/1 for columns provisionally treated as flags. Any such values require field-level investigation.
- Fumble recovery-team relationships are reported relative to posteam and defteam; the audit deliberately does not declare one field semantically correct.
- Kickoff alias reporting confirms which raw source columns are used, not that the aliases are semantically interchangeable in every context.
- A field distribution passing these checks does not validate yardline placement, possession transfer, clock treatment, points awarded, or legal event execution.
- The audit intentionally leaves all eight event execution gates blocked. Penalty accept/decline/offsetting and enforcement logic remains a separate rules problem.

Return the printed output unchanged. Do not start simulations.


## Added row-relationship diagnostics

The current audit module also returns `row_relationship_checks` per event:
- Field goals: descriptive made/blocked/missed counts by `fg_prob` bins. This does not establish that `fg_prob` is calibrated or should drive the result.
- Punts and kickoffs: return-yard sign/range and touchdown co-occurrences; kickoff touchback/return flags; punt fair-catch/return flags.
- Fumbles: side-by-side equality/difference counts for `fumble_recovery_1_yards` and `return_yards`. These fields must not be conflated without source-definition validation.
- Penalties: cross-tabulation of `first_down_penalty` and `first_down`; neither flag is assumed to substitute for the other.
- Interceptions: return-team versus defensive-team label relationships.
- PATs and two-point attempts: explicit result category counts.

All are diagnostic co-occurrences, not inferred NFL rules or execution approvals. The cell above is unchanged; rerun it to include these additional report fields.
