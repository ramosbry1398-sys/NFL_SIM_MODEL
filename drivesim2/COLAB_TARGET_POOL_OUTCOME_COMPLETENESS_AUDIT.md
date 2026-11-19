# Colab — frozen 50-game target-pool outcome completeness audit

This audit uses the exact frozen target set in `target_games_50_manifest_v1.json`. It does not resample or regenerate games. For every target game, both teams, and all eight special-event classes, it:

- applies the strict pregame cutoff and conservatively excludes every same-date game;
- uses the same eight-distinct-week window, minimum pool size 30, event masks, weak non-null filter, and backoff order as `EmpiricalEventSampler`;
- reports raw rows and truly usable rows separately for each of the four tiers;
- evaluates required execution-outcome fields, including validated kickoff aliases;
- marks penalties as blocked pending the rule-aware accept/decline/offsetting decision layer.

It reads the already-mounted Drive PBP Parquet and the saved GitHub manifest/module. It does not write files, sample outcomes, execute the engine, or run simulations.

## Run this single cell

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

# Load the sampler dependency and audit module directly from the research branch.
sampler_source = github_text("drivesim2/special_event_sampler.py")
sampler_module = types.ModuleType("special_event_sampler")
exec(compile(sampler_source, "special_event_sampler.py", "exec"),
     sampler_module.__dict__)
sys.modules["special_event_sampler"] = sampler_module

audit_source = github_text("drivesim2/target_pool_outcome_audit.py")
audit_module = types.ModuleType("target_pool_outcome_audit")
exec(compile(audit_source, "target_pool_outcome_audit.py", "exec"),
     audit_module.__dict__)

# Load the frozen target manifest. Its game IDs are not regenerated here.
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

# Reuse the loaded raw PBP dataframe when present; otherwise read the known Drive path.
raw_pbp = globals().get("pbp")
if not isinstance(raw_pbp, pd.DataFrame) or raw_pbp.shape[1] < 300:
    raw_pbp = pd.read_parquet(
        "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet"
    )
if raw_pbp.shape[1] < 300:
    raise RuntimeError(f"Expected full raw PBP schema; got {raw_pbp.shape}")

report = audit_module.audit_target_pool_outcomes(
    raw_pbp=raw_pbp,
    target_games=target_games,
    recent_weeks=8,
    min_sample=30,
)

summary = (
    report.groupby(["event", "execution_gate"], dropna=False)
    .size().unstack(fill_value=0)
)
tier_summary = (
    report.groupby(["event", "selected_source"], dropna=False)
    .size().unstack(fill_value=0)
)
event_quality = report.groupby("event").agg(
    team_game_checks=("game_id", "size"),
    supported_by_row_count=("selected_source", lambda s: int(s.notna().sum())),
    selected_tier_complete=("selected_tier_field_complete", "sum"),
    min_selected_tier_usable=("selected_tier_usable", "min"),
    max_selected_tier_usable=("selected_tier_usable", "max"),
)

failures = report.loc[
    (~report["selected_tier_field_complete"])
    | report["execution_gate"].ne("field_complete"),
    [
        "game_id", "season", "week", "team_role", "team", "event",
        "selected_source", "tier_counts", "tier_usable_counts",
        "selected_tier_usable", "missing_required_columns",
        "resolved_aliases", "required_field_profile", "execution_gate",
    ],
]

print("FROZEN MANIFEST:", manifest["manifest_name"])
print("TARGET GAMES:", len(target_games))
print("TARGET SEASON COUNTS:", actual_counts)
print("RAW PBP SHAPE:", raw_pbp.shape)
print("TEAM-EVENT CHECKS:", len(report), "(expected 800)")
print("\nEVENT QUALITY:")
print(event_quality.to_string())
print("\nSELECTED BACKOFF SOURCE COUNTS:")
print(tier_summary.to_string())
print("\nEXECUTION GATE COUNTS:")
print(summary.to_string())
print("\nBLOCKED / INCOMPLETE CASES:", len(failures))
print(failures.to_json(orient="records", indent=2, default_handler=str))
```

## Interpretation

- `selected_source` is chosen using the existing sampler's event-row counts. It is not silently changed when outcome completeness is lower.
- `tier_usable_counts` gives the complete-row count in every tier. If the selected tier has fewer than 30 complete rows, that target-team-event is not safe for empirical execution under the current minimum.
- Kickoff uses raw nflverse aliases `return_yards` and `touchback` for the absent sampler names `kickoff_return_yards` and `kickoff_touchback`. The report makes this mapping explicit.
- Punt, kickoff, interception, and fumble-return touchdown/state flags are included in the required execution fields. Player IDs are not required for kickoff return attribution.
- Penalties remain blocked even with complete historical fields: historical PBP records the enforcement decision actually chosen, not counterfactual alternatives. A separate rule-aware decision layer is required.
- Passing this data audit is not by itself approval to execute event paths. Field semantics, special-teams state transitions, return placement, scoring, and legal penalty enforcement still need independent tests.

Return the output unchanged. Do not start simulations.
