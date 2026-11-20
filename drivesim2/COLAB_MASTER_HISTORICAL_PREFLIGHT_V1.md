# DriveSim 2 — Master Historical Preflight v1

Research-only, read-only analysis of the frozen 50-game manifest and archived raw PBP. This consolidates the existing one-off audits. It does not run the simulator, sample outcomes, alter the manifest, or approve event execution.

## Coverage

1. Frozen manifest integrity: 50 unique games and exact season quotas.
2. Whole-archive event schema and outcome coverage.
3. Per-target-team event support and execution-critical field completeness using the current backoff order.
4. Selected-pool semantic and distribution profiling.
5. Target-game row-level anomalies for kickoff, punt, fumble, interception, FG, PAT, and two-point events.
6. Kickoff labels versus next-live-play possession/spot, without assuming label meanings.
7. Turnover recovery/return team relationships and next-live-play continuation diagnostics.

The cutoff is prior season/week AND strictly earlier game date; all same-date rows are excluded. Configuration is recent_weeks=8 and min_sample=30, matching the current smoke-test configuration.

## Run this one Colab cell

~~~python
import base64
import json
import sys
import types
from pathlib import Path

import pandas as pd
import requests
from google.colab import userdata

REPO = "ramosbry1398-sys/NFL_SIM_MODEL"
BRANCH = "research/drivesim2-adapter-preflight-v1"
API = f"https://api.github.com/repos/{REPO}/contents/"
TOKEN = userdata.get("GITHUB")
if not TOKEN:
    raise RuntimeError("Colab secret GITHUB is unavailable; token was not printed.")
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
}

def github_text(path):
    response = requests.get(
        API + path, params={"ref": BRANCH}, headers=HEADERS, timeout=45
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("encoding") != "base64":
        raise RuntimeError(f"Unexpected GitHub content encoding: {path}")
    return base64.b64decode(payload["content"]).decode("utf-8")

def load_module(name, path):
    module = types.ModuleType(name)
    module.__file__ = path
    sys.modules[name] = module
    source = github_text(path)
    exec(compile(source, path, "exec"), module.__dict__)
    return module

# Load exact branch sources in dependency order, replacing notebook caches.
load_module("drive_decision_index", "drivesim2/drive_decision_index.py")
sampler = load_module("special_event_sampler", "drivesim2/special_event_sampler.py")
pool_audit = load_module("target_pool_outcome_audit", "drivesim2/target_pool_outcome_audit.py")
semantic_audit = load_module("event_semantic_distribution_audit", "drivesim2/event_semantic_distribution_audit.py")
anomaly_audit = load_module("target_event_anomaly_audit", "drivesim2/target_event_anomaly_audit.py")
turnover_audit = load_module("turnover_transition_audit", "drivesim2/turnover_transition_audit.py")
kickoff_audit = load_module("kickoff_transition_audit", "drivesim2/kickoff_transition_audit.py")

manifest = json.loads(github_text("drivesim2/target_games_50_manifest_v1.json"))
if manifest.get("manifest_name") != "drivesim2_historical_50_game_target_set_v1":
    raise RuntimeError("Unexpected frozen manifest identity.")
if manifest.get("validation", {}).get("actual_game_count") != 50:
    raise RuntimeError("Frozen manifest does not validate to 50 games.")

target_games = pd.DataFrame(
    manifest["games"],
    columns=["game_id", "season", "week", "game_date", "home_team", "away_team"],
)
target_games["game_id"] = target_games["game_id"].astype(str)
target_games["season"] = pd.to_numeric(target_games["season"], errors="raise").astype(int)
target_games["week"] = pd.to_numeric(target_games["week"], errors="raise").astype(int)
target_games["game_date"] = pd.to_datetime(
    target_games["game_date"], errors="raise"
).dt.strftime("%Y-%m-%d")
expected_counts = {2022: 13, 2023: 13, 2024: 12, 2025: 12}
actual_counts = target_games.groupby("season").size().to_dict()
if len(target_games) != 50 or target_games["game_id"].nunique() != 50:
    raise RuntimeError("Frozen target IDs are not exactly 50 unique games.")
if actual_counts != expected_counts:
    raise RuntimeError(f"Frozen season quotas changed: {actual_counts}")

raw_pbp = globals().get("pbp")
if not isinstance(raw_pbp, pd.DataFrame) or raw_pbp.shape[1] < 300:
    raw_pbp = pd.read_parquet(
        "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet"
    )
if raw_pbp.shape[1] < 300:
    raise RuntimeError(f"Expected full raw PBP schema; received {raw_pbp.shape}.")
if not raw_pbp.index.is_unique:
    raise RuntimeError("Raw PBP index must be unique for exact source-row audit.")

RECENT_WEEKS = 8
MIN_SAMPLE = 30
print("FROZEN MANIFEST:", manifest["manifest_name"])
print("TARGET GAMES:", len(target_games))
print("SEASON COUNTS:", actual_counts)
print("RAW PBP SHAPE:", raw_pbp.shape)
print("AUDIT CONFIG:", {"recent_weeks": RECENT_WEEKS, "min_sample": MIN_SAMPLE})

# A. Whole-archive event schema and non-null coverage.
schema_report = sampler.audit_event_outcomes(raw_pbp)

# B. Selected target-team pool support and required-field completeness.
pool_df = pool_audit.audit_target_pool_outcomes(
    raw_pbp, target_games, recent_weeks=RECENT_WEEKS, min_sample=MIN_SAMPLE
)

# C. Selected-pool semantic and distribution profiling.
semantic_report = semantic_audit.audit_selected_event_distributions(
    raw_pbp, target_games, recent_weeks=RECENT_WEEKS, min_sample=MIN_SAMPLE
)

# D. Target-game anomaly rows and exact turnover source-row diagnostics.
anomaly_report = anomaly_audit.extract_target_event_anomalies(raw_pbp, target_games)
turnover_report = turnover_audit.build_turnover_transition_audit(
    raw_pbp, anomaly_report["anomalies"]
)

# E. Kickoff pool/source-label and next-live-play relationship audit.
kickoff_report = kickoff_audit.audit_kickoff_transition_pools(
    raw_pbp, target_games, recent_weeks=RECENT_WEEKS,
    min_sample=MIN_SAMPLE, max_examples=8
)

print("\nPOOL EXECUTION GATES")
print(pool_df.groupby(["event", "execution_gate"], dropna=False).size().unstack(fill_value=0).to_string())
pool_bad = pool_df.loc[~pool_df["selected_tier_field_complete"]]
print("\nUNSUPPORTED / FIELD-INCOMPLETE TARGET POOLS")
print(pool_bad[[
    "game_id", "team", "event", "selected_source",
    "selected_tier_usable", "min_sample", "missing_required_columns",
    "execution_gate"
]].to_string(index=False, max_rows=300))

print("\nWHOLE-ARCHIVE EVENT SCHEMA")
for event, item in schema_report["events"].items():
    print(event, json.dumps({
        "schema_ready": item.get("schema_ready"),
        "missing_columns": item.get("missing_columns"),
        "event_rows": item.get("event_rows"),
        "complete_required_rows": item.get("complete_required_rows"),
    }, sort_keys=True))

print("\nTARGET ANOMALY COUNTS")
print(json.dumps(anomaly_report["anomaly_counts"], indent=2, default=str))
print("ANOMALY ROWS:", anomaly_report["anomaly_rows_with_reasons"])

print("\nTURNOVER NEXT-LIVE-POSSESSION RELATIONSHIPS")
print(turnover_report["next_live_scrimmage_counts"].to_string())
print("\nFUMBLE RECOVERY RELATIONSHIPS")
print(turnover_report["fumble_recovery_counts"].to_string())
print("\nINTERCEPTION RETURN-TEAM RELATIONSHIPS")
print(turnover_report["interception_return_team_counts"].to_string())

print("\nKICKOFF TRANSITION SUMMARY")
print(json.dumps({
    "target_team_checks": kickoff_report["target_team_checks"],
    "supported_checks": kickoff_report["supported_checks"],
    "unsupported_checks": kickoff_report["unsupported_checks"],
    "selected_source_counts": kickoff_report["selected_source_counts"],
    "next_live_scrimmage": kickoff_report["row_relationship_checks"].get("next_live_scrimmage"),
    "execution_gate": kickoff_report["execution_gate"],
}, indent=2, default=str))

print("\nSEMANTIC EVENT CHECK SUMMARY")
print(json.dumps(semantic_report["event_check_summary"], indent=2, default=str))

# Save new audit artifacts without overwriting earlier simulation outputs.
OUT = Path(
    "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/"
    "historical_preflight_v1_2026-11-20"
)
OUT.mkdir(parents=True, exist_ok=True)
pool_df.to_csv(OUT / "target_pool_completeness.csv", index=False)
pd.DataFrame(semantic_report["target_checks"]).to_csv(OUT / "semantic_target_checks.csv", index=False)
anomaly_report["anomalies"].to_csv(OUT / "target_event_anomalies.csv", index=False)
turnover_report["rows"].to_csv(OUT / "turnover_transition_rows.csv", index=False)
turnover_report["next_live_scrimmage"].to_csv(OUT / "turnover_next_live.csv", index=False)
kickoff_report["target_checks"].to_csv(OUT / "kickoff_target_checks.csv", index=False)
kickoff_report["next_live_scrimmage"].to_csv(OUT / "kickoff_next_live.csv", index=False)

summary = {
    "manifest_name": manifest["manifest_name"],
    "target_game_count": 50,
    "season_counts": actual_counts,
    "raw_pbp_shape": list(raw_pbp.shape),
    "recent_weeks": RECENT_WEEKS,
    "min_sample": MIN_SAMPLE,
    "schema_report": schema_report,
    "pool_gate_counts": {
        str(k): int(v) for k, v in pool_df["execution_gate"].value_counts(dropna=False).items()
    },
    "pool_incomplete_rows": int(len(pool_bad)),
    "semantic_event_check_summary": semantic_report["event_check_summary"],
    "target_anomaly_counts": anomaly_report["anomaly_counts"],
    "target_anomaly_rows": int(anomaly_report["anomaly_rows_with_reasons"]),
    "turnover_next_live_counts": {
        str(k): int(v) for k, v in turnover_report["next_live_scrimmage_counts"].items()
    },
    "kickoff": {
        "supported_checks": int(kickoff_report["supported_checks"]),
        "unsupported_checks": int(kickoff_report["unsupported_checks"]),
        "selected_source_counts": kickoff_report["selected_source_counts"],
        "execution_gate": kickoff_report["execution_gate"],
        "row_relationship_checks": kickoff_report["row_relationship_checks"],
    },
    "all_event_execution_approved": False,
    "note": "Audit only. No sampling, game execution, manifest changes, or event execution approval.",
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print("\nAUDIT OUTPUT DIRECTORY:", OUT)
print("FILES:", sorted(p.name for p in OUT.iterdir()))
~~~

## Return these results

Return the complete console output, especially:
- every row under UNSUPPORTED / FIELD-INCOMPLETE TARGET POOLS;
- TARGET ANOMALY COUNTS;
- turnover next-live-possession relationships;
- kickoff transition summary;
- semantic event check summary;
- audit output directory and file list.

Do not start a simulation after this cell. This audit separates data-quality problems, unsupported empirical pools, ambiguous source semantics, and missing rule/transition implementations. It does not automatically promote any event execution gate.
