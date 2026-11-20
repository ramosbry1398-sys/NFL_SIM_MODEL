# Colab — frozen-pool kickoff transition source audit

This audit is the first event-specific review after the generic event-transition
contract. It uses the existing frozen 50-game manifest, the strict pregame
cutoff, and the same kickoff event-pool backoff selected by
`EmpiricalEventSampler`.

It does not run simulations, sample event outcomes, write files, or approve
kickoff execution. It reports how the raw kickoff fields relate in the actual
selected pools, especially:
- `posteam`, `defteam`, and `return_team`;
- `kickoff_return_yards` versus generic `return_yards`;
- `kickoff_touchback` versus generic `touchback`;
- returner IDs, terminal flags, return touchdowns, kick distance, and field
  position context.

The audit deliberately does not decide which team is the kicker or receiver,
derive the next spot from kick distance/return yards, or infer the touchback
spot. Those remain blocked until the observed source relationships and NFL
rules are validated.

## Run this single cell

```python
import base64
import json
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

# Load exact research-branch modules without changing the notebook or Drive.
sampler_source = github_text("drivesim2/special_event_sampler.py")
sampler_ns = {"__name__": "special_event_sampler"}
exec(compile(sampler_source, "special_event_sampler.py", "exec"), sampler_ns)

audit_source = github_text("drivesim2/kickoff_transition_audit.py")
audit_ns = {
    "__name__": "kickoff_transition_audit",
    "EmpiricalEventSampler": sampler_ns["EmpiricalEventSampler"],
    "EventSamplerError": sampler_ns["EventSamplerError"],
}
exec(compile(audit_source, "kickoff_transition_audit.py", "exec"), audit_ns)

manifest = json.loads(github_text("drivesim2/target_games_50_manifest_v1.json"))
if manifest["validation"]["actual_game_count"] != 50:
    raise RuntimeError("Frozen manifest does not validate to exactly 50 games.")
target_games = pd.DataFrame(
    manifest["games"],
    columns=["game_id", "season", "week", "game_date", "home_team", "away_team"],
)
if target_games["game_id"].nunique() != 50:
    raise RuntimeError("Frozen manifest contains duplicate game IDs.")

raw_pbp = globals().get("pbp")
if not isinstance(raw_pbp, pd.DataFrame) or raw_pbp.shape[1] < 300:
    raw_pbp = pd.read_parquet(
        "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet"
    )
if raw_pbp.shape[1] < 300:
    raise RuntimeError(f"Expected full raw PBP schema; got {raw_pbp.shape}")

report = audit_ns["audit_kickoff_transition_pools"](
    raw_pbp=raw_pbp,
    target_games=target_games,
    recent_weeks=8,
    min_sample=30,
    max_examples=12,
)

print("FROZEN MANIFEST:", manifest["manifest_name"])
print("TARGET GAMES:", report["target_games"])
print("TARGET-TEAM CHECKS:", report["target_team_checks"])
print("SUPPORTED CHECKS:", report["supported_checks"])
print("UNSUPPORTED CHECKS:", report["unsupported_checks"])
print("SELECTED SOURCE COUNTS:", json.dumps(report["selected_source_counts"], indent=2))
print("\nSELECTED POOL FIELD REPORT:")
print(json.dumps(report["selected_pool_field_report"], indent=2, default=str))
print("\nROW RELATIONSHIP CHECKS:")
print(json.dumps(report["row_relationship_checks"], indent=2, default=str))
print("\nEXAMPLE SOURCE ROWS:")
print(json.dumps(report["example_rows"], indent=2, default=str))
print("\nTARGET CHECKS:")
print(json.dumps(report["target_checks"], indent=2, default=str))
print("\nEXECUTION GATE:", report["execution_gate"])
print("SEMANTIC APPROVAL:", report["semantic_approval"])
print("LIMITATIONS:", json.dumps(report["limitations"], indent=2))
```

Return the printed output unchanged. Do not run simulations or convert the
audit findings into state transitions before review.
