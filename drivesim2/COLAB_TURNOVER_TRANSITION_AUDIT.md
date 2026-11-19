# Colab: compact turnover transition audit

This research-only audit is implemented in `turnover_transition_audit.py` and tested by `test_turnover_transition_audit.py`.

It extracts only the fumble/interception source rows already identified by the target-event anomaly audit. It does not scan all raw PBP rows again, and it does not infer or execute possession rules.

## Colab prerequisites

The notebook must already contain:
- `raw_pbp`: the raw PBP DataFrame used by the target-event anomaly audit.
- `result`: the output dictionary from `extract_target_event_anomalies()`, containing `result["anomalies"]`.
- A Colab secret named `GITHUB` with read access to this repository.

## Single Colab cell

```python
import base64
import importlib.util
import os
from pathlib import Path

import pandas as pd
import requests
from google.colab import userdata
from IPython.display import display

if "raw_pbp" not in globals() or "result" not in globals():
    raise RuntimeError(
        "Run the frozen target-event anomaly extraction first; "
        "raw_pbp and result must already exist."
    )

# Fetch the tested research module from the current research branch.
repo = "ramosbry1398-sys/NFL_SIM_MODEL"
branch = "research/drivesim2-adapter-preflight-v1"
path = "drivesim2/turnover_transition_audit.py"
token = userdata.get("GITHUB")

if not token:
    raise RuntimeError("Colab secret GITHUB is missing.")

url = f"https://api.github.com/repos/{repo}/contents/{path}"
response = requests.get(
    url,
    params={"ref": branch},
    headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    },
    timeout=30,
)
response.raise_for_status()
payload = response.json()
source = base64.b64decode(payload["content"]).decode("utf-8")

module_path = Path("/content/turnover_transition_audit.py")
module_path.write_text(source, encoding="utf-8")

spec = importlib.util.spec_from_file_location(
    "turnover_transition_audit", module_path
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# Extract only anomaly rows. The module uses exact original DataFrame indices.
audit = module.build_turnover_transition_audit(
    raw_pbp=raw_pbp,
    anomaly_rows=result["anomalies"],
)

print("TURNOVER EXCEPTION ROWS:", len(audit["rows"]))
print("FUMBLE ROWS:", len(audit["fumbles"]))
print("INTERCEPTION ROWS:", len(audit["interceptions"]))

print("\nFUMBLE RECOVERY TEAM RELATIONSHIPS:")
display(audit["fumble_recovery_counts"].rename("rows").to_frame())

print("\nINTERCEPTION RETURN TEAM VS DEFENSIVE TEAM:")
display(audit["interception_return_team_counts"].rename("rows").to_frame())

print("\nFUMBLE DETAIL:")
fumble_cols = [
    c for c in [
        "game_id", "play_id", "desc", "posteam", "defteam",
        "fumbled_1_team", "fumble_recovery_1_team", "recovery_team_relation",
        "fumble_recovery_1_yards", "recovery_yards_num",
        "return_yards", "return_yards_num", "recovery_return_yards_equal",
        "return_touchdown", "td_team",
        "posteam_score_delta", "defteam_score_delta",
    ] if c in audit["fumbles"].columns
]
display(audit["fumbles"][fumble_cols].sort_values(
    ["game_id", "play_id"], kind="stable"
))

print("\nINTERCEPTION DETAIL:")
int_cols = [
    c for c in [
        "game_id", "play_id", "desc", "posteam", "defteam",
        "return_team", "return_team_matches_defteam",
        "interception_player_id", "return_yards", "return_touchdown",
        "td_team", "td_team_matches_posteam", "td_team_matches_defteam",
        "posteam_score_delta", "defteam_score_delta",
    ] if c in audit["interceptions"].columns
]
display(audit["interceptions"][int_cols].sort_values(
    ["game_id", "play_id"], kind="stable"
))

print("\nCOMBINED COMPACT TURNOVER ROWS:")
display(audit["rows"])

print("\nAUDIT LIMIT:")
print(audit["note"])
```

## Interpretation limits

- `fumble_recovery_1_yards` and `return_yards` are retained as separate fields; neither is substituted for the other.
- A recovery team matching the fumbling team is not automatically a turnover.
- On punts, `posteam` is the kicking team and `defteam` is the receiving team. The audit therefore classifies the actual `fumbled_1_team` separately from the play's posteam/defteam. A receiving-team fumble/muff recovered by the kicking team is labeled as a candidate, not silently treated as a normal offensive fumble.
- The context labels are diagnostic candidates only; they do not adjudicate muff rules, kick possession, or legal recovery.
- A defensive recovery or interception does not by itself establish the next legal snap state; out-of-bounds fumbles, muffed kicks, kicks recovered by the kicking team, and return touchdowns need distinct rules.
- This is a descriptive audit, not a simulation, engine change, or execution approval.
