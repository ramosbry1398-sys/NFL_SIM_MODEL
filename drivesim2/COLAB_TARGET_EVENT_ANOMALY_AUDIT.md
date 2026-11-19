# Fast target-game row-level anomaly audit

Research-only follow-up for the frozen `drivesim2_historical_50_game_target_set_v1` manifest.

## Why this is faster

- Reads the raw PBP DataFrame already mounted in Colab; no download or archive rebuild.
- Filters the 603k-row source table to the 50 frozen `game_id` values once.
- Runs event diagnostics only on that target-game slice, rather than rebuilding historical pregame pools or rescanning the full archive for every game/event.
- Emits only flagged kickoff, punt, fumble, and interception rows; keeps all target-game field goals, PATs, and two-point attempts because score/possession context is required.
- Preserves game ID, play ID, description, team, yardline, down, clock, pre-play score, and event outcome columns when present.
- Writes no files and performs no simulations.

## Run one Colab cell

```python
import base64, json, sys, types
import pandas as pd
import requests
from google.colab import userdata

REPO = "ramosbry1398-sys/NFL_SIM_MODEL"
BRANCH = "research/drivesim2-adapter-preflight-v1"
API = f"https://api.github.com/repos/{REPO}/contents/"
token = userdata.get("GITHUB")
if not token:
    raise RuntimeError("Colab secret GITHUB unavailable; token was not printed.")
headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}

def github_text(path):
    r = requests.get(API + path, params={"ref": BRANCH}, headers=headers, timeout=30)
    r.raise_for_status()
    obj = r.json()
    if obj.get("encoding") != "base64":
        raise RuntimeError(f"Unexpected GitHub file encoding: {path}")
    return base64.b64decode(obj["content"]).decode("utf-8")

manifest = json.loads(github_text("drivesim2/target_games_50_manifest_v1.json"))
if manifest["validation"]["actual_game_count"] != 50:
    raise RuntimeError("Frozen manifest validation failed.")
target_games = pd.DataFrame(
    manifest["games"],
    columns=["game_id", "season", "week", "game_date", "home_team", "away_team"],
)
if target_games.game_id.nunique() != 50:
    raise RuntimeError("Frozen manifest does not contain 50 unique games.")

raw_pbp = globals().get("pbp")
if not isinstance(raw_pbp, pd.DataFrame) or raw_pbp.shape[1] < 300:
    raw_pbp = pd.read_parquet(
        "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet"
    )

module = types.ModuleType("target_event_anomaly_audit")
source = github_text("drivesim2/target_event_anomaly_audit.py")
exec(compile(source, "target_event_anomaly_audit.py", "exec"), module.__dict__)

result = module.extract_target_event_anomalies(raw_pbp, target_games)
print("FROZEN MANIFEST:", manifest["manifest_name"])
print("TARGET GAMES:", result["target_game_count"])
print("TARGET GAMES FOUND IN PBP:", result["target_games_found"])
print("TARGET PBP ROWS:", result["target_pbp_rows"])
print("ANOMALY ROWS WITH REASONS:", result["anomaly_rows_with_reasons"])
print("\\nANOMALY COUNTS:")
print(pd.DataFrame(result["anomaly_counts"]).to_string(index=False))
print("\\nROW-LEVEL EVIDENCE (all flagged rows):")
if len(result["anomalies"]):
    display(result["anomalies"])
else:
    print("No flagged rows.")
print("\\nLIMITATION:", result["note"])
```

Return the output unchanged. Do not start simulations. The frozen manifest is loaded from GitHub; it is never regenerated.
