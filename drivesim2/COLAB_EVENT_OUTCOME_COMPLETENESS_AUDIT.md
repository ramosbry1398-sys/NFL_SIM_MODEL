# Colab — empirical event outcome completeness audit

Run this single cell in the existing DriveSim2 Colab session after the historical support audit. It profiles actual event outcomes in the full raw PBP source. It does not sample rows, execute the engine, write files, or run simulations.

It checks required outcome completeness and optional outcome-field availability for all eight event classes. Null optional return/flag fields are reported, not automatically treated as failures; their meaning must be interpreted from the field examples and distributions.

```python
import base64
import json
import pandas as pd
import requests
from google.colab import userdata

REPO = "ramosbry1398-sys/NFL_SIM_MODEL"
BRANCH = "research/drivesim2-adapter-preflight-v1"
API_URL = (
    f"https://api.github.com/repos/{REPO}/contents/"
    f"drivesim2/special_event_sampler.py?ref={BRANCH}"
)
token = userdata.get("GITHUB")
if not token:
    raise RuntimeError("Colab secret GITHUB is unavailable; token value was not printed.")

response = requests.get(
    API_URL,
    headers={"Authorization": f"Bearer {token}",
             "Accept": "application/vnd.github+json"},
    timeout=30,
)
response.raise_for_status()
source = base64.b64decode(response.json()["content"]).decode("utf-8")
event_ns = {"__name__": "special_event_sampler"}
exec(compile(source, "special_event_sampler.py", "exec"), event_ns)

raw_pbp = globals().get("pbp")
if not isinstance(raw_pbp, pd.DataFrame) or raw_pbp.shape[1] < 300:
    raw_pbp = pd.read_parquet(
        "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet"
    )
if raw_pbp.shape != (603827, 372):
    print("NOTICE: PBP dimensions differ from archived source:", raw_pbp.shape)

report = event_ns["audit_event_outcomes"](raw_pbp)

print("RAW PBP SHAPE:", raw_pbp.shape)
print("\nEVENT OUTCOME COMPLETENESS")
for event, item in report["events"].items():
    print(f"\n[{event}]")
    if not item.get("schema_ready"):
        print("SCHEMA NOT READY:", item.get("missing_columns"))
        continue
    print("event_rows:", item["event_rows"])
    print("complete_required_rows:", item["complete_required_rows"])
    print("team_field:", item["team_field"])
    for field, detail in item["outcomes"].items():
        print(json.dumps({
            "field": field,
            "non_null": detail["non_null"],
            "non_null_rate": round(detail["non_null_rate"], 4),
            "examples": detail.get("examples", []),
            "value_counts": detail.get("value_counts", {}),
            "numeric_summary": detail.get("numeric_summary", {}),
        }, sort_keys=True))
```

Return the output unchanged. This is a raw-source field audit, not proof that all fields are populated in the exact team/recent/full backoff pool selected for each target game. We will use the results to identify which event outcomes can be modeled safely and which need further validation.
