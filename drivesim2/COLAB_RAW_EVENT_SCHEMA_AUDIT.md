# Colab — raw PBP event schema audit

Run this single cell in the existing DriveSim2 Colab session. It reuses an in-memory raw PBP dataframe when it contains the full source schema; otherwise it reads the existing Drive Parquet once. It does not download source data, write files, or print the GitHub secret.

```python
import base64
import json
import pandas as pd
import requests
from google.colab import userdata

# Load the research adapter from the isolated GitHub branch using the existing GITHUB secret.
token = userdata.get("GITHUB")
api_url = (
    "https://api.github.com/repos/ramosbry1398-sys/NFL_SIM_MODEL/"
    "contents/drivesim2/research_adapter.py?ref=research/drivesim2-adapter-preflight-v1"
)
response = requests.get(
    api_url,
    headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
    timeout=30,
)
response.raise_for_status()
adapter_source = base64.b64decode(response.json()["content"]).decode("utf-8")
adapter_ns = {}
exec(compile(adapter_source, "research_adapter.py", "exec"), adapter_ns)

# Reuse a full raw dataframe if already present; otherwise read the existing Drive archive.
raw_pbp = globals().get("pbp")
if not isinstance(raw_pbp, pd.DataFrame) or raw_pbp.shape[1] < 300:
    raw_pbp = pd.read_parquet(
        "/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research/raw_sources/pbp.parquet"
    )

event_schema_report = adapter_ns["special_teams_column_audit"](raw_pbp)
print(json.dumps(event_schema_report, indent=2, default=str))
```

Return the printed JSON unchanged. It identifies the actual source fields and event coverage needed to implement empirical field goals, punts, kickoffs, conversions, penalties, and turnover returns. No simulation is run.
