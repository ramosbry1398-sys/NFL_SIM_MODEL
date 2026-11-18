# Colab — empirical event outcome audit

Run this one cell in the existing DriveSim2 Colab session. It reuses the existing raw PBP dataframe if present; otherwise it reads the already-mounted Drive Parquet. It does not download source data, write files, or run simulations.

The report is a full-source schema/outcome audit. It does not choose a recent-window size or target game, and it does not infer event execution rules.

```python
import base64
import json
import pandas as pd
import requests
from google.colab import userdata

token = userdata.get("GITHUB")
api_url = (
    "https://api.github.com/repos/ramosbry1398-sys/NFL_SIM_MODEL/"
    "contents/drivesim2/special_event_sampler.py"
    "?ref=research/drivesim2-adapter-preflight-v1"
)
response = requests.get(
    api_url,
    headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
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

if raw_pbp.shape[1] < 300:
    raise RuntimeError(
        f"Expected full raw PBP schema (>=300 columns); got {raw_pbp.shape}"
    )

event_outcome_report = event_ns["audit_event_outcomes"](raw_pbp)
print("RAW PBP SHAPE:", raw_pbp.shape)
print(json.dumps(event_outcome_report, indent=2, default=str))
```

Return the JSON output unchanged. It reports, for each event:
- exact event row count and count with required fields populated
- team-specific event counts
- non-null coverage and observed values for event outcome fields
- numeric ranges/quantiles and categorical outcome counts where available

The output will determine which empirical event paths have enough outcome detail to implement. No simulation is run.
