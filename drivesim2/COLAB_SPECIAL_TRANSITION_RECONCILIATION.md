# Colab special-transition reconciliation (read-only)

This cell reconciles the raw-PBP inventory against the targeted audit and exports
row-level context for the kickoff, return-touchdown, punt/field-goal, and penalty
cases. It does **not** change the simulator, enable a transition, or run games.

It reports archive-wide and regular-season structured counts separately, keeps
description matches separate from structured flags, and pairs non-return-TD
event rows to the next live scrimmage row in the same historical game. A return
touchdown is deliberately **not** paired across its try and ensuing kickoff.

## Single Colab cell

Run after reconnecting Drive. It reads the canonical raw PBP parquet and writes
a timestamped evidence folder under `simulation_outputs/source_transition_audits`.

```python
from google.colab import drive, userdata
drive.mount("/content/gdrive")

import base64
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

REPO = "ramosbry1398-sys/NFL_SIM_MODEL"
BRANCH = "research/drivesim2-adapter-preflight-v1"
TOKEN = userdata.get("GITHUB")
if not TOKEN:
    raise RuntimeError("Colab secret GITHUB is missing; token value will not be printed.")

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
}
commit_response = requests.get(
    f"https://api.github.com/repos/{REPO}/commits/{BRANCH}",
    headers=headers,
    timeout=60,
)
commit_response.raise_for_status()
commit_sha = commit_response.json()["sha"]

source_response = requests.get(
    f"https://api.github.com/repos/{REPO}/contents/drivesim2/source_transition_reconciliation.py",
    params={"ref": commit_sha},
    headers=headers,
    timeout=60,
)
source_response.raise_for_status()
source_payload = source_response.json()
source_bytes = base64.b64decode(source_payload["content"])
source_sha256 = hashlib.sha256(source_bytes).hexdigest()

module_dir = Path("/content/drivesim2_connected")
module_dir.mkdir(parents=True, exist_ok=True)
module_path = module_dir / "source_transition_reconciliation.py"
module_path.write_bytes(source_bytes)
sys.modules.pop("source_transition_reconciliation", None)
sys.path.insert(0, str(module_dir))

from source_transition_reconciliation import audit_special_transition_rows

def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

research_root = Path("/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research")
raw_path = research_root / "raw_sources" / "pbp.parquet"
if not raw_path.exists():
    raise FileNotFoundError(f"Canonical raw PBP is missing: {raw_path}")

raw_sha256 = sha256_file(raw_path)
raw_pbp = pd.read_parquet(raw_path)
summary, detail = audit_special_transition_rows(raw_pbp)

run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + str(time.time_ns())
output_dir = research_root / "simulation_outputs" / "source_transition_audits" / run_id
output_dir.mkdir(parents=True, exist_ok=False)

metadata = {
    "repository": REPO,
    "branch": BRANCH,
    "commit_sha": commit_sha,
    "module_path": str(module_path),
    "module_git_blob_sha": source_payload.get("sha"),
    "module_sha256": source_sha256,
    "raw_pbp_path": str(raw_path),
    "raw_pbp_sha256": raw_sha256,
    "raw_pbp_shape": list(raw_pbp.shape),
    "raw_pbp_columns": list(raw_pbp.columns),
    "summary": summary,
    "output_dir": str(output_dir),
}
(output_dir / "reconciliation_summary.json").write_text(
    json.dumps(metadata, indent=2, default=str), encoding="utf-8"
)
detail.to_csv(output_dir / "special_transition_rows.csv.gz", index=False, compression="gzip")

print("COMMIT:", commit_sha)
print("RAW PBP SHAPE:", raw_pbp.shape)
print("RAW PBP SHA256:", raw_sha256)
print("\nSTRUCTURED COUNTS (ALL ROWS):")
print(json.dumps(summary["structured_flag_counts_all"], indent=2))
print("\nSTRUCTURED COUNTS (REGULAR SEASON):")
print(json.dumps(summary["structured_flag_counts_regular_season"], indent=2))
print("\nDESCRIPTION MATCH COUNTS (NOT EVENT CLASSIFICATIONS):")
print({
    "all": summary["description_special_match_count_all"],
    "regular_season": summary["description_special_match_count_regular_season"],
})
print("\nNEXT-LIVE PAIRING STATUS:")
print(json.dumps(summary["next_live_status_counts"], indent=2))
print("\nEXPORTED DETAIL SHAPE:", detail.shape)
print("SAVED:", output_dir)
```

## Required review before enabling any transition

1. Reconcile the previously reported 83 versus 80 own-kickoff recoveries and
   974 versus 943 return touchdowns using the exported source rows and the
   archive-wide versus regular-season counts. Do not treat text matches as
   structured event counts.
2. For each own-kickoff recovery, verify the recovery classification, kicking
   and receiving roles, recovery team/player, and next live offense/spot.
3. For every punt/field-goal blocked, muffed, recovered, or return-TD row,
   inspect the structured event flags, recovery team/player, scoring team,
   and paired next-live down/distance. Return TDs are intentionally unpaired.
4. For penalty rows, inspect penalty team/type/yards, event description,
   no-play flag, next live offense/spot/down/distance, and whether the penalty
   is before/after the play or between downs. This is source inventory only;
   it does not infer accepted/declined/offsetting/replay enforcement.
5. For overtime rows, separately inspect kickoff/punt/field-goal touches and
   recoveries. Initial offensive possession completion is not the same as the
   Rule 16 kicking-play opportunity.
6. Preserve both output files and their metadata. Do not edit the frozen target
   manifest or start the 50-game/multi-seed batch from this audit.

The audit is a prerequisite for source-backed implementation, not a simulator
readiness pass. All unsupported execution paths remain fail-closed.
