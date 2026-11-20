# Colab smoke test — connected DriveSim 2 game path

This is a **single seeded game smoke test**, not a calibration run or the
500-game validation batch. It uses the frozen 50-game manifest and strictly
pregame data. The current engine deliberately fails closed on return
touchdowns, safeties/free kicks, and overtime.

## Run one cell after reconnecting Drive

The cell loads both full raw PBP and the enriched `scrimmage_pbp.parquet`
outcome pool. Full raw PBP supplies the event sequence and special-team
transitions; the enriched scrimmage pool supplies the pass/run action and
situation buckets. Do not substitute one for the other.

```python
from google.colab import drive, userdata
drive.mount("/content/gdrive")

import base64
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = "ramosbry1398-sys/NFL_SIM_MODEL"
BRANCH = "research/drivesim2-adapter-preflight-v1"
API = f"https://api.github.com/repos/{REPO}/contents/"
token = userdata.get("GITHUB")
if not token:
    raise RuntimeError("Colab secret GITHUB is missing; token value is not printed.")

headers = {
    "Authorization": f"Bearer {token}",
    "Accept": "application/vnd.github+json",
}

def github_bytes(path):
    response = requests.get(
        API + path, params={"ref": BRANCH}, headers=headers, timeout=60
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("encoding") != "base64":
        raise RuntimeError(f"Unexpected GitHub encoding for {path}")
    return base64.b64decode(payload["content"])

# Load the exact research-branch implementation into an isolated module folder.
module_dir = Path("/content/drivesim2_connected")
module_dir.mkdir(parents=True, exist_ok=True)
modules = [
    "drivesim2_empirical.py",
    "drive_decision_index.py",
    "empirical_clock.py",
    "opening_drive_index.py",
    "game_state.py",
    "event_transitions.py",
    "game_loop.py",
    "game_model_context.py",
    "scrimmage_outcome_adapter.py",
    "try_decision_index.py",
    "try_outcome_adapter.py",
    "special_event_sampler.py",
    "empirical_scrimmage_resolver.py",
    "empirical_phase_resolver.py",
    "turnover_transition_index.py",
    "kickoff_transition_index.py",
    "special_transition_index.py",
    "empirical_game_factory.py",
]
for filename in modules:
    (module_dir / filename).write_bytes(
        github_bytes(f"drivesim2/{filename}")
    )
sys.path.insert(0, str(module_dir))

from drivesim2_empirical import SimConfig, summarize_statlines
from empirical_game_factory import build_empirical_game_bundle_from_tables

# Frozen research archive and exact full raw PBP source used by the event audits.
research_root = Path("/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research")
archive = research_root / "research_archive" / "2026-11-18_v1"
raw_pbp_path = research_root / "raw_sources" / "pbp.parquet"
scrimmage_pbp_path = archive / "scrimmage_pbp.parquet"
player_games_path = archive / "player_games_trimmed.parquet"
position_week_path = archive / "player_team_week_position.csv.gz"

for path in (raw_pbp_path, scrimmage_pbp_path, player_games_path, position_week_path):
    if not path.exists():
        raise FileNotFoundError(f"Required DriveSim source is missing: {path}")

raw_pbp = pd.read_parquet(raw_pbp_path)
scrimmage_pbp = pd.read_parquet(scrimmage_pbp_path)
player_games = pd.read_parquet(player_games_path)
player_team_week_position = pd.read_csv(position_week_path)

manifest = json.loads(
    github_bytes("drivesim2/target_games_50_manifest_v1.json")
)
if manifest["validation"]["actual_game_count"] != 50:
    raise RuntimeError("Frozen manifest is not the validated 50-game target set.")

target = next(
    game for game in manifest["games"]
    if game[0] == "2025_11_DET_PHI"
)
game_id, season, week, game_date, home_team, away_team = target

print("FROZEN TARGET:", target)
print("RAW / SCRIMMAGE PBP / PLAYER-GAME SHAPES:",
      raw_pbp.shape, scrimmage_pbp.shape, player_games.shape)
print("POSITION-WEEK SHAPE:", player_team_week_position.shape)

config = SimConfig(
    recent_weeks=8,
    recent_team_games=12,
    min_situation_plays=20,
    min_outcome_pool=20,
    min_player_outcomes=20,
    recency_decay=0.88,
    roster_lookback_weeks=10,
)

bundle = build_empirical_game_bundle_from_tables(
    raw_pbp=raw_pbp,
    scrimmage_pbp=scrimmage_pbp,
    player_games=player_games,
    player_team_week_position=player_team_week_position,
    home_team=str(home_team),
    away_team=str(away_team),
    target_season=int(season),
    target_week=int(week),
    sim_config=config,
    pregame_roster=None,
    simulation_id=0,
    min_event_sample=30,
    game_date=str(game_date),
)

# Print pregame support counts before executing any simulated play.
index_audits = {
    "turnover": bundle.turnover_index.audit,
    "kickoff": bundle.kickoff_index.audit,
    "punt_field_goal": bundle.special_index.audit,
}
print("\nPREGAME TRANSITION INDEX AUDITS")
print(json.dumps(index_audits, indent=2, default=str))

# One simulation only. If an unsupported event is reached, capture partial
# statlines and event-source audits instead of silently substituting a fallback.
output_dir = (
    research_root / "simulation_outputs" / "connected_game_v0_2_smoke"
)
output_dir.mkdir(parents=True, exist_ok=True)
seed = 20261120
run_status = {"status": "not_started", "target": target, "seed": seed}

try:
    result = bundle.run(
        str(home_team), str(away_team), seed, simulation_id=0
    )
    run_status["status"] = "completed"
    statlines = result.statlines
    scrimmage_audit = result.scrimmage_audit
    special_audit = result.special_audit
    try_audit = result.try_audit
    kickoff_audit = result.kickoff_audit
    event_sample_audit = result.event_sample_audit
    sampled_rows = pd.DataFrame(result.sampled_outcome_rows)
    trace = pd.DataFrame([asdict(step) for step in result.simulation.trace])
    run_status["final_state"] = asdict(result.simulation.final_state)
except Exception as exc:
    run_status["status"] = "failed_closed"
    run_status["error"] = repr(exc)
    statlines = bundle.scrimmage_resolver.statlines
    scrimmage_audit = pd.DataFrame(
        [asdict(item) for item in bundle.scrimmage_resolver.audit]
    )
    special_audit = pd.DataFrame(
        [asdict(item) for item in bundle.scrimmage_resolver.special_audit]
    )
    try_audit = pd.DataFrame(
        [asdict(item) for item in bundle.resolver.try_audit]
    )
    kickoff_audit = pd.DataFrame(
        [asdict(item) for item in bundle.resolver.kickoff_audit]
    )
    event_sample_audit = pd.DataFrame(bundle.event_sampler.audit)
    sampled_rows = pd.DataFrame(bundle.scrimmage_resolver.sampled_rows)
    trace = pd.DataFrame()

# Always preserve the partial/full outputs and the exact reason for any gate.
statlines.to_csv(output_dir / "statlines.csv", index=False)
scrimmage_audit.to_csv(output_dir / "scrimmage_audit.csv", index=False)
special_audit.to_csv(output_dir / "special_audit.csv", index=False)
try_audit.to_csv(output_dir / "try_audit.csv", index=False)
kickoff_audit.to_csv(output_dir / "kickoff_audit.csv", index=False)
event_sample_audit.to_csv(output_dir / "event_sample_audit.csv", index=False)
sampled_rows.to_csv(output_dir / "sampled_outcome_rows.csv", index=False)
trace.to_csv(output_dir / "game_trace.csv", index=False)
(output_dir / "index_audits.json").write_text(
    json.dumps(index_audits, indent=2, default=str), encoding="utf-8"
)
(output_dir / "run_status.json").write_text(
    json.dumps(run_status, indent=2, default=str), encoding="utf-8"
)

if not statlines.empty:
    summary = summarize_statlines(statlines)
    summary.to_csv(output_dir / "statline_summary.csv", index=False)
    team_reconciliation = statlines.groupby("team", as_index=False).agg(
        qb_passing_yards=("passing_yards", "sum"),
        receiver_receiving_yards=("receiving_yards", "sum"),
        qb_passing_tds=("passing_tds", "sum"),
        receiver_receiving_tds=("receiving_tds", "sum"),
    )
    print("\nTEAM PASSING/RECEIVING RECONCILIATION")
    display(team_reconciliation)
    assert np.allclose(
        team_reconciliation["qb_passing_yards"],
        team_reconciliation["receiver_receiving_yards"],
    )
    assert np.allclose(
        team_reconciliation["qb_passing_tds"],
        team_reconciliation["receiver_receiving_tds"],
    )
    assert not statlines.duplicated(
        ["simulation_id", "team", "player_id"]
    ).any()
    assert statlines.groupby("player_id")["team"].nunique().max() == 1

print("\nRUN STATUS")
print(json.dumps(run_status, indent=2, default=str))
print("\nSTATLINES")
display(statlines)
print("\nSTATLINE DISTRIBUTION SUMMARY")
display(summary if not statlines.empty else pd.DataFrame())
print("\nSCRIMMAGE AUDIT")
display(scrimmage_audit)
print("\nSPECIAL / TRY / KICKOFF AUDITS")
display(special_audit)
display(try_audit)
display(kickoff_audit)
print("\nSAVED TO:", output_dir)
```

## Interpretation

- `completed` means the shared-state loop reached a valid game end under the
  currently supported event set. It is still a smoke test, not accuracy
  validation.
- `failed_closed` means the model encountered an unsupported or insufficiently
  supported event. Preserve the exact error and partial artifacts; do not add
  a generic fallback or discard the run.
- Review the transition index counts against the full raw PBP. These are
  pregame historical row counts, not independent game counts.
- Do not start the 10-game or 500-game batch until the single-game output and
  every fail-closed event have been reviewed.
