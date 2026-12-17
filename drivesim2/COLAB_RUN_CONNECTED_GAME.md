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
import hashlib
import json
import platform
import sys
import time
import traceback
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

commit_response = requests.get(
    f"https://api.github.com/repos/{REPO}/commits/{BRANCH}",
    headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
    timeout=60,
)
commit_response.raise_for_status()
GIT_COMMIT_SHA = commit_response.json()["sha"]

headers = {
    "Authorization": f"Bearer {token}",
    "Accept": "application/vnd.github+json",
}

source_manifest = {}

def github_bytes(path):
    response = requests.get(
        API + path, params={"ref": GIT_COMMIT_SHA}, headers=headers, timeout=60
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("encoding") != "base64":
        raise RuntimeError(f"Unexpected GitHub encoding for {path}")
    content = base64.b64decode(payload["content"])
    source_manifest[path] = {
        "git_blob_sha": payload.get("sha"),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    return content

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
# Remove any previously imported flat modules so the source loaded below is
# exactly the branch snapshot just downloaded, not stale notebook state.
for filename in modules:
    sys.modules.pop(Path(filename).stem, None)
sys.path.insert(0, str(module_dir))

from drivesim2_empirical import SimConfig, summarize_statlines
from empirical_game_factory import build_empirical_game_bundle_from_tables

loaded_modules = {}
for filename in modules:
    module_name = Path(filename).stem
    module = sys.modules.get(module_name)
    if module is None:
        loaded_modules[module_name] = {"loaded": False}
        continue
    if not getattr(module, "__file__", None):
        raise RuntimeError(f"Loaded module has no source path: {module_name}")
    loaded_path = Path(module.__file__).resolve()
    if loaded_path.parent != module_dir.resolve():
        raise RuntimeError(
            f"Stale/wrong module source for {module_name}: {loaded_path}"
        )
    loaded_sha256 = hashlib.sha256(loaded_path.read_bytes()).hexdigest()
    expected_sha256 = source_manifest[f"drivesim2/{filename}"]["sha256"]
    if loaded_sha256 != expected_sha256:
        raise RuntimeError(f"Loaded source hash mismatch for {module_name}")
    loaded_modules[module_name] = {
        "loaded": True,
        "source_path": str(loaded_path),
        "sha256": loaded_sha256,
        "module_file": module.__file__,
    }
required_loaded = {
    "drivesim2_empirical", "game_loop", "empirical_phase_resolver",
    "kickoff_transition_index", "special_transition_index",
    "empirical_scrimmage_resolver", "empirical_game_factory",
}
missing_loaded = sorted(
    name for name in required_loaded
    if not loaded_modules.get(name, {}).get("loaded")
)
if missing_loaded:
    raise RuntimeError(f"Required DriveSim modules were not loaded: {missing_loaded}")

# Hash inputs incrementally; this fingerprints the exact archives without
# loading another full copy of the large raw PBP file into memory.
def file_sha256(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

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

# Create the run folder and persist provenance BEFORE bundle construction.
# A preflight/build failure is therefore a saved run, not a lost notebook error.
seed = 20261120
run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{time.time_ns()}_seed{seed}"
output_dir = (
    research_root / "simulation_outputs" / "connected_game_v0_4_runs" / run_id
)
output_dir.mkdir(parents=True, exist_ok=False)

def empty_frame():
    return pd.DataFrame()

bundle = None
index_audits = {}
statlines = empty_frame()
scrimmage_audit = empty_frame()
special_audit = empty_frame()
try_audit = empty_frame()
kickoff_audit = empty_frame()
event_sample_audit = empty_frame()
sampled_rows = empty_frame()
return_attribution_audit = empty_frame()
special_attribution_audit = empty_frame()
trace = empty_frame()
summary = empty_frame()

run_metadata = {
    "repository": REPO,
    "branch": BRANCH,
    "git_commit_sha": GIT_COMMIT_SHA,
    "target": target,
    "seed": seed,
    "simulation_id": 0,
    "config": asdict(config),
    "min_event_sample": 30,
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "source_manifest": source_manifest,
    "loaded_modules": loaded_modules,
    "runtime_objects": {},
    "input_files": {
        str(path): {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in (raw_pbp_path, scrimmage_pbp_path, player_games_path, position_week_path)
    },
    "output_dir": str(output_dir),
}
run_status = {
    "status": "running",
    "stage": "bundle_build",
    "target": target,
    "seed": seed,
    "git_commit_sha": GIT_COMMIT_SHA,
}
(output_dir / "run_metadata.json").write_text(
    json.dumps(run_metadata, indent=2, default=str), encoding="utf-8"
)
(output_dir / "run_status.json").write_text(
    json.dumps(run_status, indent=2, default=str), encoding="utf-8"
)

try:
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

    run_metadata["runtime_objects"] = {
        "bundle": type(bundle).__module__ + "." + type(bundle).__qualname__,
        "loop": type(bundle.loop).__module__ + "." + type(bundle.loop).__qualname__,
        "phase_resolver": type(bundle.resolver).__module__ + "." + type(bundle.resolver).__qualname__,
        "kickoff_index": type(bundle.kickoff_index).__module__ + "." + type(bundle.kickoff_index).__qualname__,
        "scrimmage_resolver": type(bundle.scrimmage_resolver).__module__ + "." + type(bundle.scrimmage_resolver).__qualname__,
    }
    run_metadata["bundle_context_config"] = repr(bundle.context.config)
    index_audits = {
        "turnover": bundle.turnover_index.audit,
        "kickoff": bundle.kickoff_index.audit,
        "punt_field_goal": bundle.special_index.audit,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, default=str), encoding="utf-8"
    )
    (output_dir / "index_audits.json").write_text(
        json.dumps(index_audits, indent=2, default=str), encoding="utf-8"
    )

    run_status["stage"] = "simulation"
    (output_dir / "run_status.json").write_text(
        json.dumps(run_status, indent=2, default=str), encoding="utf-8"
    )
    result = bundle.run(
        str(home_team), str(away_team), seed, simulation_id=0
    )
    run_status["status"] = "completed"
    run_status["stage"] = "complete"
    statlines = result.statlines
    scrimmage_audit = result.scrimmage_audit
    special_audit = result.special_audit
    try_audit = result.try_audit
    kickoff_audit = result.kickoff_audit
    event_sample_audit = result.event_sample_audit
    sampled_rows = pd.DataFrame(result.sampled_outcome_rows)
    return_attribution_audit = pd.DataFrame(
        bundle.scrimmage_resolver.return_attribution_audit
    )
    special_attribution_audit = result.special_attribution_audit
    trace = pd.DataFrame([asdict(step) for step in result.simulation.trace])
    run_status["final_state"] = asdict(result.simulation.final_state)

except Exception as exc:
    run_status["status"] = "failed_closed"
    run_status["failure_stage"] = run_status.get("stage")
    run_status["error"] = repr(exc)
    run_status["exception_type"] = type(exc).__name__
    run_status["traceback"] = traceback.format_exc()

    if bundle is not None:
        run_status["last_event_index"] = getattr(bundle.loop, "last_event_index", None)
        run_status["last_phase"] = getattr(bundle.loop, "last_phase", None)
        last_state = getattr(bundle.loop, "last_state", None)
        run_status["last_state"] = asdict(last_state) if last_state is not None else None
        trace = pd.DataFrame([
            asdict(step) for step in getattr(bundle.loop, "last_trace", ())
        ])
        statlines = bundle.scrimmage_resolver.statlines.copy()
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
        return_attribution_audit = pd.DataFrame(
            bundle.scrimmage_resolver.return_attribution_audit
        )
        special_attribution_audit = pd.DataFrame(
            bundle.scrimmage_resolver.special_attribution_audit
        )
        index_audits = {
            "turnover": bundle.turnover_index.audit,
            "kickoff": bundle.kickoff_index.audit,
            "punt_field_goal": bundle.special_index.audit,
        }

# Persist the run regardless of whether failure occurred during build or play.
statlines.to_csv(output_dir / "statlines.csv", index=False)
scrimmage_audit.to_csv(output_dir / "scrimmage_audit.csv", index=False)
special_audit.to_csv(output_dir / "special_audit.csv", index=False)
try_audit.to_csv(output_dir / "try_audit.csv", index=False)
kickoff_audit.to_csv(output_dir / "kickoff_audit.csv", index=False)
event_sample_audit.to_csv(output_dir / "event_sample_audit.csv", index=False)
sampled_rows.to_csv(output_dir / "sampled_outcome_rows.csv", index=False)
return_attribution_audit.to_csv(
    output_dir / "return_attribution_audit.csv", index=False
)
special_attribution_audit.to_csv(
    output_dir / "special_attribution_audit.csv", index=False
)
trace.to_csv(output_dir / "game_trace.csv", index=False)
(output_dir / "index_audits.json").write_text(
    json.dumps(index_audits, indent=2, default=str), encoding="utf-8"
)
(output_dir / "run_status.json").write_text(
    json.dumps(run_status, indent=2, default=str), encoding="utf-8"
)
if run_status["status"] == "failed_closed":
    (output_dir / "exception_traceback.txt").write_text(
        run_status.get("traceback", run_status.get("error", "unknown failure")),
        encoding="utf-8",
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
print("\nKICKOFF RETURN ATTRIBUTION AUDIT")
display(return_attribution_audit)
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
- In nflverse play-by-play, the return-yard field is the generic `return_yards`
  column; `kickoff_returner_player_id` identifies the kickoff returner.
  Do not require a play-level `kickoff_return_yards` column. Interpret
  `return_yards` as kickoff return yards only on a kickoff row, and only credit
  the player when the returner ID, receiving team, and matchup profile validate.
  A missing return-yard value blocks player-stat credit, not the kickoff state
  transition. The runner preserves these cases in `return_attribution_audit.csv`.
- Do not start the 10-game or 500-game batch until the single-game output and
  every fail-closed event have been reviewed.
