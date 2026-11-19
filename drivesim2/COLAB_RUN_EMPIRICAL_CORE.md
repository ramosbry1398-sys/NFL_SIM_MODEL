# Colab smoke test — independent empirical DriveSim 2 core

This is a **10-simulation single-game smoke test**, not the 500-game validation
batch. It uses the already-frozen 50-game manifest and strictly pregame data.

The example target is the frozen 2025 Week 11 game
\`2025_11_DET_PHI\` (Philadelphia home, Detroit away). The target game's player
outcomes are never used as inputs. Without a true pregame roster file, v0.1
uses recent prior participation as a roster proxy; the output metadata labels it.

## One complete Colab cell

Run this cell after reconnecting Google Drive. It reads the archived parquet
and compressed CSVs, retrieves the independent simulator source from the
research branch using the existing Colab secret named \`GITHUB\`, runs 10
simulations, and saves the results to the Drive research folder.

\`\`\`python
from google.colab import drive, userdata
drive.mount("/content/gdrive")

import json
import sys
from pathlib import Path
import requests
import pandas as pd

# Private GitHub token is read from Colab Secrets and never printed.
github_token = userdata.get("GITHUB")
if not github_token:
    raise RuntimeError("Colab secret GITHUB is missing")

REPO = "ramosbry1398-sys/NFL_SIM_MODEL"
BRANCH = "research/drivesim2-adapter-preflight-v1"
API = f"https://api.github.com/repos/{REPO}/contents"
HEADERS = {
    "Authorization": f"Bearer {github_token}",
    "Accept": "application/vnd.github.raw",
}

def github_raw(path):
    response = requests.get(
        f"{API}/{path}",
        params={"ref": BRANCH},
        headers=HEADERS,
        timeout=60,
    )
    response.raise_for_status()
    return response.content

# Load the independent simulator and exact frozen sample manifest.
module_path = Path("/content/drivesim2_empirical.py")
module_path.write_bytes(github_raw("drivesim2/drivesim2_empirical.py"))
manifest = json.loads(github_raw("drivesim2/target_games_50_manifest_v1.json"))

sys.path.insert(0, "/content")
from drivesim2_empirical import SimConfig, simulate_matchup

# Frozen archive from the earlier DriveSim research.
research_root = Path("/content/gdrive/MyDrive/NFL_Model/drivesim_v1_research")
archive = research_root / "research_archive" / "2026-11-18_v1"

required_files = [
    archive / "scrimmage_pbp.parquet",
    archive / "player_games_trimmed.parquet",
    archive / "team_situation_playcalling.csv.gz",
    archive / "team_week_playcalling.csv.gz",
    archive / "team_situation_outcomes.csv.gz",
    archive / "player_team_week_position.csv.gz",
]
missing = [str(p) for p in required_files if not p.exists()]
if missing:
    raise FileNotFoundError("Missing DriveSim archive files: " + ", ".join(missing))

scrimmage_pbp = pd.read_parquet(archive / "scrimmage_pbp.parquet")
player_games = pd.read_parquet(archive / "player_games_trimmed.parquet")
team_situation_playcalling = pd.read_csv(archive / "team_situation_playcalling.csv.gz")
team_week_playcalling = pd.read_csv(archive / "team_week_playcalling.csv.gz")
team_situation_outcomes = pd.read_csv(archive / "team_situation_outcomes.csv.gz")
player_team_week_position = pd.read_csv(archive / "player_team_week_position.csv.gz")

# Select the exact already-frozen target game; do not regenerate the sample.
target = next(g for g in manifest["games"] if g[0] == "2025_11_DET_PHI")
game_id, season, week, game_date, home_team, away_team = target

print("FROZEN TARGET:", target)
print("PBP / PLAYER-GAME SHAPES:", scrimmage_pbp.shape, player_games.shape)

config = SimConfig(
    n_simulations=10,
    recent_weeks=8,
    recent_team_games=12,
    min_situation_plays=20,
    min_outcome_pool=20,
    min_player_outcomes=20,
    recency_decay=0.88,
    roster_lookback_weeks=10,
)

result = simulate_matchup(
    home_team=home_team,
    away_team=away_team,
    target_season=int(season),
    target_week=int(week),
    target_date=str(game_date),
    scrimmage_pbp=scrimmage_pbp,
    player_games=player_games,
    team_situation_playcalling=team_situation_playcalling,
    team_week_playcalling=team_week_playcalling,
    player_team_week_position=player_team_week_position,
    team_situation_outcomes=team_situation_outcomes,
    config=config,
    seed=20261119,
)

out_dir = research_root / "simulation_outputs" / "empirical_core_v0_1"
out_dir.mkdir(parents=True, exist_ok=True)

result["statlines"].to_csv(out_dir / f"{game_id}_10_sim_statlines.csv", index=False)
result["summary"].to_csv(out_dir / f"{game_id}_10_sim_summary.csv", index=False)
result["team_audit"].to_csv(out_dir / f"{game_id}_10_sim_team_audit.csv", index=False)
result["outcome_reference"].to_csv(out_dir / f"{game_id}_pregame_outcome_reference.csv", index=False)
(out_dir / f"{game_id}_metadata.json").write_text(
    json.dumps(result["metadata"], indent=2),
    encoding="utf-8",
)

print("\nMETADATA")
print(json.dumps(result["metadata"], indent=2))
print("\nTEAM AUDIT")
display(result["team_audit"])
print("\nPLAYER STATLINE DISTRIBUTIONS")
display(
    result["summary"].sort_values(["team", "position", "player_name"])
)
print("\nOUTCOME CALIBRATION REFERENCE")
display(result["outcome_reference"])
print("\nSAVED TO:", out_dir)
\`\`\`

## v0.1.3 attribution corrections\n\nThe simulator now distinguishes QB pass attempts from receiver targets. Historical\npass attempts without an identified receiver remain QB attempts but do not create\ntargets. Completed passes require receiver identity and dedicated receiving yards.\nRun outcomes require a rusher ID and dedicated rushing yards. The output audit now\nreports pass attempts, targets, untargeted attempts, sacks, and credited carries.\nThe new output directory preserves the previous smoke-test files.\n\n## What to inspect

- Did both teams receive plausible historical scrimmage-play volume?
- Are QB attempts/completions and player targets plausible?
- Do QB passing yards equal the sum of receiver receiving yards?
- Do passing TDs equal receiving TDs?
- Are player opportunities concentrated among historically used players?
- Are team/situation/player outcome sources adequately supported?
- Are the simulated player means and 10th–90th percentile ranges believable?

Do not run the 500-game batch from this cell. The first task is to inspect this
small output, fix model defects, and compare the distributions with the
held-out target game's actual statlines only after the simulation is complete.
