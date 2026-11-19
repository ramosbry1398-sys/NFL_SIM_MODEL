"""Print compact schemas and examples for the committed DriveSim 2 research archive."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent / "research_data" / "2026-11-18_v1"
FILES = [
    "team_week_playcalling.csv.gz",
    "team_situation_playcalling.csv.gz",
    "team_situation_outcomes.csv.gz",
    "player_team_week_position.csv.gz",
    "game_index.csv.gz",
]
for name in FILES:
    frame = pd.read_csv(ROOT / name, compression="gzip", nrows=8)
    full = pd.read_csv(ROOT / name, compression="gzip")
    print(f"\n## {name} rows={len(full)}")
    print("COLUMNS:", list(full.columns))
    print("DTYPES:", full.dtypes.astype(str).to_dict())
    print("SAMPLE:", full.head(3).to_dict(orient="records"))
    print("NULL_RATE:", full.isna().mean().round(3).to_dict())
