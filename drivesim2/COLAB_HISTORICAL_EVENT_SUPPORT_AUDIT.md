# Colab — historical event support audit

Run this single cell in the existing DriveSim2 Colab session. It uses the already-loaded raw PBP dataframe when available, otherwise reads the existing Drive Parquet. It selects a reproducible 50-game sample from regular-season games in 2022–2025 (13, 13, 12, 12 per season), then checks both teams and all eight event classes using each target game's strict pregame cutoff.

The audit uses an eight-distinct-week recent window and a minimum pool of 30 event rows. It reports the actual team-recent, team-full, league-recent, and league-full counts. It does not sample event outcomes, execute the engine, write files, or run simulations.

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
if raw_pbp.shape[1] < 300:
    raise RuntimeError(f"Expected full raw PBP schema; got {raw_pbp.shape}")

game_cols = ["game_id", "season", "week", "game_date",
             "home_team", "away_team", "season_type"]
missing = set(game_cols) - set(raw_pbp.columns)
if missing:
    raise RuntimeError(f"Raw PBP missing game-index fields: {sorted(missing)}")

games = raw_pbp.loc[:, game_cols].dropna(
    subset=["game_id", "season", "week", "game_date", "home_team", "away_team"]
).copy()
games["season"] = pd.to_numeric(games["season"], errors="coerce")
games["week"] = pd.to_numeric(games["week"], errors="coerce")
games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")
games = games.dropna(subset=["season", "week", "game_date"])
games = games.loc[
    games["season"].between(2022, 2025)
    & games["season_type"].astype("string").str.upper().eq("REG")
]
games = games.sort_values(["season", "week", "game_date", "game_id"])
games = games.drop_duplicates("game_id", keep="first")

quotas = {2022: 13, 2023: 13, 2024: 12, 2025: 12}
chosen = []
for season, quota in quotas.items():
    pool = games.loc[games["season"].eq(season)]
    if len(pool) < quota:
        raise RuntimeError(
            f"Season {season} has only {len(pool)} eligible games; need {quota}."
        )
    chosen.append(pool.sample(n=quota, random_state=20261118))
target_games = pd.concat(chosen, ignore_index=True).sort_values(
    ["season", "week", "game_date", "game_id"]
)
target_games["season"] = target_games["season"].astype(int)
target_games["week"] = target_games["week"].astype(int)

event_support_report = event_ns["audit_event_support"](
    raw_pbp=raw_pbp,
    target_games=target_games,
    recent_weeks=8,
    min_sample=30,
)
summary = (
    event_support_report.groupby(["event", "selected_source"], dropna=False)
    .size().unstack(fill_value=0)
)
unsupported = event_support_report.loc[
    ~event_support_report["supported"],
    ["game_id", "season", "week", "team", "event", "tier_counts"]
]

print("RAW PBP SHAPE:", raw_pbp.shape)
print("TARGET GAMES:", len(target_games))
print("GAMES BY SEASON:", target_games.groupby("season").size().to_dict())
print("TEAM-EVENT CHECKS:", len(event_support_report))
print("\nBACKOFF TIER COUNTS (team-game instances):")
print(summary.to_string())
print("\nUNSUPPORTED TEAM-EVENT CASES:", len(unsupported))
print(unsupported.to_json(orient="records", date_format="iso"))
```

Return the printed output unchanged. In particular, do not omit the unsupported cases. This audit establishes cutoff-specific sample availability only; it does not prove that event transitions or engine integration are correct.
