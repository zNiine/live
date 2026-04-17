import sqlite3
import pandas as pd
import numpy as np

DB_PATH = "data.db"

SEASONS = ["ALPB- 2023", "ALPB- 2024", "ALPB- 2025"]

def safe_div(n, d):
    return np.where(d != 0, n / d, np.nan)

def normalize_team_name(team: str) -> str:
    if pd.isna(team):
        return team

    team = str(team).strip()

    TEAM_ALIASES = {
        # Gastonia franchise
        "Gastonia": "Gastonia",
        "Gastonia Baseball Club": "Gastonia",
        "Gastonia Ghost Peppers": "Gastonia",

        # Charleston / Dirty Birds
        "Charleston Dirty Birds": "Charleston Dirty Birds",
        "Dirty Birds": "Charleston Dirty Birds",

        # Lexington franchise
        "Counter Clocks": "Lexington",
        "Lexington Counter Clocks": "Lexington",
        "Lexington Legends": "Lexington",

        # Lancaster franchise
        "Lancaster": "Lancaster Stormers",
        "Lancaster Stormers": "Lancaster Stormers",

        # Southern Maryland
        "So. Maryland": "Southern Maryland",
        "Southern Maryland": "Southern Maryland",

        # Leave these as-is
        "High Point": "High Point",
        "Long Island": "Long Island",
        "Spire City": "Spire City",
        "Staten Island Ferry Hawks": "Staten Island Ferry Hawks",
        "York": "York",
        "Hagerstown": "Hagerstown",
    }

    return TEAM_ALIASES.get(team, team)

conn = sqlite3.connect(DB_PATH)

query = """
SELECT
    season,
    team,
    team_id,
    player_id,
    player,
    ab,
    h,
    col_2b,
    col_3b,
    hr,
    bb,
    hp,
    sf,
    r,
    rbi,
    sb,
    cs,
    so
FROM batters
WHERE season IN (?, ?, ?)
"""

df = pd.read_sql_query(query, conn, params=SEASONS)
conn.close()

# Convert numeric columns
numeric_cols = [
    "ab", "h", "col_2b", "col_3b", "hr", "bb", "hp", "sf",
    "r", "rbi", "sb", "cs", "so"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# Rename awkward stat columns
df = df.rename(columns={
    "col_2b": "2b",
    "col_3b": "3b"
})

# Normalize team names BEFORE grouping
df["team_raw"] = df["team"]
df["team"] = df["team"].apply(normalize_team_name)

# Optional: print mapping actually used
team_map = (
    df[["team_raw", "team"]]
    .drop_duplicates()
    .sort_values(["team", "team_raw"])
    .reset_index(drop=True)
)

print("\n=== TEAM NAME NORMALIZATION ===\n")
print(team_map.to_string(index=False))

# Aggregate team totals
team_totals = (
    df.groupby("team", as_index=False)
      .agg({
          "ab": "sum",
          "h": "sum",
          "2b": "sum",
          "3b": "sum",
          "hr": "sum",
          "bb": "sum",
          "hp": "sum",
          "sf": "sum",
          "r": "sum",
          "rbi": "sum",
          "sb": "sum",
          "cs": "sum",
          "so": "sum"
      })
)

# Derived stats
team_totals["1b"] = (
    team_totals["h"]
    - team_totals["2b"]
    - team_totals["3b"]
    - team_totals["hr"]
)

team_totals["tb"] = (
    team_totals["1b"]
    + 2 * team_totals["2b"]
    + 3 * team_totals["3b"]
    + 4 * team_totals["hr"]
)

team_totals["avg"] = safe_div(team_totals["h"], team_totals["ab"])
team_totals["obp"] = safe_div(
    team_totals["h"] + team_totals["bb"] + team_totals["hp"],
    team_totals["ab"] + team_totals["bb"] + team_totals["hp"] + team_totals["sf"]
)
team_totals["slg"] = safe_div(team_totals["tb"], team_totals["ab"])
team_totals["ops"] = team_totals["obp"] + team_totals["slg"]

team_totals["sb_attempts"] = team_totals["sb"] + team_totals["cs"]
team_totals["sb_cs_pct"] = safe_div(team_totals["sb"], team_totals["sb_attempts"])

# Round display columns
for col in ["avg", "obp", "slg", "ops", "sb_cs_pct"]:
    team_totals[col] = team_totals[col].round(3)

# Reorder
team_totals = team_totals[
    [
        "team",
        "ab", "h", "1b", "2b", "3b", "hr",
        "bb", "hp", "sf", "so",
        "r", "rbi", "sb", "cs", "sb_attempts",
        "tb", "avg", "obp", "slg", "ops", "sb_cs_pct"
    ]
]

# Master output
team_totals = team_totals.sort_values("ops", ascending=False).reset_index(drop=True)

print("\n=== TEAM BATTING TOTALS (ALPB 2023-2025) ===\n")
print(team_totals.to_string(index=False))

team_totals.to_csv("team_batting_totals_2023_2025_normalized.csv", index=False)
team_map.to_csv("team_name_normalization_map.csv", index=False)

# Individual leaderboard files
leaderboards = {
    "hits": "h",
    "doubles": "2b",
    "triples": "3b",
    "home_runs": "hr",
    "walks": "bb",
    "runs": "r",
    "rbis": "rbi",
    "stolen_bases": "sb",
    "batting_average": "avg",
    "obp": "obp",
    "slugging": "slg",
    "ops": "ops",
    "sb_cs_pct": "sb_cs_pct"
}

for name, stat_col in leaderboards.items():
    lb = team_totals.sort_values(stat_col, ascending=False).reset_index(drop=True)
    lb.insert(0, "rank", lb.index + 1)
    lb.to_csv(f"leaderboard_{name}_2023_2025_normalized.csv", index=False)

print("\nSaved files:")
print("- team_batting_totals_2023_2025_normalized.csv")
print("- team_name_normalization_map.csv")
for name in leaderboards:
    print(f"- leaderboard_{name}_2023_2025_normalized.csv")