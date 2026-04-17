#!/usr/bin/env python3
import sqlite3
import pandas as pd
import re
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

# ----------------- CONFIG -----------------

DB_PATH = "data.db"
ALPB_CSV = "alpb.csv"

# ----------------- HELPERS -----------------

TEAM_MAP_FULL_TO_SHORT = {
    "High Point Rockers": "High Point",
    "Gastonia Honey Hunters": "Gastonia",
    "Lancaster Barnstormers": "Lancaster",
    "York Revolution": "York",
    "Southern Maryland Blue Crabs": "S Maryland",
    "Long Island Ducks": "L Island",
    "Lexington Legends": "Lexington",
    "Lexington Counter Clocks": "Lexington",
    "Charleston Dirty Birds": "Charleston",
    "Spire City Ghost Hounds": "Spire City",
    "Staten Island Ferry Hawks": "Staten Island",
    "Staten Island FerryHawks": "Staten Island",
    "Kentucky Wild Health Genomes": "Kentucky",
}

MONTH_ABBR_TO_NUM = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def normalize_full_team(name: str):
    """Map ALPB full team name → your short/city name."""
    if not isinstance(name, str):
        return None
    name = name.strip()
    if name in TEAM_MAP_FULL_TO_SHORT:
        return TEAM_MAP_FULL_TO_SHORT[name]
    # Fallback: first word
    return name.split()[0]


def extract_year_from_season(label):
    """Extract first 20xx from seasonlabel."""
    m = re.search(r"(20\d{2})", str(label))
    if m:
        return int(m.group(1))
    return None


def parse_games_date_no_year(date_str, seasonlabel):
    """
    games.date examples:
      'Apr 29 2:35 AM'
      'Jun  1 TBA'
    We inject the year from seasonlabel and handle 'TBA' specially.
    """
    if pd.isna(date_str):
        return None

    year = extract_year_from_season(seasonlabel)
    if year is None:
        return None

    s = str(date_str).strip()
    parts = s.split()

    if "TBA" in parts:
        # 'Jun  1 TBA' -> 'Jun 1 {year}'
        if len(parts) >= 2:
            combo = f"{parts[0]} {parts[1]} {year}"
        else:
            combo = f"{s} {year}"
    else:
        combo = f"{s} {year}"

    try:
        dt = pd.to_datetime(combo, errors="raise")
        return dt.date()
    except Exception:
        return None


def parse_date_only(value):
    if pd.isna(value):
        return None
    try:
        return pd.to_datetime(value, errors="raise").date()
    except Exception:
        return None


def parse_score(score_str):
    """
    Parse score strings into (away_runs, home_runs).

    Handles:
      - '5-3', '5 - 3', '5–3', '5-3 final'
      - Excel-mangled '11-Mar', '5-Jul' -> month index as second number
      - Generic 'blah 5 something 3' (first two ints)
      - Returns (None, None) if we can’t parse.
    """
    if not isinstance(score_str, str):
        return None, None
    s = score_str.strip()

    # Normal "5-3" style
    m = re.search(r"(\d+)\s*[-–]\s*(\d+)", s)
    if m:
        return int(m.group(1)), int(m.group(2))

    # Excel-mangled "11-Mar"
    m = re.match(r"^(\d+)\s*[-–]\s*([A-Za-z]{3})$", s)
    if m:
        first = int(m.group(1))
        abbr = m.group(2).title()
        if abbr in MONTH_ABBR_TO_NUM:
            second = MONTH_ABBR_TO_NUM[abbr]
            return first, second

    # Fallback: first two numbers in the string
    nums = re.findall(r"\d+", s)
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])

    return None, None


# ----------------- LOAD ALPB CSV -----------------

if not Path(ALPB_CSV).exists():
    raise FileNotFoundError(f"{ALPB_CSV} not found in current directory")

alpb = pd.read_csv(ALPB_CSV)

alpb["date_only"] = alpb["requested_date"].apply(parse_date_only)
alpb["away_short"] = alpb["away_team"].apply(normalize_full_team)
alpb["home_short"] = alpb["home_team"].apply(normalize_full_team)
alpb[["ar", "hr"]] = alpb["score"].apply(lambda s: pd.Series(parse_score(s)))

print(f"ALPB rows total: {len(alpb)}")

# Build maps we’ll use:
# 1) For strict date+teams matching
alpb_by_exact = defaultdict(list)  # (date, away_short, home_short) -> [alpb_index]
for idx, r in alpb.iterrows():
    d = r["date_only"]
    a = r["away_short"]
    h = r["home_short"]
    if pd.isna(d) or not isinstance(a, str) or not isinstance(h, str):
        continue
    alpb_by_exact[(d, a.strip(), h.strip())].append(idx)

# 2) For fuzzy date±5 days + team pair + score matching
alpb_by_pair = defaultdict(list)  # frozenset({a,h}) -> list of (idx, date, ar, hr)
for idx, r in alpb.iterrows():
    d = r["date_only"]
    a = r["away_short"]
    h = r["home_short"]
    if pd.isna(d) or not isinstance(a, str) or not isinstance(h, str):
        continue
    pair = frozenset([a.strip(), h.strip()])
    alpb_by_pair[pair].append((idx, d, r["ar"], r["hr"]))

print(f"Unique (date, away, home) keys in ALPB: {len(alpb_by_exact)}")
print(f"Unique team pairs in ALPB: {len(alpb_by_pair)}")

# ----------------- LOAD games FROM data.db -----------------

if not Path(DB_PATH).exists():
    raise FileNotFoundError(f"{DB_PATH} not found in current directory")

conn = sqlite3.connect(DB_PATH)
games = pd.read_sql_query("SELECT rowid AS _rowid, * FROM games", conn)

print(f"Games rows total: {len(games)}")
print("Sample seasonlabel/date from games:")
print(games[["seasonlabel", "date"]].head(10))

# Normalize games: date_only, short teams, score, and gamepk column
games["date_only"] = games.apply(
    lambda r: parse_games_date_no_year(r["date"], r["seasonlabel"]),
    axis=1,
)

games["away_short"] = games["away"].astype(str).str.strip()
games["home_short"] = games["home"].astype(str).str.strip()
games[["ar", "hr"]] = games["result"].apply(lambda s: pd.Series(parse_score(s)))

if "gamepk" not in games.columns:
    games["gamepk"] = None

# ----------------- PASS 1: strict match (same date + teams) -----------------

def strict_match_idx(row):
    d = row["date_only"]
    if pd.isna(d):
        return None
    a = row["away_short"]
    h = row["home_short"]
    if not isinstance(a, str) or not isinstance(h, str):
        return None
    a = a.strip()
    h = h.strip()

    key = (d, a, h)
    rev = (d, h, a)

    c1 = alpb_by_exact.get(key, [])
    c2 = alpb_by_exact.get(rev, [])

    if len(c1) == 1 and len(c2) == 0:
        return c1[0]
    if len(c2) == 1 and len(c1) == 0:
        return c2[0]
    return None


strict_matches = {}
for idx, row in games.iterrows():
    # Don’t overwrite an existing gamepk if you already ran something before
    if pd.notna(row.get("gamepk")) and str(row["gamepk"]).strip() != "":
        continue
    alpb_idx = strict_match_idx(row)
    if alpb_idx is not None:
        strict_matches[idx] = alpb_idx

# Assign STRICT matches
for gi, ai in strict_matches.items():
    games.at[gi, "gamepk"] = str(alpb.loc[ai, "gamepk"])

print(f"Strict matches (date + teams): {len(strict_matches)}")

# ----------------- PASS 2: fuzzy ±5 days + same opponents + same score -----------------

# Work only on games that still have no gamepk
unmatched_mask = games["gamepk"].isna() | (games["gamepk"].astype(str).str.strip() == "")
unmatched = games[unmatched_mask].copy()

game_candidates = defaultdict(list)  # game index -> list of alpb indices
alpb_candidates = defaultdict(list)  # alpb index -> list of game indices

for gi, grow in unmatched.iterrows():
    d_g = grow["date_only"]
    if pd.isna(d_g):
        continue

    a_g = grow["away_short"]
    h_g = grow["home_short"]
    ar_g = grow["ar"]
    hr_g = grow["hr"]

    if not isinstance(a_g, str) or not isinstance(h_g, str):
        continue
    if pd.isna(ar_g) or pd.isna(hr_g):
        # need scores for this fuzzy method
        continue

    a_g = a_g.strip()
    h_g = h_g.strip()
    pair = frozenset([a_g, h_g])

    for ai, d_a, ar_a, hr_a in alpb_by_pair.get(pair, []):
        if pd.isna(ar_a) or pd.isna(hr_a):
            continue
        # within 5 days
        if abs((d_a - d_g).days) > 5:
            continue
        # same score ignoring orientation
        if (ar_a == ar_g and hr_a == hr_g) or (ar_a == hr_g and hr_a == ar_g):
            game_candidates[gi].append(ai)
            alpb_candidates[ai].append(gi)

# Now pick only those pairs where:
# - game has exactly 1 candidate ALPB
# - ALPB game has exactly 1 candidate game
fuzzy_pairs = []
for gi, cand_list in game_candidates.items():
    if len(cand_list) != 1:
        continue
    ai = cand_list[0]
    if len(alpb_candidates[ai]) != 1:
        continue
    fuzzy_pairs.append((gi, ai))

print(f"Fuzzy candidate matches (unique both ways): {len(fuzzy_pairs)}")

# Assign FUZZY matches, but only to rows still lacking gamepk (safety)
fuzzy_applied = 0
for gi, ai in fuzzy_pairs:
    if pd.isna(games.at[gi, "gamepk"]) or str(games.at[gi, "gamepk"]).strip() == "":
        games.at[gi, "gamepk"] = str(alpb.loc[ai, "gamepk"])
        fuzzy_applied += 1

print(f"Fuzzy matches actually applied: {fuzzy_applied}")

total_new_matches = len(strict_matches) + fuzzy_applied
print(f"Total new matches from this run: {total_new_matches}")

# ----------------- WRITE BACK TO DB -----------------

cur = conn.cursor()

# Ensure column exists
try:
    cur.execute("ALTER TABLE games ADD COLUMN gamepk TEXT;")
    conn.commit()
    print("Added gamepk column to games table.")
except sqlite3.OperationalError as e:
    print("Skipping ALTER TABLE (probably already exists):", e)

# Write all non-null gamepk values back to DB
to_update = games[games["gamepk"].notna() & (games["gamepk"].astype(str).str.strip() != "")]
print(f"Total rows with gamepk to write back: {len(to_update)}")

for _, r in to_update.iterrows():
    cur.execute(
        "UPDATE games SET gamepk = ? WHERE rowid = ?;",
        (str(r["gamepk"]), int(r["_rowid"])),
    )

conn.commit()
conn.close()

print("Done.")
