# export_alpb_2025_players.py
#
# Reads /mnt/data/data.db and exports ALPB 2025 players to a CSV with:
#   name, team, position (always a specific 1–9 position: P/C/1B/2B/3B/SS/LF/CF/RF)
#
# If the DB has a broad position (e.g., IF, OF, IF/P), it assigns a RANDOM specific position
# within that broad group (e.g., IF -> one of 1B/2B/3B/SS, OF -> one of LF/CF/RF).
#
# Usage:
#   python export_alpb_2025_players.py
# Output:
#   ./alpb_2025_players.csv

import sqlite3
import random
import re
import csv
from pathlib import Path

DB_PATH = "data.db"
OUT_CSV = Path("alpb_2025_players.csv")

# Change this if you want different random assignments each run.
# Set to None for true randomness.
RANDOM_SEED = 42

INFIELD = ["1B", "2B", "3B", "SS"]
OUTFIELD = ["LF", "CF", "RF"]
ALL_9 = ["P", "C"] + INFIELD + OUTFIELD

# Exact, already-specific positions we accept as-is
SPECIFIC = set(ALL_9)

# Stuff we definitely don't want to export as "players"
STAFF_BAD_WORDS = (
    "COACH",
    "MANAGER",
    "TRAINER",
    "BULLPEN",
    "BENCH",
    "ASSISTANT",
    "UMPIRE",
)

def is_staff_like(position: str) -> bool:
    p = (position or "").strip().upper()
    if not p:
        return False
    return any(w in p for w in STAFF_BAD_WORDS) or p == "U"

def normalize_position(raw_pos: str) -> str:
    """
    Returns a specific 1–9 position code.
    """
    p = (raw_pos or "").strip().upper()
    p = re.sub(r"\s+", "", p)  # remove spaces like "IF / P" -> "IF/P"

    # Already specific
    if p in SPECIFIC:
        return p

    # Common broad buckets
    if p in ("IF", "INF", "INFIELD", "INFIELDERS"):
        return random.choice(INFIELD)
    if p in ("OF", "OUTFIELD", "OUTFIELDERS"):
        return random.choice(OUTFIELD)

    # Hybrids like IF/P, OF/IF, etc.
    if "/" in p:
        parts = [x for x in p.split("/") if x]
        pool = []
        for part in parts:
            if part in SPECIFIC:
                pool.append(part)
            elif part in ("IF", "INF", "INFIELD"):
                pool.extend(INFIELD)
            elif part in ("OF", "OUTFIELD"):
                pool.extend(OUTFIELD)
            elif part == "P":
                pool.append("P")
            elif part == "C":
                pool.append("C")

        pool = [x for x in pool if x in SPECIFIC]
        if pool:
            return random.choice(pool)

    # Anything else unknown -> pick any of the 9
    return random.choice(ALL_9)

def main():
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    # Pull from players table:
    # season, team, roster_category, roster_player_name, roster_position
    cur.execute(
        """
        SELECT
            roster_player_name,
            team,
            roster_position,
            roster_category
        FROM players
        WHERE season = 'ALPB- 2025'
        """
    )

    rows = cur.fetchall()
    con.close()

    # Filter out staff + empty names, then dedupe on (name, team)
    seen = set()
    out_rows = []

    for name, team, pos, cat in rows:
        name = (name or "").strip()
        team = (team or "").strip()
        pos = (pos or "").strip()
        cat = (cat or "").strip()

        if not name or not team:
            continue

        # Exclude staff category and staff-like positions
        if cat.upper() == "STAFF":
            continue
        if is_staff_like(pos):
            continue

        key = (name.lower(), team.lower())
        if key in seen:
            continue
        seen.add(key)

        final_pos = normalize_position(pos)
        out_rows.append((name, team, final_pos))

    # Write CSV
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "team", "position"])
        w.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows -> {OUT_CSV.resolve()}")

if __name__ == "__main__":
    main()