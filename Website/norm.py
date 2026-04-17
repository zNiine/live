import os
import sqlite3
import logging
from dataclasses import dataclass

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

# If True, script will ONLY print what it *would* change and NOT commit.
DRY_RUN = False

# Path to your SQLite db (same pattern you used in app.py)
DB_PATH = os.path.join(os.path.dirname(__file__), "data.db")

# Map any "raw" team string -> canonical name
# You can extend this as needed.
TEAM_NORMALIZATION = {
    # York
    "York Revolution": "York",
    "York": "York",

    # Long Island
    "Long Island Ducks": "Long Island",
    "L Island": "Long Island",
    "LI Ducks": "Long Island",
    "Long Island": "Long Island",

    # Lancaster
    "Lancaster Barnstormers": "Lancaster",
    "Barnstormers": "Lancaster",
    "Lancaster": "Lancaster",

    # Somerset
    "Somerset Patriots": "Somerset",
    "Patriots": "Somerset",
    "Somerset": "Somerset",

    # Sugar Land
    "Sugar Land Skeeters": "Sugar Land",
    "Skeeters": "Sugar Land",
    "Sugar Land": "Sugar Land",

    # Bridgeport
    "Bridgeport Bluefish": "Bridgeport",
    "Bluefish": "Bridgeport",
    "Bridgeport": "Bridgeport",

    # Southern Maryland
    "Southern Maryland Blue Crabs": "So. Maryland",
    "Southern Maryland": "So. Maryland",
    "So. Maryland Blue Crabs": "So. Maryland",
    "So. Maryland": "So. Maryland",
    "SMD": "So. Maryland",

    # Road Warriors
    "Road Warriors": "Road Warriors",
    "RW": "Road Warriors",

    # High Point
    "High Point Rockers": "High Point",
    "High Point": "High Point",

    # Staten Island
    "Staten Island FerryHawks": "Staten Island",
    "FerryHawks": "Staten Island",
    "Staten Island": "Staten Island",

    # Gastonia
    "Gastonia Honey Hunters": "Gastonia",
    "Honey Hunters": "Gastonia",
    "Gastonia": "Gastonia",

    # Hagerstown
    "Hagerstown Flying Boxcars": "Hagerstown",
    "Flying Boxcars": "Hagerstown",
    "Hagerstown": "Hagerstown",

    "Kentucky Wild Health Genomes": "Kentucky",
    "Wild Health Genomes": "Kentucky",
    "Kentucky": "Kentucky",

    # Spire City
    "Spire City Ghost Hounds": "Spire City",
    "Ghost Hounds": "Spire City",
    "Spire City": "Spire City",

    # Add any other aliases you encounter here...
}

# Tables / columns to normalize.
# We'll check columns actually exist before touching them.
TARGETS = [
    ("batters",  "team"),
    ("batters",  "opponent"),
    ("pitchers", "team"),
    ("pitchers", "opponent"),     # safe if absent; we check schema
    ("games",    "home"),
    ("games",    "away"),
    ("players",  "team"),
    ("players",  "roster_team"),
]

# ------------------------------------------------------------
# Logging
# ------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("normalize_teams")

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
import re

def normalize_team_name(raw: str | None) -> str | None:
    """
    Trim whitespace, strip common prefixes like '@', 'vs', 'at',
    then apply TEAM_NORMALIZATION mapping.
    If we don't know the name, just return the cleaned value.
    """
    if raw is None:
        return None

    s = raw.strip()
    if not s:
        return s

    # Strip leading @ or similar markers
    # e.g. "@Bridgeport" -> "Bridgeport"
    #      "vs Bridgeport" -> "Bridgeport"
    #      "at High Point" -> "High Point"
    s = re.sub(r"^[@\s]+", "", s)  # remove leading @ and spaces

    # Also handle common textual prefixes
    s = re.sub(r"^(vs\.?|v\.?|at)\s+", "", s, flags=re.IGNORECASE)

    # Now map via the canonical dict
    return TEAM_NORMALIZATION.get(s, s)


def table_has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    cur = conn.execute(f"PRAGMA table_info({table})")
    for row in cur.fetchall():
        if row[1].lower() == column.lower():
            return True
    return False


@dataclass
class ColumnStats:
    table: str
    column: str
    total: int = 0
    changed: int = 0
    distinct_before: int = 0
    distinct_after: int = 0


def normalize_column(conn: sqlite3.Connection, table: str, column: str) -> ColumnStats:
    """
    For a given table.column, read all non-NULL values,
    normalize them via normalize_team_name, and UPDATE rows that change.
    Uses rowid to avoid touching rows unnecessarily.
    """
    stats = ColumnStats(table=table, column=column)

    if not table_has_column(conn, table, column):
        logger.info("Skipping %s.%s (column does not exist)", table, column)
        return stats

    logger.info("Normalizing %s.%s ...", table, column)

    # Collect distinct values before
    cur = conn.execute(f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL")
    distinct_before = {row[0] for row in cur.fetchall()}
    stats.distinct_before = len(distinct_before)
    logger.info("  Distinct values BEFORE: %d", stats.distinct_before)

    # Now scan row-by-row
    cur = conn.execute(f"SELECT rowid, {column} FROM {table} WHERE {column} IS NOT NULL")
    rows = cur.fetchall()
    stats.total = len(rows)
    logger.info("  Rows with non-NULL %s: %d", column, stats.total)

    updates = []
    for rowid, raw_val in rows:
        new_val = normalize_team_name(raw_val)
        # Only update when it actually changes (including trimming)
        if new_val != raw_val:
            updates.append((new_val, rowid))

    stats.changed = len(updates)
    logger.info("  Rows that will change: %d", stats.changed)

    if not DRY_RUN and updates:
        # Use a transaction for speed and consistency
        with conn:
            conn.executemany(
                f"UPDATE {table} SET {column} = ? WHERE rowid = ?",
                updates,
            )

    # Distinct values AFTER (if not dry run, read from table; otherwise, simulate)
    if not DRY_RUN:
        cur = conn.execute(f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL")
        distinct_after = {row[0] for row in cur.fetchall()}
    else:
        # simulate what they’ll look like after
        distinct_after = {normalize_team_name(v) for v in distinct_before if v is not None}

    stats.distinct_after = len(distinct_after)
    logger.info("  Distinct values AFTER:  %d", stats.distinct_after)

    # Log some mapping samples to help you extend TEAM_NORMALIZATION if needed
    logger.info("  Sample raw -> normalized mappings:")
    for idx, v in enumerate(sorted(distinct_before)[:15]):
        logger.info("    %r -> %r", v, normalize_team_name(v))
    if len(distinct_before) > 15:
        logger.info("    ... (%d more)", len(distinct_before) - 15)

    return stats

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    logger.info("Opening DB at %s", DB_PATH)
    if DRY_RUN:
        logger.info("DRY_RUN is TRUE – no changes will be committed.")

    conn = sqlite3.connect(DB_PATH)

    all_stats: list[ColumnStats] = []

    try:
        for table, column in TARGETS:
            stats = normalize_column(conn, table, column)
            all_stats.append(stats)

        if not DRY_RUN:
            conn.commit()
            logger.info("All changes committed.")
        else:
            logger.info("Dry run completed – no changes were written.")
    finally:
        conn.close()
        logger.info("Connection closed.")

    # Summary
    logger.info("---- SUMMARY ----")
    for st in all_stats:
        if st.total == 0 and st.distinct_before == 0:
            continue
        logger.info(
            "%s.%s: total=%d, changed=%d, distinct_before=%d, distinct_after=%d",
            st.table,
            st.column,
            st.total,
            st.changed,
            st.distinct_before,
            st.distinct_after,
        )


if __name__ == "__main__":
    main()
