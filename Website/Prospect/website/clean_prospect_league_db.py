
import sqlite3
import shutil
import re
from pathlib import Path

DB_PATH = Path("data.db")   # change if needed
MAKE_BACKUP = True

INVALID_TEAMS = {
    "Henderson Flash",
    "Hoptown Hoppers",
    "Fulton Railroaders",
    "Paducah Chiefs",
    "Franklin Duelers",
    "Louisville Jockeys",
    "Owensboro RiverDawgs",
    "Madisonville Miners",
    "Muhlenberg County Stallions",
    "Bowling Green Pistons",
    "Clarksville WhirlyBirdz",
}

# Exact alias -> canonical team
EXACT_MAP = {
    # Chillicothe
    "Chillicothe Paints": "Chillicothe Paints",
    "Chillicothe": "Chillicothe Paints",
    "Chill": "Chillicothe Paints",

    # Cape
    "Cape": "Cape Catfish",
    "Cape Catfish": "Cape Catfish",

    # REX / Terre Haute
    "Terre Haute": "REX Baseball",
    "Terre Haute REX": "REX Baseball",
    "Terre Haute Rex": "REX Baseball",
    "REX": "REX Baseball",
    "REX Baseball": "REX Baseball",

    # Illinois Valley
    "Illinois Valley": "Illinois Valley Pistol Shrimp",
    "Illinois Valley Pist": "Illinois Valley Pistol Shrimp",
    "Illinois Valley Pistol Shrimp": "Illinois Valley Pistol Shrimp",

    # Thrillville
    "Thrillville Thrillbi": "Thrillville Thrillbillies",
    "Thrillville Thrillbillies": "Thrillville Thrillbillies",

    # Clinton
    "Clinton": "Clinton LumberKings",
    "Clinton LumberKings": "Clinton LumberKings",

    # Slippery Rock
    "Slippery Rock": "Slippery Rock Sliders",
    "Slip Rock": "Slippery Rock Sliders",
    "Slippery Rock Sliders": "Slippery Rock Sliders",

    # Danville
    "Danville": "Danville Dans",
    "Danville Dan": "Danville Dans",
    "Danville Dans": "Danville Dans",

    # Quincy
    "Quincy Doggy Paddler": "Quincy Doggy Paddlers",
    "Quincy Doggy Paddlers": "Quincy Doggy Paddlers",
    "Quincy Baseball Club": "Quincy Doggy Paddlers",
    "Quincy Gems": "Quincy Gems",
    "Quincy": "Quincy Gems",

    # WV
    "West Virginia": "West Virginia Miners",
    "West Virginia Miners": "West Virginia Miners",

    # Lorain
    "Lorain County": "Lorain County Ironmen",
    "Lorain County Ironmen": "Lorain County Ironmen",

    # Nashville
    "Nashville": "Nashville Outlaws",
    "Nashville Outlaws": "Nashville Outlaws",

    # Lafayette
    "Lafayette": "Lafayette Aviators",
    "Lafayette Aviators": "Lafayette Aviators",

    # North Coast
    "NorthCoast": "North Coast Knights",
    "North Coast Knights": "North Coast Knights",

    # Dubois
    "Dubois": "Dubois County Bombers",
    "Dubois County": "Dubois County Bombers",
    "Dubois County Bomber": "Dubois County Bombers",
    "Dubois County Bombers": "Dubois County Bombers",

    # Kokomo
    "Kokomo": "Kokomo Jackrabbits",
    "Kokomo Jackrabbits": "Kokomo Jackrabbits",

    # Richmond
    "Richmond": "Richmond RiverRats",
    "Richmond River Rats": "Richmond RiverRats",
    "Richmond RiverRats": "Richmond RiverRats",

    # Butler
    "Butler": "Butler BlueSox",
    "Butler Blue Sox": "Butler BlueSox",
    "Butler BlueSox": "Butler BlueSox",

    # Johnstown
    "Johnstown Mill": "Johnstown Mill Rats",
    "Johnstown Mill Rats": "Johnstown Mill Rats",

    # Alton
    "Alton": "Alton River Dragons",
    "Alton River Dragons": "Alton River Dragons",

    # Jamestown
    "Jamestown": "Jamestown Jammers",
    "Jamestown Jammers": "Jamestown Jammers",

    # exact self-maps / common teams that sometimes appear concatenated in profile_team
    "Burlington Bees": "Burlington Bees",
    "Normal": "Normal CornBelters",
    "Normal CornBelters": "Normal CornBelters",
    "Jackson Rockabillys": "Jackson Rockabillys",
    "Full Count Rhythm": "Full Count Rhythm",
    "East": "East",
    "West": "West",
    "East All Stars": "East All Stars",
    "West All Stars": "West All Stars",
    "East Division": "East Division",
    "West Division": "West Division",

    # explicit teams
    "Champion City Kings": "Champion City Half Trax",
    "Champion City Half Trax": "Champion City Half Trax",
    "Hannibal Hoots": "O'Fallon Hoots",
    "OFallon Hoots": "O'Fallon Hoots",
    "O'Fallon Hoots": "O'Fallon Hoots",
    "Hannibal Cavemen": "Hannibal Cavemen",
    "DeKalb County Liners": "DeKalb County Liners",
    "Dekalb County": "DeKalb County Liners",

    # conference placeholders to remove
    "Eastern Conference": None,
    "Western Conference": None,
}

# Longest-first matching helps with concatenated values like "Cape CatfishCape"
KNOWN_ALIASES = sorted(EXACT_MAP.keys(), key=len, reverse=True)

TEAM_COLUMNS = {
    "batters": ["team", "opponent"],
    "pitchers": ["team", "opponent"],
    "games": ["away", "home"],
    "players": ["team", "profile_team"],
}

SEASON_COLUMNS = {
    "batters": "season",
    "pitchers": "season",
    "games": "seasonlabel",
    "players": "season",
}

def extract_year(text):
    if not text:
        return None
    m = re.search(r"(20\d{2})", str(text))
    return int(m.group(1)) if m else None

def strip_at_prefix(value):
    if value is None:
        return "", False
    value = str(value).strip()
    had_at = value.startswith("@")
    if had_at:
        value = value[1:].strip()
    return value, had_at

def restore_at_prefix(value, had_at):
    if value is None:
        return None
    return f"@{value}" if had_at else value

def canonicalize_team(raw_value, season_text=None):
    """
    Returns:
      canonical team string,
      None if the row should be removed,
      original raw_value if no change applies
    """
    if raw_value is None:
        return None

    original = str(raw_value)
    value, had_at = strip_at_prefix(original)
    if not value:
        return original

    year = extract_year(season_text)

    # Remove exact invalid teams
    if value in INVALID_TEAMS:
        return None

    # Exact simple mappings
    if value in EXACT_MAP:
        mapped = EXACT_MAP[value]
        return restore_at_prefix(mapped, had_at) if mapped is not None else None

    # Season-aware ambiguous cases
    if value in {"Springfield", "Spring", "Springfield Lucky Ho", "Springfield Lucky Horseshoes", "Springfield Sliders"}:
        if year is not None and year <= 2021:
            mapped = "Springfield Sliders"
        else:
            mapped = "Springfield Lucky Horseshoes"
        return restore_at_prefix(mapped, had_at)

    if value == "Champion City":
        return restore_at_prefix("Champion City Half Trax", had_at)

    if value == "Hannibal":
        if year in {2018, 2019}:
            mapped = "O'Fallon Hoots"
        else:
            mapped = "Hannibal Cavemen"
        return restore_at_prefix(mapped, had_at)

    if value in {"DuPage", "Dupage", "Dupage Dragons", "DuPage Dragons", "DuPage Drones", "DuPage Pistol Shrimp"}:
        if year in {2009, 2010}:
            mapped = "DuPage Dragons"
        elif year == 2016:
            mapped = "DuPage Drones"
        elif year is not None and year >= 2019:
            # leave 2019 DuPage Pistol Shrimp separate from Illinois Valley
            mapped = "DuPage Pistol Shrimp"
        else:
            # if ambiguous and no year, keep as-is
            mapped = value
        return restore_at_prefix(mapped, had_at)

    # Handle concatenated profile_team strings like "Cape CatfishCape"
    for alias in KNOWN_ALIASES:
        if alias in value:
            mapped = EXACT_MAP[alias]
            return restore_at_prefix(mapped, had_at) if mapped is not None else None

    # More concatenated/ambiguous season-aware fallback
    if "Springfield" in value or value.startswith("Spring"):
        return canonicalize_team("Springfield", season_text)
    if "Champion City" in value:
        return restore_at_prefix("Champion City Half Trax", had_at)
    if "Hannibal" in value:
        return canonicalize_team("Hannibal", season_text)
    if "DuPage" in value or "Dupage" in value:
        return canonicalize_team("DuPage", season_text)

    return original

def row_should_be_deleted(row_dict, table):
    """
    Delete the whole row if any team-like field in that row belongs to an invalid/non-league team
    or is an explicit conference placeholder that should be removed.
    """
    season_text = row_dict.get(SEASON_COLUMNS[table])
    for col in TEAM_COLUMNS[table]:
        val = row_dict.get(col)
        if val is None:
            continue
        value, _ = strip_at_prefix(val)
        if value in INVALID_TEAMS:
            return True
        if value in {"Eastern Conference", "Western Conference"}:
            return True
    return False

def main():
    db_path = DB_PATH.resolve()
    if MAKE_BACKUP:
        backup_path = db_path.with_suffix(db_path.suffix + ".bak")
        shutil.copy2(db_path, backup_path)
        print(f"Backup created: {backup_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    deleted_counts = {}
    updated_counts = {}

    for table, cols in TEAM_COLUMNS.items():
        season_col = SEASON_COLUMNS[table]
        cur.execute(f'SELECT rowid, * FROM "{table}"')
        rows = cur.fetchall()

        deleted = 0
        updated = 0

        for row in rows:
            rowid = row["rowid"]
            row_dict = dict(row)
            season_text = row_dict.get(season_col)

            if row_should_be_deleted(row_dict, table):
                cur.execute(f'DELETE FROM "{table}" WHERE rowid = ?', (rowid,))
                deleted += 1
                continue

            set_parts = []
            params = []

            for col in cols:
                old_val = row_dict.get(col)
                new_val = canonicalize_team(old_val, season_text)

                # If canonicalization says remove row, drop the whole row
                if new_val is None:
                    cur.execute(f'DELETE FROM "{table}" WHERE rowid = ?', (rowid,))
                    deleted += 1
                    set_parts = None
                    break

                if new_val != old_val:
                    set_parts.append(f'"{col}" = ?')
                    params.append(new_val)

            if set_parts:
                params.append(rowid)
                cur.execute(
                    f'UPDATE "{table}" SET {", ".join(set_parts)} WHERE rowid = ?',
                    params
                )
                updated += 1

        deleted_counts[table] = deleted
        updated_counts[table] = updated

    # players.profile_team is redundant in this DB and often contains malformed concatenated values.
    # After team normalization, make profile_team match team whenever profile_team is populated.
    cur.execute("""
        UPDATE players
        SET profile_team = team
        WHERE profile_team IS NOT NULL
          AND TRIM(profile_team) <> ''
          AND team IS NOT NULL
          AND TRIM(team) <> ''
          AND profile_team <> team
    """)
    players_profile_team_fixed = cur.rowcount

    conn.commit()

    print("\nDone.")
    print("Deleted rows:")
    for table, count in deleted_counts.items():
        print(f"  {table}: {count}")

    print("Updated rows:")
    for table, count in updated_counts.items():
        print(f"  {table}: {count}")
    print(f"  players.profile_team forced to players.team: {players_profile_team_fixed}")

    # Quick post-clean audit
    print("\nPost-clean distinct team values:")
    for table, cols in TEAM_COLUMNS.items():
        for col in cols:
            cur.execute(f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL AND TRIM("{col}") <> "" ORDER BY 1')
            vals = [r[0] for r in cur.fetchall()]
            print(f"\n{table}.{col} ({len(vals)})")
            for v in vals:
                print(" ", v)

    conn.close()

if __name__ == "__main__":
    main()
