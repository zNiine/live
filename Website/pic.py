#!/usr/bin/env python3
import sqlite3
import logging
from pprint import pprint

# --- config -------------------------------------------------------------

DB_PATH = "data.db"
PLAYER_ID = 1745941  # the one you asked about

logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# If you want to mimic your real filter, replace this with your app's value.
SEASON_FILTER_PLAYERS = "1=1"


# --- helpers ------------------------------------------------------------

def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def print_table_columns(conn: sqlite3.Connection, table: str):
    logger.info("---- PRAGMA table_info(%s) ----", table)
    try:
        rows = conn.execute(f"PRAGMA table_info({table});").fetchall()
        for r in rows:
            # PRAGMA table_info columns: cid, name, type, notnull, dflt_value, pk
            logger.info("  %s  %s  %s", r["cid"], r["name"], r["type"])
    except Exception as e:
        logger.error("Error reading table_info(%s): %s", table, e)


# --- core debug logic ---------------------------------------------------

def debug_player_profile(conn: sqlite3.Connection, player_id: int | str):
    player_id_str = str(player_id)
    logger.info("=== Debugging player_id=%s ===", player_id_str)

    # 1) Show schema for the three relevant tables
    for t in ("batters", "pitchers", "players"):
        print_table_columns(conn, t)

    # 2) Check if there are rows in pitchers/batters
    logger.info("---- Checking pitchers table for player_id=%s ----", player_id_str)
    pitch_rows = conn.execute(
        """
        SELECT *
        FROM pitchers
        WHERE player_id = ?
          AND {filter}
        LIMIT 10;
        """.format(filter=SEASON_FILTER_PLAYERS),
        (player_id_str,),
    ).fetchall()
    logger.info("Found %d rows in pitchers", len(pitch_rows))
    if pitch_rows:
        logger.info("Sample pitcher row:")
        pprint(dict(pitch_rows[0]))

    logger.info("---- Checking batters table for player_id=%s ----", player_id_str)
    bat_rows = conn.execute(
        """
        SELECT *
        FROM batters
        WHERE player_id = ?
          AND {filter}
        LIMIT 10;
        """.format(filter=SEASON_FILTER_PLAYERS),
        (player_id_str,),
    ).fetchall()
    logger.info("Found %d rows in batters", len(bat_rows))
    if bat_rows:
        logger.info("Sample batter row:")
        pprint(dict(bat_rows[0]))

    # 3) Classify as pitcher/batter like your function
    if pitch_rows:
        player_type = "pitcher"
        table = "pitchers"
    else:
        player_type = "batter"
        table = "batters"

    logger.info("Classified player %s as %s (table=%s)", player_id_str, player_type, table)

    # 4) Identity row (from pitchers/batters)
    ident_sql = f"""
    SELECT
        season,
        season_id,
        team,
        team_id,
        player_id,
        player
    FROM {table}
    WHERE player_id = ?
      AND {SEASON_FILTER_PLAYERS}
    ORDER BY season_id DESC
    LIMIT 1;
    """
    ident_row = conn.execute(ident_sql, (player_id_str,)).fetchone()
    if not ident_row:
        logger.warning("No identity row found in %s for player_id=%s", table, player_id_str)
        return

    identity = dict(ident_row)
    logger.info("---- Identity row (from %s) ----", table)
    pprint(identity)

    primary_team_id = identity.get("team_id")
    player_name = identity.get("player")
    logger.info("primary_team_id=%r, player_name=%r", primary_team_id, player_name)

    # 5) Try to pull profile from players table via player_url
    playerid_pattern = f"%playerid={player_id_str}%"
    logger.info("---- Searching players table by player_url LIKE %r ----", playerid_pattern)

    profile_sql = """
    SELECT *
    FROM players
    WHERE player_url LIKE ?
    ORDER BY season_id DESC
    LIMIT 5;
    """
    profile_rows = conn.execute(profile_sql, (playerid_pattern,)).fetchall()
    logger.info("Found %d candidate rows by player_url", len(profile_rows))
    for idx, row in enumerate(profile_rows):
        logger.info("Candidate row #%d:", idx + 1)
        d = dict(row)
        # Show some key fields if they exist
        for k in ("season", "season_id", "team", "team_id", "roster_player_name", "player_url", "profile_photo_path"):
            if k in d:
                logger.info("  %s = %r", k, d[k])

    profile_row = profile_rows[0] if profile_rows else None

    # 6) If no row, try fallback by name + team_id
    if not profile_row and primary_team_id is not None and player_name:
        logger.info("No URL-based profile; trying fallback by roster_player_name + team_id")
        fallback_sql = """
        SELECT *
        FROM players
        WHERE roster_player_name = ?
          AND team_id = ?
        ORDER BY season_id DESC
        LIMIT 5;
        """
        fb_rows = conn.execute(fallback_sql, (player_name, primary_team_id)).fetchall()
        logger.info("Found %d fallback rows", len(fb_rows))
        for idx, row in enumerate(fb_rows):
            logger.info("Fallback row #%d:", idx + 1)
            d = dict(row)
            for k in ("season", "season_id", "team", "team_id", "roster_player_name", "player_url", "profile_photo_path"):
                if k in d:
                    logger.info("  %s = %r", k, d[k])
        profile_row = fb_rows[0] if fb_rows else None
    elif not profile_row:
        logger.info("No URL-based profile and no valid primary_team_id/player_name for fallback")

    if not profile_row:
        logger.warning("Still no profile row found in players table at all. This alone would give profile_picture=None.")
        return

    profile = dict(profile_row)
    raw_photo_path = profile.get("profile_photo_path")
    logger.info("Raw profile_photo_path from DB: %r", raw_photo_path)

    # 7) Apply the same normalization logic you use in your app
    normalized = raw_photo_path
    if normalized:
        normalized = normalized.replace("\\", "/")
        if "nophoto" in normalized.lower():
            logger.info("profile_photo_path contains 'nophoto' -> treating as None")
            normalized = None

    logger.info("Normalized profile_photo_path that your code would return: %r", normalized)

    # Show final profile subset
    logger.info("---- Final profile subset ----")
    for k in ("season", "season_id", "team", "team_id", "roster_player_name", "player_url", "profile_photo_path"):
        if k in profile:
            logger.info("  %s = %r", k, profile[k])

    logger.info("=== Debug complete ===")


# --- main ---------------------------------------------------------------

if __name__ == "__main__":
    conn = connect(DB_PATH)
    try:
        debug_player_profile(conn, PLAYER_ID)
    finally:
        conn.close()
