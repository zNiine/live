import os
import sqlite3
import logging
import re
from datetime import datetime
import json
from flask import Flask, jsonify, g, request, send_from_directory
from flask_cors import CORS
import threading
import time
from datetime import datetime, timedelta
from collections import defaultdict

# ---------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# NOTE: we are using data.db – unchanged
DB_PATH = os.path.join(os.path.dirname(__file__), "data.db")
logger.debug("Using DB_PATH=%s", DB_PATH)

# TrackMan database
TM_DB_PATH = os.path.join(os.path.dirname(__file__), "tm.db")
logger.debug("Using TM_DB_PATH=%s", TM_DB_PATH)


# ---------------------------------------------------------------------------
# TrackMan module — session-aware ingestion, ML inference, API endpoints
# ---------------------------------------------------------------------------
from trackman.db import run_migrations
from trackman.models import load_models
from trackman.routes import trackman_bp
from trackman.auth import auth_bp

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "alpb-trackman-secret-key-change-in-prod")
run_migrations()   # additive schema upgrade; safe on existing tm.db
load_models()      # loads pitch-type + in-play models if present in models/
CORS(app, supports_credentials=True)
app.register_blueprint(trackman_bp)
app.register_blueprint(auth_bp)
app.logger.setLevel(logging.DEBUG)

# Serve HTML from same origin so fetch to /api/* is same-origin (no CORS issues)
_web_root = os.path.dirname(os.path.abspath(__file__))


@app.route("/dong.html")
def serve_dong_html():
    return send_from_directory(_web_root, "dong.html")

@app.route("/live.html")
def serve_live_html():
    return send_from_directory(_web_root, "live.html")

@app.route("/live939.html")
def serve_live939_html():
    return send_from_directory(_web_root, "live939.html")

# --- helpers / config ----------------------------------------------------

SEASON_FILTER_GAMES = """
seasonlabel NOT LIKE '%pre%'
  AND seasonlabel NOT LIKE '%Pre%'
  AND seasonlabel NOT LIKE '%all%'
  AND seasonlabel NOT LIKE '%scrimmage%'
  AND seasonlabel NOT LIKE '%spring%'
  AND seasonlabel NOT LIKE '%Spring%'
"""

SEASON_FILTER_PLAYERS = """
season NOT LIKE '%pre%'
  AND season NOT LIKE '%Pre%'
  AND season NOT LIKE '%all%'
  AND season NOT LIKE '%scrimmage%'
  AND season NOT LIKE '%spring%'
  AND season NOT LIKE '%Spring%'
"""

BATTER_STATS = {
    "h": "Hits",
    "hr": "Home Runs",
    "r": "Runs",
    "rbi": "RBI",
    "sb": "Stolen Bases",
    "bb": "Walks",
    "so": "Strikeouts",
    "ab": "At Bats",
    "col_2b": "Doubles",
    "col_3b": "Triples",
    "avg": "AVG",
    "obp": "OBP",
    "ops": "OPS",
    "slg": "SLG",
}

PITCHER_STATS = {
    "so": "Strikeouts",
    "sv": "Saves",
    "bf": "Batters Faced",
    "ip": "Innings Pitched",
    "h": "Hits Allowed",
    "r": "Runs Allowed",
    "er": "Earned Runs",
    "bb": "Walks",
    "era": "ERA",
    "whp": "WHIP",
    "oavg": "Opp AVG",
    "oobp": "Opp OBP",
    "oslg": "Opp SLG",
}

RATE_STATS = {
    "avg",
    "obp",
    "ops",
    "slg",
    "era",
    "whp",
    "oavg",
    "oobp",
    "oslg",
}


def get_db():
    if "db" not in g:
        logger.debug("Opening SQLite connection to %s", DB_PATH)
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(exc):
    db = g.pop("db", None)
    if db is not None:
        logger.debug("Closing SQLite connection")
        db.close()


def ensure_season_label_table(conn):
    """Create and populate season_id_to_label from batters (season_id, season) for pointstreak_fielding labels."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS season_id_to_label (
            seasonid TEXT PRIMARY KEY,
            season_label TEXT
        )
    """)
    try:
        conn.execute("""
            INSERT OR REPLACE INTO season_id_to_label (seasonid, season_label)
            SELECT DISTINCT CAST(season_id AS TEXT), season
            FROM batters
            WHERE season_id IS NOT NULL AND season IS NOT NULL AND TRIM(season) != ''
        """)
        conn.commit()
    except Exception as e:
        logger.debug("Populate season_id_to_label: %s", e)


# Map legacy / short names to canonical names so
# games.home / games.away align with batters.team / batters.opponent
TEAM_ALIASES = {
    "L Island": "Long Island",
    "Long Island Ducks": "Long Island",
    "RW": "Road Warriors",
    "Road Warriors": "Road Warriors",
    "SMD": "So. Maryland",
    "So. Maryland": "So. Maryland",
    # add / tweak as needed when you see weird keys in logs
}


def normalize_team(name: str | None) -> str | None:
    if not name:
        return None
    name = name.strip()

    # Strip leading '@' used for "at" markers in some logs
    if name.startswith("@"):
        name = name[1:].strip()

    # Apply alias mapping
    return TEAM_ALIASES.get(name, name)


# --- home-page helpers ---------------------------------------------------

def _apply_regular_season_filter(where_clauses, season_col: str):
    """
    Modify where_clauses so we exclude postseason labels:
    anything with 'World' or 'Play' in the season name.
    """
    where_clauses.append(f"{season_col} NOT LIKE '%World%'")
    where_clauses.append(f"{season_col} NOT LIKE '%Play%'")


def get_team_records(conn, season_label=None, regular_only=False):
    """
    Compute W/L records for each team.
    If season_label is provided (and not "all"), restrict to that season.
    If regular_only=True, include only seasons where the name does NOT
    contain 'World' or 'Play' (i.e., regular season only).
    """
    logger.debug(
        "Computing team records (season=%r, regular_only=%r)",
        season_label,
        regular_only,
    )

    where_clauses = [SEASON_FILTER_GAMES]
    params = []

    # Regular-season-only filter (no World Series / Playoffs)
    if regular_only:
        _apply_regular_season_filter(where_clauses, "seasonlabel")

    if season_label and season_label.lower() != "all":
        where_clauses.append("seasonlabel = ?")
        params.append(season_label)

    where_sql = " AND ".join(where_clauses)

    sql = f"""
    WITH filtered_games AS (
        SELECT *
        FROM games
        WHERE {where_sql}
    ),
    scores AS (
        SELECT
            gameid,
            away,
            home,
            CAST(substr(result, 1, instr(result, '-') - 1) AS INTEGER) AS away_score,
            CAST(substr(result, instr(result, '-') + 1) AS INTEGER) AS home_score
        FROM filtered_games
        WHERE result LIKE '%-%'
    ),
    home_games AS (
        SELECT
            home AS team,
            CASE WHEN home_score > away_score THEN 1 ELSE 0 END AS wins,
            CASE WHEN home_score < away_score THEN 1 ELSE 0 END AS losses
        FROM scores
    ),
    away_games AS (
        SELECT
            away AS team,
            CASE WHEN away_score > home_score THEN 1 ELSE 0 END AS wins,
            CASE WHEN away_score < home_score THEN 1 ELSE 0 END AS losses
        FROM scores
    ),
    all_games AS (
        SELECT * FROM home_games
        UNION ALL
        SELECT * FROM away_games
    )
    SELECT
        team,
        SUM(wins) AS wins,
        SUM(losses) AS losses,
        ROUND(
            CAST(SUM(wins) AS REAL) /
            NULLIF(SUM(wins) + SUM(losses), 0),
            3
        ) AS win_pct
    FROM all_games
    GROUP BY team
    ORDER BY win_pct DESC, wins DESC, team ASC;
    """

    cur = conn.execute(sql, params)
    rows = [dict(row) for row in cur.fetchall()]
    logger.debug(
        "Team records computed for %d teams (season=%r, regular_only=%r)",
        len(rows),
        season_label,
        regular_only,
    )
    return rows


def get_totals(conn, season_label=None, regular_only=False):
    """
    Compute league totals: games, runs, HR, SO.
    If season_label is provided (and not "all"), restrict to that season.
    If regular_only=True, exclude seasons whose name contains 'World' or 'Play'.
    """
    logger.debug(
        "Computing league totals (games, runs, HR, SO) season=%r regular_only=%r",
        season_label,
        regular_only,
    )

    # Games / runs from games table
    where_games = [SEASON_FILTER_GAMES]
    games_params = []

    if regular_only:
        _apply_regular_season_filter(where_games, "seasonlabel")

    if season_label and season_label.lower() != "all":
        where_games.append("seasonlabel = ?")
        games_params.append(season_label)
    where_games_sql = " AND ".join(where_games)

    games_sql = f"""
    WITH filtered_games AS (
        SELECT *
        FROM games
        WHERE {where_games_sql}
    ),
    scores AS (
        SELECT
            CAST(substr(result, 1, instr(result, '-') - 1) AS INTEGER) AS away_score,
            CAST(substr(result, instr(result, '-') + 1) AS INTEGER) AS home_score
        FROM filtered_games
        WHERE result LIKE '%-%'
    )
    SELECT
        COUNT(*) AS total_games,
        SUM(away_score + home_score) AS total_runs
    FROM scores;
    """
    g_row = conn.execute(games_sql, games_params).fetchone()
    total_games = g_row["total_games"] or 0
    total_runs = g_row["total_runs"] or 0

    # Batting totals (HR) from batters table
    where_batters = [SEASON_FILTER_PLAYERS]
    bat_params = []

    if regular_only:
        _apply_regular_season_filter(where_batters, "season")

    if season_label and season_label.lower() != "all":
        where_batters.append("season = ?")
        bat_params.append(season_label)
    where_batters_sql = " AND ".join(where_batters)

    hr_sql = f"""
    SELECT
        SUM(CAST(NULLIF(hr, '') AS INTEGER)) AS total_home_runs
    FROM batters
    WHERE {where_batters_sql};
    """
    hr_row = conn.execute(hr_sql, bat_params).fetchone()
    total_hr = hr_row["total_home_runs"] or 0

    # Pitching totals (SO) from pitchers table
    where_pitchers = [SEASON_FILTER_PLAYERS]
    pit_params = []

    if regular_only:
        _apply_regular_season_filter(where_pitchers, "season")

    if season_label and season_label.lower() != "all":
        where_pitchers.append("season = ?")
        pit_params.append(season_label)
    where_pitchers_sql = " AND ".join(where_pitchers)

    so_sql = f"""
    SELECT
        SUM(CAST(NULLIF(so, '') AS INTEGER)) AS total_strikeouts
    FROM pitchers
    WHERE {where_pitchers_sql};
    """
    so_row = conn.execute(so_sql, pit_params).fetchone()
    total_so = so_row["total_strikeouts"] or 0

    logger.debug(
        "Totals (season=%r, regular_only=%r) -> games=%s runs=%s HR=%s SO=%s",
        season_label,
        regular_only,
        total_games,
        total_runs,
        total_hr,
        total_so,
    )

    return {
        "total_games": total_games,
        "total_runs": total_runs,
        "total_home_runs": total_hr,
        "total_strikeouts": total_so,
    }


def get_leaders(conn, limit=10, season_label=None, regular_only=False):
    """
    Compute leaders for hits, HR, batting SO, pitching SO.
    If season_label is provided (and not "all"), restrict to that season.
    If regular_only=True, exclude postseason seasons ('World', 'Play').
    """
    logger.debug(
        "Computing leaders (limit=%d, season=%r, regular_only=%r)",
        limit,
        season_label,
        regular_only,
    )

    where_players = [SEASON_FILTER_PLAYERS]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_players, "season")

    if season_label and season_label.lower() != "all":
        where_players.append("season = ?")
        params.append(season_label)
    where_sql = " AND ".join(where_players)

    hits_sql = f"""
    SELECT
        player_id,
        player,
        team,
        SUM(CAST(NULLIF(h, '') AS INTEGER)) AS hits
    FROM batters
    WHERE {where_sql}
    GROUP BY player_id, player, team
    HAVING hits IS NOT NULL
    ORDER BY hits DESC
    LIMIT ?;
    """

    hr_sql = f"""
    SELECT
        player_id,
        player,
        team,
        SUM(CAST(NULLIF(hr, '') AS INTEGER)) AS home_runs
    FROM batters
    WHERE {where_sql}
    GROUP BY player_id, player, team
    HAVING home_runs IS NOT NULL
    ORDER BY home_runs DESC
    LIMIT ?;
    """

    bat_so_sql = f"""
    SELECT
        player_id,
        player,
        team,
        SUM(CAST(NULLIF(so, '') AS INTEGER)) AS strikeouts
    FROM batters
    WHERE {where_sql}
    GROUP BY player_id, player, team
    HAVING strikeouts IS NOT NULL
    ORDER BY strikeouts DESC
    LIMIT ?;
    """

    pit_so_sql = f"""
    SELECT
        player_id,
        player,
        team,
        SUM(CAST(NULLIF(so, '') AS INTEGER)) AS strikeouts
    FROM pitchers
    WHERE {where_sql}
    GROUP BY player_id, player, team
    HAVING strikeouts IS NOT NULL
    ORDER BY strikeouts DESC
    LIMIT ?;
    """

    leaders = {}

    cur = conn.execute(hits_sql, (*params, limit))
    leaders["hits"] = [dict(row) for row in cur.fetchall()]

    cur = conn.execute(hr_sql, (*params, limit))
    leaders["home_runs"] = [dict(row) for row in cur.fetchall()]

    cur = conn.execute(bat_so_sql, (*params, limit))
    leaders["strikeouts_batting"] = [dict(row) for row in cur.fetchall()]

    cur = conn.execute(pit_so_sql, (*params, limit))
    leaders["strikeouts_pitching"] = [dict(row) for row in cur.fetchall()]

    logger.debug(
        "Leaders counts (season=%r, regular_only=%r) -> hits=%d HR=%d batSO=%d pitSO=%d",
        season_label,
        regular_only,
        len(leaders["hits"]),
        len(leaders["home_runs"]),
        len(leaders["strikeouts_batting"]),
        len(leaders["strikeouts_pitching"]),
    )

    return leaders


def get_seasons(conn):
    """
    Fetch distinct season labels from games table for dropdown.
    """
    logger.debug("Fetching distinct seasons from games")
    sql = f"""
    SELECT DISTINCT seasonlabel
    FROM games
    WHERE {SEASON_FILTER_GAMES}
    ORDER BY seasonlabel DESC;
    """
    rows = conn.execute(sql).fetchall()
    seasons = [r["seasonlabel"] for r in rows if r["seasonlabel"]]
    logger.debug("Found %d seasons", len(seasons))
    return seasons


# --- stat ranking helpers -------------------------------------------------


def _build_counting_stat_sql(table, col_quoted, where_sql):
    return f"""
    SELECT
        player_id,
        SUM(CAST(NULLIF({col_quoted}, '') AS REAL)) AS stat_value
    FROM {table}
    WHERE {where_sql}
    GROUP BY player_id
    HAVING stat_value IS NOT NULL
    """


def _build_rate_stat_sql(table, col_quoted, where_sql):
    return f"""
    WITH filtered AS (
        SELECT *
        FROM {table}
        WHERE {where_sql}
    ),
    latest AS (
        SELECT f.*
        FROM filtered f
        JOIN (
            SELECT player_id, MAX(date) AS max_date
            FROM filtered
            GROUP BY player_id
        ) m
        ON m.player_id = f.player_id AND m.max_date = f.date
    )
    SELECT
        player_id,
        CAST(NULLIF({col_quoted}, '') AS REAL) AS stat_value
    FROM latest
    WHERE stat_value IS NOT NULL
    """


def _compute_ranking_from_rows(rows, player_id):
    if not rows:
        return None

    stats = [(str(r["player_id"]), r["stat_value"]) for r in rows]
    total_players = len(stats)

    stats.sort(key=lambda x: x[1], reverse=True)

    player_id_str = str(player_id)
    rank = None
    value = None
    for idx, (pid, val) in enumerate(stats, start=1):
        if pid == player_id_str:
            rank = idx
            value = val
            break

    if rank is None:
        return None

    if total_players == 1:
        percentile = 100.0
    else:
        percentile = round(100.0 * (total_players - rank) / (total_players - 1), 1)

    return {
        "value": value,
        "rank": rank,
        "count": total_players,
        "percentile": percentile,
    }


def compute_stat_ranking(conn, table, stat_col, player_id, team_id=None):
    logger.debug(
        "compute_stat_ranking(table=%s, stat_col=%s, player_id=%s, team_id=%s)",
        table,
        stat_col,
        player_id,
        team_id,
    )

    where_clauses = [SEASON_FILTER_PLAYERS]
    params = []

    if team_id is not None:
        where_clauses.append("team_id = ?")
        params.append(team_id)

    where_sql = " AND ".join(where_clauses)
    col_quoted = f'"{stat_col}"'

    if stat_col in RATE_STATS:
        sql = _build_rate_stat_sql(table, col_quoted, where_sql)
    else:
        sql = _build_counting_stat_sql(table, col_quoted, where_sql)

    rows = conn.execute(sql, params).fetchall()
    logger.debug(
        "compute_stat_ranking -> fetched %d rows for stat_col=%s",
        len(rows),
        stat_col,
    )
    return _compute_ranking_from_rows(rows, player_id)


def compute_season_stat_ranking(conn, table, stat_col, season, player_id, team_id=None):
    logger.debug(
        "compute_season_stat_ranking(table=%s, stat_col=%s, season=%s, player_id=%s, team_id=%s)",
        table,
        stat_col,
        season,
        player_id,
        team_id,
    )

    where_clauses = [SEASON_FILTER_PLAYERS, "season = ?"]
    params = [season]

    if team_id is not None:
        where_clauses.append("team_id = ?")
        params.append(team_id)

    where_sql = " AND ".join(where_clauses)
    col_quoted = f'"{stat_col}"'

    if stat_col in RATE_STATS:
        sql = _build_rate_stat_sql(table, col_quoted, where_sql)
    else:
        sql = _build_counting_stat_sql(table, col_quoted, where_sql)

    rows = conn.execute(sql, params).fetchall()
    logger.debug(
        "compute_season_stat_ranking -> fetched %d rows for stat_col=%s season=%s",
        len(rows),
        stat_col,
        season,
    )
    return _compute_ranking_from_rows(rows, player_id)


# --- player search --------------------------------------------------------


@app.get("/api/search_players")
def api_search_players():
    q = request.args.get("q", "").strip()
    logger.debug("/api/search_players q=%r", q)
    if len(q) < 3:
        logger.debug("Query too short, returning empty list")
        return jsonify([])

    conn = get_db()
    like = f"%{q}%"

    sql = f"""
    SELECT player_id, player, team
    FROM (
        SELECT player_id, player, team
        FROM batters
        WHERE {SEASON_FILTER_PLAYERS} AND player LIKE ?
        GROUP BY player_id, player, team

        UNION

        SELECT player_id, player, team
        FROM pitchers
        WHERE {SEASON_FILTER_PLAYERS} AND player LIKE ?
        GROUP BY player_id, player, team
    ) t
    ORDER BY player ASC
    LIMIT 20;
    """

    rows = conn.execute(sql, (like, like)).fetchall()
    logger.debug("Search returned %d players", len(rows))
    return jsonify([dict(r) for r in rows])


@app.get("/api/search_teams")
def api_search_teams():
    """Return team names that match query (substring). For search bar."""
    q = request.args.get("q", "").strip()
    logger.debug("/api/search_teams q=%r", q)
    if len(q) < 2:
        return jsonify([])

    conn = get_db()
    like = f"%{q}%"
    sql = f"""
    SELECT DISTINCT team
    FROM (
        SELECT team FROM batters WHERE {SEASON_FILTER_PLAYERS} AND team LIKE ?
        UNION
        SELECT team FROM pitchers WHERE {SEASON_FILTER_PLAYERS} AND team LIKE ?
    )
    WHERE team IS NOT NULL AND TRIM(team) <> ''
    ORDER BY team
    LIMIT 15
    """
    rows = conn.execute(sql, (like, like)).fetchall()
    teams = [r["team"] for r in rows if r["team"]]
    logger.debug("Search returned %d teams", len(teams))
    return jsonify(teams)


# --- player profile helpers ----------------------------------------------


def get_player_profile(conn, player_id):
    player_id_str = str(player_id)
    logger.debug("get_player_profile(player_id=%s)", player_id_str)

    has_pitch_row = conn.execute(
        f"""
        SELECT 1 FROM pitchers
        WHERE player_id = ?
          AND {SEASON_FILTER_PLAYERS}
        LIMIT 1;
        """,
        (player_id_str,),
    ).fetchone()

    if has_pitch_row:
        player_type = "pitcher"
        table = "pitchers"
        stats_map = PITCHER_STATS
    else:
        player_type = "batter"
        table = "batters"
        stats_map = BATTER_STATS

    logger.debug("Player %s classified as %s using table %s", player_id_str, player_type, table)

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
        logger.debug("No identity row found for player_id=%s", player_id_str)
        return None

    identity = dict(ident_row)
    logger.debug("Identity row columns: %s", list(identity.keys()))
    logger.debug("Identity row: %s", identity)

    primary_team_id = identity.get("team_id")
    player_name = identity.get("player")

    # --- Player profile from players table --------------------------------
    playerid_pattern = f"%playerid={player_id_str}%"

    profile_sql = """
    SELECT *
    FROM players
    WHERE player_url LIKE ?
    ORDER BY season_id DESC
    LIMIT 1;
    """
    profile_row = conn.execute(profile_sql, (playerid_pattern,)).fetchone()

    if not profile_row and primary_team_id is not None:
        logger.debug("No profile by URL, trying fallback by name+team_id")
        fallback_sql = """
        SELECT *
        FROM players
        WHERE roster_player_name = ?
          AND team_id = ?
        ORDER BY season_id DESC
        LIMIT 1;
        """
        profile_row = conn.execute(
            fallback_sql, (player_name, primary_team_id)
        ).fetchone()

    profile = dict(profile_row) if profile_row else {}
    if profile_row:
        logger.debug("Profile row columns: %s", list(profile.keys()))
    else:
        logger.debug("No profile row found in players table")

    photo_path = profile.get("profile_photo_path")
    if photo_path:
        normalized = photo_path.replace("\\", "/")
        if "nophoto" in normalized.lower():
            normalized = None
        profile["profile_photo_path"] = normalized

    # --- Game logs by season ----------------------------------------------
    logs_sql = f"""
    SELECT *
    FROM {table}
    WHERE player_id = ?
      AND {SEASON_FILTER_PLAYERS}
    ORDER BY season_id, date;
    """
    logs_rows = conn.execute(logs_sql, (player_id_str,)).fetchall()
    logger.debug("Fetched %d game-log rows for player_id=%s from %s", len(logs_rows), player_id_str, table)

    if logs_rows:
        sample = dict(logs_rows[0])
        logger.debug("Sample game-log row columns: %s", list(sample.keys()))
        logger.debug("Sample game-log row: %s", sample)

    raw_seasons = set()
    for r in logs_rows:
        d = dict(r)
        raw_seasons.add(d.get("Season") or d.get("season"))
    logger.debug("Raw distinct Season values from DB: %s", raw_seasons)

    game_logs_by_season = {}

    for idx, r in enumerate(logs_rows):
        row = dict(r)

        season = row.get("season") or row.get("Season") or "Unknown"
        if idx < 10:
            logger.debug("Row %d season value -> %r", idx, season)

        if player_type == "batter":
            log = {
                "season": season,
                "date": row.get("date") or row.get("DATE") or "",
                "opponent": row.get("opponent") or row.get("OPPONENT") or "",
                "ab": row.get("ab") or row.get("AB") or "",
                "h": row.get("h") or row.get("H") or "",
                # 🔥 use DB columns col_2b / col_3b
                "2b": (
                    row.get("col_2b")
                    or row.get("COL_2B")
                    or row.get("2b")
                    or row.get("2B")
                    or ""
                ),
                "3b": (
                    row.get("col_3b")
                    or row.get("COL_3B")
                    or row.get("3b")
                    or row.get("3B")
                    or ""
                ),
                "hr": row.get("hr") or row.get("HR") or "",
                "r": row.get("r") or row.get("R") or "",
                "rbi": row.get("rbi") or row.get("RBI") or "",
                "bb": row.get("bb") or row.get("BB") or "",
                "so": row.get("so") or row.get("SO") or "",
                "sb": row.get("sb") or row.get("SB") or "",
                "avg": row.get("avg") or row.get("AVG") or "",
                "obp": row.get("obp") or row.get("OBP") or "",
                "ops": row.get("ops") or row.get("OPS") or "",
                "slg": row.get("slg") or row.get("SLG") or "",
            }

        else:
            log = {
                "season": season,
                "date": row.get("date") or row.get("DATE") or "",
                "opponent": row.get("opponent") or row.get("OPPONENT") or "",
                "ip": row.get("ip") or row.get("IP") or "",
                "bf": row.get("bf") or row.get("BF") or "",
                "h": row.get("h") or row.get("H") or "",
                "r": row.get("r") or row.get("R") or "",
                "er": row.get("er") or row.get("ER") or "",
                "bb": row.get("bb") or row.get("BB") or "",
                "so": row.get("so") or row.get("SO") or "",
                "sv": row.get("sv") or row.get("SV") or "",
                "dec": row.get("dec") or row.get("DEC") or "",
                "era": row.get("era") or row.get("ERA") or "",
                "whp": row.get("whp") or row.get("WHP") or "",
            }

        game_logs_by_season.setdefault(season, []).append(log)

    logger.debug(
        "After grouping, seasons in game_logs_by_season: %s",
        list(game_logs_by_season.keys()),
    )

    # --- Career rankings ---------------------------------------------------
    league_stats = {}
    team_stats = {}

    for stat_key in stats_map.keys():
        league_stats[stat_key] = compute_stat_ranking(
            conn, table, stat_key, player_id_str, team_id=None
        )
        if primary_team_id is not None:
            team_stats[stat_key] = compute_stat_ranking(
                conn, table, stat_key, player_id_str, team_id=primary_team_id
            )
        else:
            team_stats[stat_key] = None

    # --- Per-season rankings ----------------------------------------------
    season_summaries = {}
    for season_label in game_logs_by_season.keys():
        season_league_stats = {}
        season_team_stats = {}

        for stat_key in stats_map.keys():
            season_league_stats[stat_key] = compute_season_stat_ranking(
                conn,
                table,
                stat_key,
                season_label,
                player_id_str,
                team_id=None,
            )
            if primary_team_id is not None:
                season_team_stats[stat_key] = compute_season_stat_ranking(
                    conn,
                    table,
                    stat_key,
                    season_label,
                    player_id_str,
                    team_id=primary_team_id,
                )
            else:
                season_team_stats[stat_key] = None

        season_summaries[season_label] = {
            "league_stats": season_league_stats,
            "team_stats": season_team_stats,
        }

    logger.debug(
        "Season summaries built for seasons: %s",
        list(season_summaries.keys()),
    )

    warf_by_season = {}
    fielding_by_season = {}
    try:
        for season_label in game_logs_by_season.keys():
            year = _extract_year_from_seasonlabel(season_label)
            if not year or int(year) < 2024:
                continue
            try:
                cur = conn.execute(
                    """
                    SELECT warf_lite FROM warf_lite
                    WHERE player_id = ? AND season_label = ?
                    """,
                    (player_id_str, season_label),
                )
                row = cur.fetchone()
                if row and row[0] is not None:
                    wval = float(row[0])
                    cur_league = conn.execute(
                        """
                        SELECT player_id FROM warf_lite
                        WHERE season_label = ? AND warf_lite IS NOT NULL
                        ORDER BY warf_lite DESC
                        """,
                        (season_label,),
                    ).fetchall()
                    league_rank = next(
                        (i + 1 for i, (pid,) in enumerate(cur_league) if pid == player_id_str),
                        None,
                    )
                    primary_team = None
                    for (t,) in conn.execute(
                        "SELECT team FROM batters WHERE player_id = ? AND season = ? LIMIT 1",
                        (player_id_str, season_label),
                    ).fetchall():
                        primary_team = t
                        break
                    team_rank = None
                    if primary_team:
                        team_player_ids = [
                            r[0]
                            for r in conn.execute(
                                "SELECT DISTINCT player_id FROM batters WHERE team = ? AND season = ?",
                                (primary_team, season_label),
                            ).fetchall()
                        ]
                        if team_player_ids:
                            w_by_p = conn.execute(
                                """
                                SELECT player_id, warf_lite FROM warf_lite
                                WHERE season_label = ? AND player_id IN (%s)
                                ORDER BY warf_lite DESC
                                """
                                % (",".join("?" * len(team_player_ids)),),
                                [season_label] + team_player_ids,
                            ).fetchall()
                            team_rank = next(
                                (i + 1 for i, (pid, _) in enumerate(w_by_p) if pid == player_id_str),
                                None,
                            )
                    warf_by_season[season_label] = {
                        "value": round(wval, 3),
                        "league_rank": league_rank,
                        "team_rank": team_rank,
                    }
            except Exception as e:
                logger.debug("warf_lite for %s %s: %s", player_id_str, season_label, e)

    except Exception as e:
        logger.debug("warf_by_season: %s", e)

    try:
        player_id_int = None
        try:
            player_id_int = int(player_id_str)
        except (ValueError, TypeError):
            pass
        if player_id_int is not None:
            ensure_season_label_table(conn)
            cur = conn.execute(
                """
                SELECT seasonid, SUM(COALESCE(po, 0)) AS po, SUM(COALESCE(a, 0)) AS a
                FROM pointstreak_fielding
                WHERE playerid = ?
                GROUP BY seasonid
                """,
                (player_id_int,),
            ).fetchall()
            for (seasonid, po, a) in cur:
                key = str(seasonid)
                label_row = conn.execute(
                    "SELECT season_label FROM season_id_to_label WHERE seasonid = ?", (key,)
                ).fetchone()
                season_label = label_row[0] if label_row and label_row[0] else ("Season " + key)
                fielding_by_season[key] = {
                    "seasonid": key,
                    "season_label": season_label,
                    "po": int(po or 0),
                    "a": int(a or 0),
                }
                r = conn.execute(
                    """
                    SELECT playerid, SUM(COALESCE(po, 0)) AS po, SUM(COALESCE(a, 0)) AS a
                    FROM pointstreak_fielding WHERE seasonid = ?
                    GROUP BY playerid ORDER BY po DESC
                    """,
                    (key,),
                ).fetchall()

                po_rank = next(
                    (i + 1 for i, (pid, _, _) in enumerate(r) if pid == player_id_int),
                    None,
                )

                r2 = conn.execute(
                    """
                    SELECT playerid, SUM(COALESCE(po, 0)) AS po, SUM(COALESCE(a, 0)) AS a
                    FROM pointstreak_fielding WHERE seasonid = ?
                    GROUP BY playerid ORDER BY a DESC
                    """,
                    (key,),
                ).fetchall()

                a_rank = next(
                    (i + 1 for i, (pid, _, _) in enumerate(r2) if pid == player_id_int),
                    None,
                )
                fielding_by_season[key]["league_rank_po"] = po_rank
                fielding_by_season[key]["league_rank_a"] = a_rank
                team_abbr_row = conn.execute(
                    "SELECT team_abbr FROM pointstreak_fielding WHERE playerid = ? AND seasonid = ? LIMIT 1",
                    (player_id_int, key),
                ).fetchone()
                if team_abbr_row and team_abbr_row[0]:
                    team_abbr = team_abbr_row[0]
                    team_po = conn.execute(
                        """
                        SELECT playerid, SUM(COALESCE(po, 0)) AS po FROM pointstreak_fielding
                        WHERE seasonid = ? AND team_abbr = ? GROUP BY playerid ORDER BY po DESC
                        """,
                        (key, team_abbr),
                    ).fetchall()
                    team_a = conn.execute(
                        """
                        SELECT playerid, SUM(COALESCE(a, 0)) AS a FROM pointstreak_fielding
                        WHERE seasonid = ? AND team_abbr = ? GROUP BY playerid ORDER BY a DESC
                        """,
                        (key, team_abbr),
                    ).fetchall()
                    fielding_by_season[key]["team_rank_po"] = next(
                        (i + 1 for i, (pid, _) in enumerate(team_po) if pid == player_id_int), None
                    )
                    fielding_by_season[key]["team_rank_a"] = next(
                        (i + 1 for i, (pid, _) in enumerate(team_a) if pid == player_id_int), None
                    )
                else:
                    fielding_by_season[key]["team_rank_po"] = None
                    fielding_by_season[key]["team_rank_a"] = None
    except Exception as e:
        logger.debug("pointstreak_fielding for %s: %s", player_id_str, e)

    return {
        "player_type": player_type,
        "identity": identity,
        "profile": profile,
        "stat_labels": stats_map,
        "league_stats": league_stats,
        "team_stats": team_stats,
        "game_logs_by_season": game_logs_by_season,
        "season_summaries": season_summaries,
        "warf_by_season": warf_by_season,
        "fielding_by_season": fielding_by_season,
    }


# --- routes --------------------------------------------------------------


@app.get("/api/seasons")
def api_seasons():
    logger.debug("/api/seasons called")
    conn = get_db()
    seasons = get_seasons(conn)
    return jsonify(seasons)


@app.get("/api/home")
def api_home():
    season_label = request.args.get("season")
    logger.debug("/api/home called season=%r", season_label)
    conn = get_db()

    regular_only = False

    # Sentinel: "regular_only" means:
    #   - all seasons
    #   - exclude postseason (World / Play)
    if season_label == "regular_only":
        season_for_helpers = None
        regular_only = True
    else:
        # None or "all"/"" -> career / all seasons (including postseason)
        if not season_label or season_label.lower() == "all":
            season_for_helpers = None
        else:
            season_for_helpers = season_label

    totals = get_totals(conn, season_for_helpers, regular_only=regular_only)
    team_records = get_team_records(conn, season_for_helpers, regular_only=regular_only)
    leaders = get_leaders(conn, limit=10, season_label=season_for_helpers, regular_only=regular_only)

    return jsonify(
        {
            "totals": totals,
            "team_records": team_records,
            "leaders": leaders,
            "season": season_label or "all",
            "regular_only": regular_only,
        }
    )


@app.get("/api/player")
def api_player():
    player_id = request.args.get("player_id")
    logger.debug("/api/player called with player_id=%r", player_id)
    if not player_id:
        logger.debug("Missing player_id in query")
        return jsonify({"error": "Missing player_id"}), 400

    conn = get_db()
    data = get_player_profile(conn, player_id)
    if data is None:
        logger.debug("Player not found for player_id=%s", player_id)
        return jsonify({"error": "Player not found"}), 404

    seasons = list(data.get("game_logs_by_season", {}).keys())
    logger.debug(
        "/api/player responding for player_id=%s with seasons=%s",
        player_id,
        seasons,
    )

    return jsonify(data)


# --- generic leaderboard helpers -----------------------------------------


def _get_player_logs_for_stat(
    conn,
    table,
    stat_col,
    season_label=None,
    regular_only=False,
    team=None,
):
    """
    Return game-by-game logs for a given stat for ALL players,
    filtered by season if provided and optionally regular-season-only.

    IMPORTANT: rows are sorted chronologically using _parse_sort_key
    (month/day + year from season).
    """
    where_clauses = [SEASON_FILTER_PLAYERS]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    if team:
        where_clauses.append("team = ?")
        params.append(team)

    where_sql = " AND ".join(where_clauses)
    col_quoted = f'"{stat_col}"'

    sql = f"""
    SELECT
        player_id,
        player,
        team,
        season,
        date,
        opponent,
        CAST(NULLIF({col_quoted}, '') AS REAL) AS stat_value
    FROM {table}
    WHERE {where_sql}
      AND {col_quoted} IS NOT NULL;
    """

    cur = conn.execute(sql, params)
    rows = [dict(r) for r in cur.fetchall()]

    # Attach a numeric sort_key using the same helper used for games
    for r in rows:
        # r["season"] here plays the same role as seasonlabel in _parse_sort_key
        r["sort_key"] = _parse_sort_key(r.get("date"), r.get("season"))

    # Sort by player, then by chronological date (sort_key), then a couple of tiebreakers
    rows.sort(
        key=lambda r: (
            str(r.get("player_id") or ""),
            r.get("sort_key") or 0,
            r.get("season") or "",
            r.get("date") or "",
            r.get("opponent") or "",
        )
    )

    logger.debug(
        "_get_player_logs_for_stat -> %d rows for table=%s col=%s season=%r regular_only=%r team=%r",
        len(rows),
        table,
        stat_col,
        season_label,
        regular_only,
        team,
    )
    return rows

def get_basic_leaders(
    conn,
    table,
    stat_col,
    season_label=None,
    limit=25,
    regular_only=False,
    team=None,
):
    """
    Simple counting leaders (career or per season):
    Sum stat_col over all games per player.
    If regular_only=True, exclude seasons with 'World' or 'Play' in name.
    """
    logger.debug(
        "get_basic_leaders(table=%s, stat_col=%s, season=%r, limit=%d, regular_only=%r, team=%r)",
        table,
        stat_col,
        season_label,
        limit,
        regular_only,
        team,
    )

    where_clauses = [SEASON_FILTER_PLAYERS]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    if team:
        where_clauses.append("team = ?")
        params.append(team)

    where_sql = " AND ".join(where_clauses)
    col_quoted = f'"{stat_col}"'

    sql = f"""
    SELECT
        player_id,
        player,
        team,
        SUM(CAST(NULLIF({col_quoted}, '') AS REAL)) AS value
    FROM {table}
    WHERE {where_sql}
    GROUP BY player_id, player, team
    HAVING value IS NOT NULL
    ORDER BY value DESC
    LIMIT ?;
    """

    cur = conn.execute(sql, (*params, limit))
    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("get_basic_leaders -> %d rows", len(rows))
    return rows


def get_single_game_records(
    conn,
    table,
    stat_col,
    season_label=None,
    limit=25,
    regular_only=False,
    team=None,
):
    """
    Single-game records: best stat_col in a single game.
    Multiple rows per player allowed.
    """
    logger.debug(
        "get_single_game_records(table=%s, stat_col=%s, season=%r, limit=%d, regular_only=%r, team=%r)",
        table,
        stat_col,
        season_label,
        limit,
        regular_only,
        team,
    )

    where_clauses = [SEASON_FILTER_PLAYERS]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    if team:
        where_clauses.append("team = ?")
        params.append(team)

    where_sql = " AND ".join(where_clauses)
    col_quoted = f'"{stat_col}"'

    sql = f"""
    SELECT
        player_id,
        player,
        team,
        season,
        date,
        opponent,
        CAST(NULLIF({col_quoted}, '') AS REAL) AS value
    FROM {table}
    WHERE {where_sql}
      AND {col_quoted} IS NOT NULL
    ORDER BY value DESC, season DESC, date DESC
    LIMIT ?;
    """
    cur = conn.execute(sql, (*params, limit))
    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("get_single_game_records -> %d rows", len(rows))
    return rows


def get_consecutive_streak_leaders(
    conn,
    table,
    stat_col,
    threshold,
    season_label=None,
    limit=25,
    regular_only=False,
    team=None,
):
    """
    Longest streak of consecutive games where stat_col >= threshold.
    One best streak per player.
    """
    logger.debug(
        "get_consecutive_streak_leaders(table=%s, stat_col=%s, threshold=%s, season=%r, regular_only=%r, team=%r)",
        table,
        stat_col,
        threshold,
        season_label,
        regular_only,
        team,
    )

    logs = _get_player_logs_for_stat(
        conn,
        table,
        stat_col,
        season_label,
        regular_only=regular_only,
        team=team,
    )
    if not logs:
        return []

    results = []
    current_player = None
    current_streak = 0
    best_streak = 0
    streak_start_date = None
    best_start_date = None
    best_end_date = None
    current_team = None
    best_team = None
    current_season = None
    best_season = None

    def flush_player():
        nonlocal best_streak, best_start_date, best_end_date, best_team, best_season
        if current_player is not None and best_streak > 0:
            results.append(
                {
                    "player_id": current_player,
                    "player": current_name,
                    "team": best_team,
                    "season": best_season,
                    "streak_len": best_streak,
                    "start_date": best_start_date,
                    "end_date": best_end_date,
                }
            )

    for row in logs:
        pid = str(row["player_id"])
        pname = row["player"]
        team_val = row["team"]
        season = row["season"]
        date = row["date"]
        val = row["stat_value"] or 0.0

        if pid != current_player:
            # new player: flush previous
            flush_player()
            current_player = pid
            current_name = pname
            current_team = team_val
            current_season = season
            current_streak = 0
            best_streak = 0
            streak_start_date = None
            best_start_date = None
            best_end_date = None
            best_team = team_val
            best_season = season

        if val >= threshold:
            if current_streak == 0:
                streak_start_date = date
            current_streak += 1
            current_team = team_val
            current_season = season
            # update best if needed
            if current_streak > best_streak:
                best_streak = current_streak
                best_start_date = streak_start_date
                best_end_date = date
                best_team = current_team
                best_season = current_season
        else:
            current_streak = 0
            streak_start_date = None

    # flush last player
    flush_player()

    # sort by streak length desc
    results.sort(key=lambda r: r["streak_len"], reverse=True)
    logger.debug("get_consecutive_streak_leaders -> %d rows", len(results))
    return results[:limit]

def get_span_records(
    conn,
    table,
    stat_col,
    span_len,
    season_label=None,
    limit=25,
    regular_only=False,
    team=None,
):
    """
    Best N-game span for stat_col (e.g. most hits in any 5-game span).
    One best span per player.
    """
    logger.debug(
        "get_span_records(table=%s, stat_col=%s, span_len=%d, season=%r, regular_only=%r, team=%r)",
        table,
        stat_col,
        span_len,
        season_label,
        regular_only,
        team,
    )

    if span_len <= 0:
        return []

    logs = _get_player_logs_for_stat(
        conn,
        table,
        stat_col,
        season_label,
        regular_only=regular_only,
        team=team,
    )
    if not logs:
        return []

    results = []

    # reorganize logs by player
    by_player = {}
    for row in logs:
        pid = str(row["player_id"])
        by_player.setdefault(pid, {"name": row["player"], "rows": []})
        by_player[pid]["rows"].append(row)

    for pid, info in by_player.items():
        name = info["name"]
        rows = info["rows"]
        # rows already ordered by date from SQL

        best_total = None
        best_start_date = None
        best_end_date = None
        best_team = None
        best_season = None

        start = 0
        current_sum = 0.0

        for end in range(len(rows)):
            val = rows[end]["stat_value"] or 0.0
            current_sum += val

            # shrink window to span_len
            while (end - start + 1) > span_len:
                current_sum -= rows[start]["stat_value"] or 0.0
                start += 1

            if (end - start + 1) == span_len:
                if best_total is None or current_sum > best_total:
                    best_total = current_sum
                    best_start_date = rows[start]["date"]
                    best_end_date = rows[end]["date"]
                    best_team = rows[end]["team"]
                    best_season = rows[end]["season"]

        if best_total is not None:
            results.append(
                {
                    "player_id": pid,
                    "player": name,
                    "team": best_team,
                    "season": best_season,
                    "span_len": span_len,
                    "total": best_total,
                    "start_date": best_start_date,
                    "end_date": best_end_date,
                }
            )

    results.sort(key=lambda r: r["total"], reverse=True)
    logger.debug("get_span_records -> %d rows", len(results))
    return results[:limit]

def get_single_season_records(
    conn,
    table,
    stat_col,
    season_label=None,
    limit=25,
    regular_only=False,
    team=None,
):
    """
    Best single seasons for a stat:
    - group by (player_id, player, team, season)
    - sum stat over that season
    """
    logger.debug(
        "get_single_season_records(table=%s, stat_col=%s, season=%r, limit=%d, regular_only=%r, team=%r)",
        table,
        stat_col,
        season_label,
        limit,
        regular_only,
        team,
    )

    where_clauses = [SEASON_FILTER_PLAYERS, "season IS NOT NULL"]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    if team:
        where_clauses.append("team = ?")
        params.append(team)

    where_sql = " AND ".join(where_clauses)
    col_quoted = f'"{stat_col}"'

    sql = f"""
    SELECT
        player_id,
        player,
        team,
        season,
        SUM(CAST(NULLIF({col_quoted}, '') AS REAL)) AS value
    FROM {table}
    WHERE {where_sql}
    GROUP BY player_id, player, team, season
    HAVING value IS NOT NULL
    ORDER BY value DESC
    LIMIT ?;
    """

    cur = conn.execute(sql, (*params, limit))
    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("get_single_season_records -> %d rows", len(rows))
    return rows



def get_multi_span_records(
    conn,
    table,
    conditions,
    span_len,
    season_label=None,
    limit=50,
    regular_only=False,
    team=None,
):
    """
    Multi-stat finder over an N-game span.

    For each player/season, we look for the first N-game window where all
    counting-stat conditions are satisfied. One row per player/season.
    """
    if not conditions or not span_len or span_len <= 0:
        return []

    where_clauses = [SEASON_FILTER_PLAYERS]
    params: list[object] = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    if team:
        where_clauses.append("team = ?")
        params.append(team)

    where_sql = " AND ".join(where_clauses)

    stat_cols = [cond.get("stat") for cond in conditions]
    # SELECT all required columns
    select_cols = [
        "player_id",
        "player",
        "team",
        "season",
        "date",
    ] + stat_cols

    select_sql = ", ".join(f'"{c}"' for c in select_cols)

    sql = f"""
        SELECT {select_sql}
        FROM {table}
        WHERE {where_sql}
        ORDER BY player_id, season, date;
    """

    cur = conn.execute(sql, params)
    raw_rows = [dict(r) for r in cur.fetchall()]
    if not raw_rows:
        logger.debug("get_multi_span_records -> 0 rows (no logs)")
        return []

    # Attach sort keys to mimic existing chronological ordering
    for r in raw_rows:
        r["sort_key"] = _parse_sort_key(r.get("date"), r.get("season"))

    # Group by (player_id, season)
    by_player_season: dict[tuple[str, str], list[dict]] = {}
    for r in raw_rows:
        pid = str(r.get("player_id"))
        season = r.get("season")
        key = (pid, season)
        by_player_season.setdefault(key, []).append(r)

    results: list[dict] = []

    for (pid, season), rows in by_player_season.items():
        # sort rows chronologically
        rows.sort(
            key=lambda r: (
                r.get("sort_key") or 0,
                r.get("date") or "",
            )
        )
        n = len(rows)
        if n < span_len:
            continue

        # prefix sums for each stat
        prefixes = {stat: [0.0] * (n + 1) for stat in stat_cols}
        for i, row in enumerate(rows, start=1):
            for stat in stat_cols:
                val = row.get(stat)
                try:
                    v = float(val) if val not in (None, "") else 0.0
                except (TypeError, ValueError):
                    v = 0.0
                prefixes[stat][i] = prefixes[stat][i - 1] + v

        # slide window
        for start_idx in range(0, n - span_len + 1):
            end_idx = start_idx + span_len
            totals = {}
            for stat in stat_cols:
                totals[stat] = prefixes[stat][end_idx] - prefixes[stat][start_idx]

            ok = True
            for cond in conditions:
                stat = cond.get("stat")
                min_value = float(cond.get("min_value", 0))
                if totals.get(stat, 0.0) < min_value:
                    ok = False
                    break

            if not ok:
                continue

            first_row = rows[start_idx]
            last_row = rows[end_idx - 1]
            result_row: dict[str, object] = {
                "player_id": pid,
                "player": first_row.get("player"),
                "team": first_row.get("team"),
                "season": season,
                "games": span_len,
                "start_date": first_row.get("date"),
                "end_date": last_row.get("date"),
            }
            result_row.update(totals)
            results.append(result_row)
            break  # only first matching span per player/season

    if not results:
        logger.debug("get_multi_span_records -> 0 rows after scanning spans")
        return []

    primary_stat = conditions[0].get("stat")
    results.sort(key=lambda r: r.get(primary_stat) or 0.0, reverse=True)
    logger.debug("get_multi_span_records -> %d rows", len(results))
    return results[:limit]



# --- leaderboard API routes ----------------------------------------------


def _resolve_category_table(category):
    category = (category or "batting").lower()
    if category in ("pitching", "pitcher", "p"):
        return "pitchers"
    return "batters"


def get_warf_lite_leaders(conn, season_label=None, limit=25, team=None):
    """Career or single-season WAR (warf_lite) leaders. Returns rows with player_id, player, team (from batters), value (warf_lite)."""
    if season_label and season_label.lower() not in ("all", ""):
        sql = """
        SELECT w.player_id, w.player_name AS player,
               (SELECT b.team FROM batters b WHERE b.player_id = w.player_id AND b.season = w.season_label LIMIT 1) AS team,
               w.warf_lite AS value
        FROM warf_lite w
        WHERE w.season_label = ?
        """
        params = [season_label]
        if team:
            sql += " AND EXISTS (SELECT 1 FROM batters b WHERE b.player_id = w.player_id AND b.season = w.season_label AND b.team = ?)"
            params.append(team)
        sql += " ORDER BY w.warf_lite DESC LIMIT ?"
        params.append(limit)
        cur = conn.execute(sql, params)
    else:
        sql = """
        SELECT player_id, player_name AS player,
               (SELECT team FROM batters b WHERE b.player_id = w.player_id LIMIT 1) AS team,
               SUM(warf_lite) AS value
        FROM warf_lite w
        GROUP BY player_id, player_name
        HAVING value IS NOT NULL
        ORDER BY value DESC
        LIMIT ?
        """
        params = [limit]
        if team:
            sql = """
            SELECT w.player_id, w.player_name AS player, b.team,
                   SUM(w.warf_lite) AS value
            FROM warf_lite w
            JOIN batters b ON b.player_id = w.player_id
            WHERE b.team = ?
            GROUP BY w.player_id, w.player_name, b.team
            HAVING value IS NOT NULL
            ORDER BY value DESC
            LIMIT ?
            """
            params = [team, limit]
        cur = conn.execute(sql, params)
    return [dict(r) for r in cur.fetchall()]


def get_fielding_leaders(conn, stat_col, seasonid=None, position=None, limit=25, team=None):
    """PO or A leaders from pointstreak_fielding. stat_col is 'po' or 'a'. Optional seasonid, position filter."""
    col = "po" if (stat_col or "").lower() == "po" else "a"
    where = []
    params = []
    if seasonid:
        where.append("seasonid = ?")
        params.append(str(seasonid))
    if position:
        where.append("position = ?")
        params.append(str(position))
    if team:
        where.append("team_abbr = ?")
        params.append(str(team))
    where_sql = " AND ".join(where) if where else "1=1"
    sql = f"""
    SELECT playerid AS player_id, player_name AS player, team_abbr AS team,
           SUM(COALESCE({col}, 0)) AS value
    FROM pointstreak_fielding
    WHERE {where_sql}
    GROUP BY playerid, player_name, team_abbr
    HAVING value > 0
    ORDER BY value DESC
    LIMIT ?
    """
    params.append(limit)
    cur = conn.execute(sql, params)
    return [dict(r) for r in cur.fetchall()]


@app.get("/api/leaderboards/fielding_seasons")
def api_leaderboards_fielding_seasons():
    """Distinct seasonids from pointstreak_fielding for dropdown, with human-readable season_label when available."""
    conn = get_db()
    ensure_season_label_table(conn)
    cur = conn.execute("""
        SELECT DISTINCT p.seasonid,
               COALESCE(s.season_label, 'Season ' || p.seasonid) AS season_label
        FROM pointstreak_fielding p
        LEFT JOIN season_id_to_label s ON s.seasonid = CAST(p.seasonid AS TEXT)
        ORDER BY p.seasonid DESC
        LIMIT 50
    """)
    rows = [{"seasonid": str(r[0]), "season_label": r[1] or ("Season " + str(r[0]))} for r in cur.fetchall()]
    return jsonify(rows)


@app.get("/api/leaderboards/basic")
def api_leaderboards_basic():
    """
    Counting leaders (career or per-season).
    Example:
      /api/leaderboards/basic?category=batting&stat=h&season=ALPB- 2025&limit=20
      /api/leaderboards/basic?category=warf_lite&stat=warf_lite&season=ALPB- 2025
      /api/leaderboards/basic?category=fielding&stat=po&position=1B
    """
    conn = get_db()
    category = (request.args.get("category") or "batting").lower()
    stat_col = request.args.get("stat", "h")
    season_label = request.args.get("season")
    limit = int(request.args.get("limit", 25))
    team = request.args.get("team")
    position = request.args.get("position", "").strip() or None

    regular_only = season_label == "regular_only"

    if category == "warf_lite":
        if not season_label or season_label.lower() in ("all", "") or season_label == "regular_only":
            season_for_query = None
        else:
            season_for_query = season_label
        rows = get_warf_lite_leaders(conn, season_for_query, limit=limit, team=team)
        return jsonify({"category": category, "stat": "warf_lite", "season": season_label or "all", "regular_only": regular_only, "rows": rows})
    if category == "fielding":
        seasonid = request.args.get("seasonid", "").strip() or None
        rows = get_fielding_leaders(conn, stat_col or "po", seasonid=seasonid, position=position, limit=limit, team=team)
        return jsonify({"category": category, "stat": stat_col or "po", "season": seasonid or "all", "rows": rows})

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    table = _resolve_category_table(category)
    rows = get_basic_leaders(
        conn,
        table,
        stat_col,
        season_for_query,
        limit=limit,
        regular_only=regular_only,
        team=team,
    )

    return jsonify(
        {
            "category": category,
            "stat": stat_col,
            "season": season_label or "all",
            "regular_only": regular_only,
            "rows": rows,
        }
    )


@app.get("/api/leaderboards/single_game")
def api_leaderboards_single_game():
    """
    Single-game records.
    Example:
      /api/leaderboards/single_game?category=batting&stat=h&season=ALPB- 2025&limit=20
      /api/leaderboards/single_game?category=batting&stat=h&season=regular_only
    """
    conn = get_db()
    category = request.args.get("category", "batting")
    stat_col = request.args.get("stat", "h")
    season_label = request.args.get("season")
    limit = int(request.args.get("limit", 25))
    team = request.args.get("team")

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    table = _resolve_category_table(category)
    rows = get_single_game_records(
        conn,
        table,
        stat_col,
        season_for_query,
        limit=limit,
        regular_only=regular_only,
        team=team,
    )

    return jsonify(
        {
            "category": category,
            "stat": stat_col,
            "season": season_label or "all",
            "regular_only": regular_only,
            "rows": rows,
        }
    )

@app.get("/api/leaderboards/single_season")
def api_leaderboards_single_season():
    """
    Single-season records.
    For category=warf_lite uses season_label; for category=fielding uses seasonid (pass as season=).
    """
    conn = get_db()
    category = (request.args.get("category") or "batting").lower()
    stat_col = request.args.get("stat", "h")
    season_label = request.args.get("season")
    limit = int(request.args.get("limit", 25))
    team = request.args.get("team")
    position = request.args.get("position", "").strip() or None

    regular_only = season_label == "regular_only"

    if category == "warf_lite":
        if not season_label or season_label.lower() in ("all", "") or season_label == "regular_only":
            # Return best single seasons across all seasons in warf_lite (each row has its season_label)
            cur = conn.execute(
                """
                SELECT w.player_id, w.player_name AS player,
                       (SELECT b.team FROM batters b WHERE b.player_id = w.player_id AND b.season = w.season_label LIMIT 1) AS team,
                       w.season_label AS season,
                       w.warf_lite AS value
                FROM warf_lite w
                WHERE w.warf_lite IS NOT NULL
                ORDER BY w.warf_lite DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = [dict(r) for r in cur.fetchall()]
            return jsonify({"category": category, "stat": "warf_lite", "season": season_label or "all", "regular_only": regular_only, "rows": rows})
        rows = get_warf_lite_leaders(conn, season_label, limit=limit, team=team)
        for r in rows:
            r["season"] = season_label
        return jsonify({"category": category, "stat": "warf_lite", "season": season_label, "regular_only": regular_only, "rows": rows})
    if category == "fielding":
        seasonid = season_label or request.args.get("seasonid", "").strip() or None
        rows = get_fielding_leaders(conn, stat_col or "po", seasonid=seasonid, position=position, limit=limit, team=team)
        for r in rows:
            r["season"] = seasonid or ""
        return jsonify({"category": category, "stat": stat_col or "po", "season": seasonid or "all", "rows": rows})

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    table = _resolve_category_table(category)
    rows = get_single_season_records(
        conn,
        table,
        stat_col,
        season_label=season_for_query,
        limit=limit,
        regular_only=regular_only,
        team=team,
    )

    return jsonify(
        {
            "category": category,
            "stat": stat_col,
            "season": season_label or "all",
            "regular_only": regular_only,
            "rows": rows,
        }
    )

@app.get("/api/leaderboards/streak")
def api_leaderboards_streak():
    """
    Consecutive-game streak leaders.
    Example:
      /api/leaderboards/streak?category=batting&stat=h&threshold=2&season=ALPB- 2025
      /api/leaderboards/streak?category=batting&stat=h&threshold=2&season=regular_only
    """
    conn = get_db()
    category = request.args.get("category", "batting")
    stat_col = request.args.get("stat", "h")
    season_label = request.args.get("season")
    threshold = float(request.args.get("threshold", 1))
    limit = int(request.args.get("limit", 25))
    team = request.args.get("team")

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    table = _resolve_category_table(category)
    rows = get_consecutive_streak_leaders(
        conn,
        table,
        stat_col,
        threshold,
        season_label=season_for_query,
        limit=limit,
        regular_only=regular_only,
        team=team,
    )

    return jsonify(
        {
            "category": category,
            "stat": stat_col,
            "season": season_label or "all",
            "threshold": threshold,
            "regular_only": regular_only,
            "rows": rows,
        }
    )


@app.get("/api/leaderboards/span")
def api_leaderboards_span():
    """
    Best N-game span leaders (open records).
    Example:
      /api/leaderboards/span?category=batting&stat=h&span_len=5&season=ALPB- 2025
      /api/leaderboards/span?category=batting&stat=h&span_len=5&season=regular_only
    """
    conn = get_db()
    category = request.args.get("category", "batting")
    stat_col = request.args.get("stat", "h")
    season_label = request.args.get("season")
    span_len = int(request.args.get("span_len", 5))
    limit = int(request.args.get("limit", 25))
    team = request.args.get("team")

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    table = _resolve_category_table(category)
    rows = get_span_records(
        conn,
        table,
        stat_col,
        span_len,
        season_label=season_for_query,
        limit=limit,
        regular_only=regular_only,
        team=team,
    )

    return jsonify(
        {
            "category": category,
            "stat": stat_col,
            "season": season_label or "all",
            "span_len": span_len,
            "regular_only": regular_only,
            "rows": rows,
        }
    )


@app.get("/api/player_teams")
def api_player_teams():
    """
    Return distinct team names from batters/pitchers for populating the records filter.
    """
    logger.debug("/api/player_teams called")
    conn = get_db()
    sql = f"""
      SELECT DISTINCT team
      FROM (
        SELECT team FROM batters WHERE {SEASON_FILTER_PLAYERS}
        UNION
        SELECT team FROM pitchers WHERE {SEASON_FILTER_PLAYERS}
      )
      WHERE team IS NOT NULL AND team <> ''
      ORDER BY team;
    """
    cur = conn.execute(sql)
    teams = [r["team"] for r in cur.fetchall()]
    return jsonify(teams)


# --- team leaderboard helpers --------------------------------------------

def _extract_year_from_seasonlabel(seasonlabel: str | None) -> str | None:
    """
    Try to pull a 4-digit year from a season label like 'ALPB- 2023' or 'World Series 2021'.
    """
    if not seasonlabel:
        return None
    m = re.search(r"(\d{4})", seasonlabel)
    return m.group(1) if m else None


def _format_date_display(date_str: str | None, seasonlabel: str | None) -> str | None:
    """
    Turn raw 'date' (e.g. 'Oct 16 2:35 AM') + seasonlabel ('ALPB- 2021')
    into 'Oct 16 2021' for display, dropping the time.
    """
    if not date_str:
        return None

    parts = date_str.split()
    # Expect something like ["Oct", "16", "2:35", "AM"] or ["Oct", "16"]
    if len(parts) >= 2:
        base = f"{parts[0]} {parts[1]}"
    else:
        base = parts[0]

    year = _extract_year_from_seasonlabel(seasonlabel)
    if year and year not in base:
        return f"{base} {year}"
    return base


MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def _parse_sort_key(date_str: str | None, seasonlabel: str | None) -> int | None:
    """
    Build a numeric sort key from raw 'date' + seasonlabel year.
    We ignore time-of-day and just use YYYY-MM-DD as an ordinal.

    If parsing fails, returns None (we'll treat that as 0 in sorts).
    """
    if not date_str:
        return None

    # Pull month + day out of strings like "Apr 29 2:35 AM" or "Apr 292:35 AM"
    m = re.search(r"([A-Za-z]{3})\s*(\d{1,2})", date_str)
    if not m:
        return None

    month_abbr = m.group(1).title()
    day = int(m.group(2))

    year_str = _extract_year_from_seasonlabel(seasonlabel)
    if not year_str:
        return None

    month_num = MONTH_MAP.get(month_abbr)
    if not month_num:
        return None

    try:
        dt = datetime(int(year_str), month_num, day)
        return dt.toordinal()
    except Exception:
        return None


def _get_parsed_games(conn, season_label=None, regular_only=False):
    """
    Return parsed games (with integer scores) for use in team-level logic.
    - attaches 'date_display' (e.g. 'May 30 2014')
    - attaches 'sort_key' (ordinal date) used for chronological ordering
    - normalizes team names (home/away) via normalize_team()
    """
    where_clauses = [SEASON_FILTER_GAMES]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "seasonlabel")

    if season_label and season_label.lower() != "all":
        where_clauses.append("seasonlabel = ?")
        params.append(season_label)

    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        gameid,
        gamepk,
        seasonlabel,
        date,
        away,
        home,
        result
    FROM games
    WHERE {where_sql}
      AND result LIKE '%-%'
    ORDER BY seasonlabel, date, gameid;
    """

    rows = conn.execute(sql, params).fetchall()
    games = []
    for r in rows:
        d = dict(r)
        res = d.get("result") or ""
        try:
            hy = res.index("-")
            away_score = int(res[:hy])
            home_score = int(res[hy + 1 :])
        except Exception:
            continue

        seasonlabel = d.get("seasonlabel")
        raw_date = d.get("date")

        date_display = _format_date_display(raw_date, seasonlabel)
        sort_key = _parse_sort_key(raw_date, seasonlabel)

        home = normalize_team(d.get("home"))
        away = normalize_team(d.get("away"))

        games.append(
            {
                "gameid": d["gameid"],
                "gamepk": d.get("gamepk"),
                "seasonlabel": seasonlabel,
                "raw_date": raw_date,
                "date_display": date_display,
                "sort_key": sort_key,
                "home": home,
                "away": away,
                "home_score": home_score,
                "away_score": away_score,
            }
        )

    logger.debug(
        "_get_parsed_games -> %d games (season=%r, regular_only=%r)",
        len(games),
        season_label,
        regular_only,
    )

    # VERY IMPORTANT: ensure strict chronological order
    games.sort(key=lambda g: (g["sort_key"] or 0, g["gameid"]))
    return games


def get_team_stat_totals(
    conn,
    source,
    stat_col,
    season_label=None,
    limit=30,
    regular_only=False,
):
    """
    Aggregate a stat per team using batters or pitchers.
    source: 'batting' -> batters table, 'pitching' -> pitchers table
    stat_col: name of numeric column (e.g. 'h', 'hr', 'so', 'ip')
    """
    source = (source or "batting").lower()
    table = "batters" if source == "batting" else "pitchers"

    logger.debug(
        "get_team_stat_totals(source=%s, stat_col=%s, season=%r, regular_only=%r)",
        source,
        stat_col,
        season_label,
        regular_only,
    )

    where_clauses = [SEASON_FILTER_PLAYERS, "team IS NOT NULL"]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    where_sql = " AND ".join(where_clauses)
    col_quoted = f'"{stat_col}"'

    sql = f"""
    SELECT
        team,
        SUM(CAST(NULLIF({col_quoted}, '') AS REAL)) AS value
    FROM {table}
    WHERE {where_sql}
    GROUP BY team
    HAVING value IS NOT NULL
    ORDER BY value DESC
    LIMIT ?;
    """

    cur = conn.execute(sql, (*params, limit))
    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("get_team_stat_totals -> %d rows", len(rows))
    return rows


def get_team_stat_totals_with_rank(conn, source, stat_col, season_label=None, regular_only=False, limit=30):
    """
    Same as get_team_stat_totals but adds rank (1-based) to each row.
    Used for "where teams rank" (all-time or season).
    """
    rows = get_team_stat_totals(
        conn, source, stat_col, season_label, limit=limit, regular_only=regular_only
    )
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def get_team_rankings_all_stats(
    conn, source, season_label=None, regular_only=False, limit=30
):
    """
    For each stat in BATTER_STATS or PITCHER_STATS, return ranked team totals.
    Returns: { "stat_key": [ { team, value, rank }, ... ], ... }
    """
    stats = BATTER_STATS if source == "batting" else PITCHER_STATS
    result = {}
    for stat_key in stats:
        if stat_key in RATE_STATS:
            continue  # skip rate stats for "total" rankings or handle separately
        rows = get_team_stat_totals_with_rank(
            conn, source, stat_key, season_label, regular_only=regular_only, limit=limit
        )
        result[stat_key] = rows
    return result


def get_team_best_players(conn, team, season_label=None, regular_only=False):
    """
    For a given team (and optional season), return the team's best player in each batting stat.
    Returns list of { stat, label, player_id, player, value }.
    """
    where_clauses = [SEASON_FILTER_PLAYERS, "team = ?"]
    params = [team]
    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")
    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)
    where_sql = " AND ".join(where_clauses)

    result = []
    for stat_key, label in BATTER_STATS.items():
        if stat_key in RATE_STATS:
            continue
        col_quoted = f'"{stat_key}"'
        sql = f"""
        SELECT player_id, player,
               SUM(CAST(NULLIF({col_quoted}, '') AS REAL)) AS value
        FROM batters
        WHERE {where_sql}
        GROUP BY player_id, player
        HAVING value IS NOT NULL
        ORDER BY value DESC
        LIMIT 1;
        """
        cur = conn.execute(sql, params)
        row = cur.fetchone()
        if row:
            result.append({
                "stat": stat_key,
                "label": label,
                "player_id": row["player_id"],
                "player": row["player"],
                "value": row["value"],
            })
    return result


def get_team_game_logs(conn, team, season_label, regular_only=False):
    """
    Team totals per game (batting) for the given team and season.
    One row per (team, date, opponent) with summed H, R, RBI, HR, AB, etc.
    """
    where_clauses = [SEASON_FILTER_PLAYERS, "team = ?", "season = ?"]
    params = [team, season_label]
    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")
    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        date,
        opponent,
        SUM(CAST(NULLIF(ab, '') AS REAL)) AS ab,
        SUM(CAST(NULLIF(h, '') AS REAL)) AS h,
        SUM(CAST(NULLIF(col_2b, '') AS REAL)) AS col_2b,
        SUM(CAST(NULLIF(col_3b, '') AS REAL)) AS col_3b,
        SUM(CAST(NULLIF(hr, '') AS REAL)) AS hr,
        SUM(CAST(NULLIF(r, '') AS REAL)) AS r,
        SUM(CAST(NULLIF(rbi, '') AS REAL)) AS rbi,
        SUM(CAST(NULLIF(bb, '') AS REAL)) AS bb,
        SUM(CAST(NULLIF(so, '') AS REAL)) AS so,
        SUM(CAST(NULLIF(sb, '') AS REAL)) AS sb
    FROM batters
    WHERE {where_sql}
    GROUP BY date, opponent;
    """
    cur = conn.execute(sql, params)
    rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        r["sort_key"] = _parse_sort_key(r.get("date"), season_label)
    rows.sort(key=lambda x: (x.get("sort_key") or 0, x.get("date") or ""))
    return rows


def get_team_single_game_records(
    conn, team=None, season_label=None, regular_only=False, limit=20
):
    """
    Most hits, most RBI, most runs, most HR in a single game (team totals).
    If team is None, return league-wide (any team); else that team only.
    Returns: { "h": [ { team, date, opponent, value }, ... ], "rbi": [...], "r": [...], "hr": [...] }
    """
    where_clauses = [SEASON_FILTER_PLAYERS]
    params = []
    if team:
        where_clauses.append("team = ?")
        params.append(team)
    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")
    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)
    where_sql = " AND ".join(where_clauses)

    out = {"h": [], "rbi": [], "r": [], "hr": []}
    for stat, col in [("h", "h"), ("rbi", "rbi"), ("r", "r"), ("hr", "hr")]:
        col_quoted = f'"{col}"'
        sql = f"""
        SELECT team, date, opponent, season,
               SUM(CAST(NULLIF({col_quoted}, '') AS REAL)) AS value
        FROM batters
        WHERE {where_sql}
        GROUP BY team, date, opponent, season
        HAVING value IS NOT NULL
        ORDER BY value DESC
        LIMIT ?;
        """
        cur = conn.execute(sql, (*params, limit))
        out[stat] = [dict(r) for r in cur.fetchall()]
    return out


def get_team_game_results(conn, season_label=None, regular_only=False):
    """
    Flatten games into per-team results:
    one record per team per game, with proper chronological sort_key.
    """
    games = _get_parsed_games(conn, season_label, regular_only=regular_only)
    results = []

    for g in games:
        date_display = g.get("date_display")
        sort_key = g.get("sort_key")
        season = g.get("seasonlabel")
        home = g.get("home")
        away = g.get("away")
        hs = g["home_score"]
        as_ = g["away_score"]

        # Home team row
        results.append(
            {
                "team": home,
                "opponent": away,
                "season": season,
                "date": date_display,
                "sort_key": sort_key,
                "runs_for": hs,
                "runs_against": as_,
                "is_win": hs > as_,
                "is_loss": hs < as_,
            }
        )
        # Away team row
        results.append(
            {
                "team": away,
                "opponent": home,
                "season": season,
                "date": date_display,
                "sort_key": sort_key,
                "runs_for": as_,
                "runs_against": hs,
                "is_win": as_ > hs,
                "is_loss": as_ < hs,
            }
        )

    logger.debug(
        "get_team_game_results -> %d team-game rows (season=%r, regular_only=%r)",
        len(results),
        season_label,
        regular_only,
    )
    return results


def get_team_win_loss_streaks(conn, season_label=None, regular_only=False):
    """
    For each team, compute best win streak and best loss streak.
    Also mark whether that best streak is currently active.
    """
    rows = get_team_game_results(conn, season_label, regular_only=regular_only)
    if not rows:
        return []

    # group by team, ensure chronological
    by_team = {}
    for r in rows:
        team = r["team"]
        by_team.setdefault(team, []).append(r)

    results = []
    for team, logs in by_team.items():
        # logs already mostly ordered; sort to be safe
        logs.sort(
            key=lambda x: (
                x.get("sort_key") or 0,
                x.get("date") or "",
                x.get("opponent") or "",
            )
        )

        best_win = 0
        best_loss = 0
        curr_win = 0
        curr_loss = 0

        win_start = None
        loss_start = None
        best_win_start = None
        best_win_end = None
        best_loss_start = None
        best_loss_end = None

        for g in logs:
            if g["is_win"]:
                # win streak
                if curr_win == 0:
                    win_start = g["date"]
                curr_win += 1
                if curr_win > best_win:
                    best_win = curr_win
                    best_win_start = win_start
                    best_win_end = g["date"]
                # reset loss streak
                curr_loss = 0
                loss_start = None
            elif g["is_loss"]:
                # loss streak
                if curr_loss == 0:
                    loss_start = g["date"]
                curr_loss += 1
                if curr_loss > best_loss:
                    best_loss = curr_loss
                    best_loss_start = loss_start
                    best_loss_end = g["date"]
                # reset win streak
                curr_win = 0
                win_start = None
            else:
                # ties or weird, reset both
                curr_win = 0
                curr_loss = 0
                win_start = None
                loss_start = None

        # Active streak = current streak equals best streak and > 0
        best_win_active = best_win > 0 and curr_win == best_win
        best_loss_active = best_loss > 0 and curr_loss == best_loss

        results.append(
            {
                "team": team,
                "best_win_streak": best_win,
                "best_win_start": best_win_start,
                "best_win_end": best_win_end,
                "best_win_active": best_win_active,
                "best_loss_streak": best_loss,
                "best_loss_start": best_loss_start,
                "best_loss_end": best_loss_end,
                "best_loss_active": best_loss_active,
            }
        )

    # sort by best win streak desc as a default
    results.sort(key=lambda r: r["best_win_streak"], reverse=True)
    logger.debug("get_team_win_loss_streaks -> %d teams", len(results))
    return results


def get_batting_splits_by_team_opponent(conn, season_label=None, regular_only=False):
    """
    Aggregate batting stats by (team, opponent), with team names normalized.
    Used to build hits_for, hr_for, doubles_for, etc. for head-to-head.
    """
    logger.debug(
        "Computing batting splits by team/opponent (season=%r regular_only=%r)",
        season_label,
        regular_only,
    )

    where_clauses = [SEASON_FILTER_PLAYERS, "team IS NOT NULL", "opponent IS NOT NULL"]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        team,
        opponent,
        SUM(CAST(NULLIF(h, '') AS INTEGER))      AS hits_for,
        SUM(CAST(NULLIF(hr, '') AS INTEGER))     AS hr_for,
        SUM(CAST(NULLIF(col_2b, '') AS INTEGER)) AS doubles_for,
        SUM(CAST(NULLIF(col_3b, '') AS INTEGER)) AS triples_for,
        SUM(CAST(NULLIF(so, '') AS INTEGER))     AS so_for,
        SUM(CAST(NULLIF(bb, '') AS INTEGER))     AS bb_for
    FROM batters
    WHERE {where_sql}
    GROUP BY team, opponent;
    """

    rows = conn.execute(sql, params).fetchall()
    splits = {}
    for r in rows:
        d = dict(r)
        raw_team = d["team"]
        raw_opp = d["opponent"]
        team = normalize_team(raw_team)
        opp = normalize_team(raw_opp)
        if not team or not opp:
            continue

        key = (team, opp)
        cur = splits.get(
            key,
            {
                "hits_for": 0,
                "hr_for": 0,
                "doubles_for": 0,
                "triples_for": 0,
                "so_for": 0,
                "bb_for": 0,
            },
        )
        cur["hits_for"] += d["hits_for"] or 0
        cur["hr_for"] += d["hr_for"] or 0
        cur["doubles_for"] += d["doubles_for"] or 0
        cur["triples_for"] += d["triples_for"] or 0
        cur["so_for"] += d["so_for"] or 0
        cur["bb_for"] += d["bb_for"] or 0
        splits[key] = cur

    logger.debug("Batting splits map size: %d", len(splits))
    sample_keys = list(splits.keys())[:10]
    logger.debug("Batting splits sample keys: %s", sample_keys)
    return splits


def get_pitching_splits_by_team_opponent(conn, season_label=None, regular_only=False):
    """
    Aggregate pitching stats by (team, opponent), with team names normalized.
    Used as a fallback for 'stats against' when batting data is missing
    or asymmetric.
    From the TEAM's perspective:
      - hits_allowed, bb_issued, so_recorded
      are what *opponents* did against this team.
    """
    logger.debug(
        "Computing pitching splits by team/opponent (season=%r regular_only=%r)",
        season_label,
        regular_only,
    )

    where_clauses = [SEASON_FILTER_PLAYERS, "team IS NOT NULL", "opponent IS NOT NULL"]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        team,
        opponent,
        SUM(CAST(NULLIF(h,  '') AS INTEGER)) AS hits_allowed,
        SUM(CAST(NULLIF(bb, '') AS INTEGER)) AS bb_issued,
        SUM(CAST(NULLIF(so, '') AS INTEGER)) AS so_recorded
    FROM pitchers
    WHERE {where_sql}
    GROUP BY team, opponent;
    """

    rows = conn.execute(sql, params).fetchall()
    splits = {}
    for r in rows:
        d = dict(r)
        raw_team = d["team"]
        raw_opp = d["opponent"]
        team = normalize_team(raw_team)
        opp = normalize_team(raw_opp)
        if not team or not opp:
            continue

        key = (team, opp)
        cur = splits.get(
            key,
            {
                "hits_allowed": 0,
                "bb_issued": 0,
                "so_recorded": 0,
            },
        )
        cur["hits_allowed"] += d["hits_allowed"] or 0
        cur["bb_issued"] += d["bb_issued"] or 0
        cur["so_recorded"] += d["so_recorded"] or 0
        splits[key] = cur

    logger.debug("Pitching splits map size: %d", len(splits))
    sample_keys = list(splits.keys())[:10]
    logger.debug("Pitching splits sample keys: %s", sample_keys)
    return splits


def get_team_head_to_head(conn, season_label=None, regular_only=False):
    """
    Build head-to-head records: wins/losses, runs for/against,
    plus batting stats (hits/hr/2B/3B/SO/BB) for every ordered team/opponent pair.

    If the 'against' batting stats are missing for a pair (team, opponent),
    we fall back to the pitchers table for:
        hits_against, bb_against, so_against.
    """
    # Game-based W/L/R
    rows = get_team_game_results(conn, season_label, regular_only=regular_only)
    if not rows:
        logger.debug(
            "No game results for head_to_head (season=%r, regular_only=%r)",
            season_label,
            regular_only,
        )
        return {"teams": [], "records": []}

    teams = sorted({r["team"] for r in rows})
    records_map = {}

    # First: wins / losses / runs
    for r in rows:
        key = (r["team"], r["opponent"])
        rec = records_map.setdefault(
            key,
            {
                "team": r["team"],
                "opponent": r["opponent"],
                "wins": 0,
                "losses": 0,
                "runs_for": 0,
                "runs_against": 0,
                # batting stats placeholders
                "hits_for": 0,
                "hits_against": 0,
                "hr_for": 0,
                "hr_against": 0,
                "doubles_for": 0,
                "doubles_against": 0,
                "triples_for": 0,
                "triples_against": 0,
                "so_for": 0,
                "so_against": 0,
                "bb_for": 0,
                "bb_against": 0,
            },
        )

        if r["is_win"]:
            rec["wins"] += 1
        if r["is_loss"]:
            rec["losses"] += 1
        rec["runs_for"] += r["runs_for"]
        rec["runs_against"] += r["runs_against"]

    # Second: batting stats by team/opponent
    batting_map = get_batting_splits_by_team_opponent(
        conn,
        season_label,
        regular_only=regular_only,
    )
    pitching_map = get_pitching_splits_by_team_opponent(
        conn,
        season_label,
        regular_only=regular_only,
    )

    # Merge batting + pitching into each record.
    all_keys = set(records_map.keys()) | set(batting_map.keys())

    merged_records = []

    for (team, opponent) in sorted(all_keys):
        rec = records_map.get(
            (team, opponent),
            {
                "team": team,
                "opponent": opponent,
                "wins": 0,
                "losses": 0,
                "runs_for": 0,
                "runs_against": 0,
                "hits_for": 0,
                "hits_against": 0,
                "hr_for": 0,
                "hr_against": 0,
                "doubles_for": 0,
                "doubles_against": 0,
                "triples_for": 0,
                "triples_against": 0,
                "so_for": 0,
                "so_against": 0,
                "bb_for": 0,
                "bb_against": 0,
            },
        )

        bat_for = batting_map.get((team, opponent))
        bat_against = batting_map.get((opponent, team))
        pitch_for = pitching_map.get((team, opponent))

        # 'For' side: purely from batting (team's hitters)
        if bat_for:
            rec["hits_for"] = bat_for["hits_for"]
            rec["hr_for"] = bat_for["hr_for"]
            rec["doubles_for"] = bat_for["doubles_for"]
            rec["triples_for"] = bat_for["triples_for"]
            rec["so_for"] = bat_for["so_for"]
            rec["bb_for"] = bat_for["bb_for"]

        # 'Against' side: opponent batting
        if bat_against:
            rec["hits_against"] = bat_against["hits_for"]
            rec["hr_against"] = bat_against["hr_for"]
            rec["doubles_against"] = bat_against["doubles_for"]
            rec["triples_against"] = bat_against["triples_for"]
            rec["so_against"] = bat_against["so_for"]
            rec["bb_against"] = bat_against["bb_for"]

        # Fallback to pitching if still zero for some categories
        if pitch_for:
            if rec["hits_against"] == 0:
                rec["hits_against"] = pitch_for["hits_allowed"]
            if rec["so_against"] == 0:
                rec["so_against"] = pitch_for["so_recorded"]
            if rec["bb_against"] == 0:
                rec["bb_against"] = pitch_for["bb_issued"]

        merged_records.append(rec)

    logger.debug(
        "get_team_head_to_head -> %d teams, %d records",
        len(teams),
        len(merged_records),
    )
    return {"teams": teams, "records": merged_records}


def get_most_consecutive_vs_same(
    conn,
    season_label=None,
    limit=25,
    regular_only=False,
):
    """
    Most consecutive wins over the same opponent (directional).
    i.e. York's longest win streak vs Lancaster, etc.
    Also marks whether that streak is active.
    """
    games = _get_parsed_games(conn, season_label, regular_only=regular_only)
    if not games:
        return []
    games.sort(key=lambda g: (g.get("sort_key") or 0, g["gameid"]))

    # We track current streak per (team, opponent)
    current = {}
    best = {}  # best per (team, opponent)

    def update_best(team, opponent, streak_len, start_date, end_date):
        key = (team, opponent)
        existing = best.get(key)
        if not existing or streak_len > existing["streak_len"]:
            best[key] = {
                "team": team,
                "opponent": opponent,
                "streak_len": streak_len,
                "start_date": start_date,
                "end_date": end_date,
            }

    for g in games:
        date = g.get("date_display") or g.get("raw_date")
        home = g.get("home")
        away = g.get("away")
        hs = g["home_score"]
        as_ = g["away_score"]

        if hs == as_:
            # tie/unknown, resets both directions for this pair
            for pair in [(home, away), (away, home)]:
                current[pair] = {"len": 0, "start_date": None}
            continue

        winner = home if hs > as_ else away
        loser = away if winner == home else home

        # winning direction
        key_win = (winner, loser)
        st = current.get(key_win, {"len": 0, "start_date": None})
        if st["len"] == 0:
            st["start_date"] = date
        st["len"] += 1
        current[key_win] = st
        update_best(
            winner,
            loser,
            st["len"],
            st["start_date"],
            date,
        )

        # losing direction is broken
        key_lose = (loser, winner)
        current[key_lose] = {"len": 0, "start_date": None}

    # collect best values, determine active
    rows = []
    for (team, opponent), info in best.items():
        cur_info = current.get((team, opponent), {"len": 0})
        active = cur_info.get("len", 0) == info["streak_len"] and info["streak_len"] > 0
        rows.append(
            {
                "team": team,
                "opponent": opponent,
                "streak_len": info["streak_len"],
                "start_date": info["start_date"],
                "end_date": info["end_date"],
                "season": season_label or "all",
                "active": active,
            }
        )

    rows.sort(key=lambda r: r["streak_len"], reverse=True)
    logger.debug("get_most_consecutive_vs_same -> %d rows", len(rows))
    return rows[:limit]


# --- team leaderboard API routes -----------------------------------------


@app.get("/api/teams/stat_totals")
def api_teams_stat_totals():
    """
    Team stat leaders from batters/pitchers.
    Example:
      /api/teams/stat_totals?source=batting&stat=h&season=ALPB- 2025&limit=20
      /api/teams/stat_totals?source=batting&stat=h&season=regular_only
      source: batting|pitching
      stat: column name, e.g. h, hr, so, ip
    """
    conn = get_db()
    source = request.args.get("source", "batting")
    stat_col = request.args.get("stat", "h")
    season_label = request.args.get("season")
    limit = int(request.args.get("limit", 25))

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    rows = get_team_stat_totals(
        conn,
        source,
        stat_col,
        season_for_query,
        limit=limit,
        regular_only=regular_only,
    )

    return jsonify(
        {
            "source": source,
            "stat": stat_col,
            "season": season_label or "all",
            "regular_only": regular_only,
            "rows": rows,
        }
    )


@app.get("/api/teams/list")
def api_teams_list():
    """List distinct team names for dropdowns (same as player_teams)."""
    return api_player_teams()


@app.get("/api/teams/best_players")
def api_teams_best_players():
    """
    Team's best player in each batting stat.
    Query: team=Required, season=Optional, regular_only when season=regular_only
    """
    conn = get_db()
    team = request.args.get("team", "").strip()
    season_label = request.args.get("season")
    regular_only = season_label == "regular_only"
    if not team:
        return jsonify({"error": "team required"}), 400
    rows = get_team_best_players(conn, team, season_label, regular_only=regular_only)
    return jsonify({"team": team, "season": season_label or "all", "rows": rows})


@app.get("/api/teams/rankings")
def api_teams_rankings():
    """
    Where teams rank in every stat (all-time or season).
    Query: source=batting|pitching, season=Optional, regular_only when season=regular_only
    """
    conn = get_db()
    source = request.args.get("source", "batting")
    season_label = request.args.get("season")
    regular_only = season_label == "regular_only"
    data = get_team_rankings_all_stats(
        conn, source, season_label, regular_only=regular_only
    )
    return jsonify({
        "source": source,
        "season": season_label or "all",
        "regular_only": regular_only,
        "rankings": data,
    })


@app.get("/api/teams/game_logs")
def api_teams_game_logs():
    """
    Team game logs: team totals per game for a given team and season.
    Query: team=Required, season=Required
    """
    conn = get_db()
    team = request.args.get("team", "").strip()
    season_label = request.args.get("season", "").strip()
    regular_only = request.args.get("regular_only") == "1"
    if not team or not season_label:
        return jsonify({"error": "team and season required"}), 400
    rows = get_team_game_logs(conn, team, season_label, regular_only=regular_only)
    return jsonify({"team": team, "season": season_label, "rows": rows})


@app.get("/api/teams/single_game_records")
def api_teams_single_game_records():
    """
    Most H, RBI, R, HR in a single game (team totals). Optional team filter.
    Query: team=Optional, season=Optional, regular_only when season=regular_only
    """
    conn = get_db()
    team = request.args.get("team", "").strip() or None
    season_label = request.args.get("season")
    regular_only = season_label == "regular_only"
    data = get_team_single_game_records(
        conn, team=team, season_label=season_label, regular_only=regular_only
    )
    return jsonify({
        "team": team,
        "season": season_label or "all",
        "regular_only": regular_only,
        "records": data,
    })


@app.get("/api/teams/streaks")
def api_teams_streaks():
    """
    Best win and loss streak per team.
    Example:
      /api/teams/streaks?season=ALPB- 2025
      /api/teams/streaks?season=regular_only
    """
    conn = get_db()
    season_label = request.args.get("season")

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    rows = get_team_win_loss_streaks(
        conn,
        season_for_query,
        regular_only=regular_only,
    )

    return jsonify(
        {
            "season": season_label or "all",
            "regular_only": regular_only,
            "rows": rows,
        }
    )


@app.get("/api/teams/head_to_head")
def api_teams_head_to_head():
    """
    Head-to-head records between every pair of teams.
    Optional query:
      ?team=York Revolution   -> filter records for that team only
      &season=regular_only    -> all regular seasons, no postseason
    """
    conn = get_db()
    season_label = request.args.get("season")
    team_filter = request.args.get("team")

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    data = get_team_head_to_head(
        conn,
        season_for_query,
        regular_only=regular_only,
    )
    teams = data["teams"]
    records = data["records"]

    if team_filter:
        records = [r for r in records if r["team"] == team_filter]

    return jsonify(
        {
            "season": season_label or "all",
            "regular_only": regular_only,
            "teams": teams,
            "records": records,
        }
    )


@app.get("/api/teams/most_consecutive_vs_same")
def api_teams_most_consecutive_vs_same():
    """
    Most consecutive wins over the same opponent.
    Example:
      /api/teams/most_consecutive_vs_same?season=ALPB- 2025&limit=25
      /api/teams/most_consecutive_vs_same?season=regular_only&limit=25
    """
    conn = get_db()
    season_label = request.args.get("season")
    limit = int(request.args.get("limit", 25))

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    rows = get_most_consecutive_vs_same(
        conn,
        season_for_query,
        limit=limit,
        regular_only=regular_only,
    )
    return jsonify(
        {
            "season": season_label or "all",
            "regular_only": regular_only,
            "rows": rows,
        }
    )


def _get_batting_by_team_opp_date(conn, season_label=None, regular_only=False):
    """
    Aggregate batting stats by (team, opponent, season, date).
    Used to attach hits/HR per game for team trend windows.
    """
    logger.debug(
        "Computing batting splits by team/opponent/date (season=%r regular_only=%r)",
        season_label,
        regular_only,
    )

    where_clauses = [SEASON_FILTER_PLAYERS, "team IS NOT NULL", "opponent IS NOT NULL"]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        team,
        opponent,
        season,
        date,
        SUM(CAST(NULLIF(h, '') AS INTEGER))      AS hits_for,
        SUM(CAST(NULLIF(hr, '') AS INTEGER))     AS hr_for,
        SUM(CAST(NULLIF(col_2b, '') AS INTEGER)) AS doubles_for,
        SUM(CAST(NULLIF(col_3b, '') AS INTEGER)) AS triples_for
    FROM batters
    WHERE {where_sql}
    GROUP BY team, opponent, season, date;
    """

    rows = conn.execute(sql, params).fetchall()
    batting_map = {}

    for r in rows:
        d = dict(r)
        raw_team = d["team"]
        raw_opp = d["opponent"]
        season = d["season"]
        raw_date = d["date"]

        team = normalize_team(raw_team)
        opp = normalize_team(raw_opp)
        if not team or not opp:
            continue

        sort_key = _parse_sort_key(raw_date, season)
        if sort_key is None:
            continue

        key = (team, opp, sort_key)
        batting_map[key] = {
            "hits_for": d["hits_for"] or 0,
            "hr_for": d["hr_for"] or 0,
            "doubles_for": d["doubles_for"] or 0,
            "triples_for": d["triples_for"] or 0,
        }

    logger.debug("_get_batting_by_team_opp_date map size: %d", len(batting_map))
    return batting_map


def get_team_game_results_with_batting(conn, season_label=None, regular_only=False):
    """
    Flatten games into per-team results (one row per team per game),
    including runs, W/L, AND hits/HR for & against using batters table.

    This is used for sliding-window team trends.
    """
    games = _get_parsed_games(conn, season_label, regular_only=regular_only)
    batting_map = _get_batting_by_team_opp_date(
        conn,
        season_label,
        regular_only=regular_only,
    )

    results = []

    for g in games:
        sort_key = g["sort_key"]
        season = g["seasonlabel"]
        date_display = g["date_display"]
        home = g["home"]
        away = g["away"]
        hs = g["home_score"]
        as_ = g["away_score"]

        # Home view
        bat_for_home = batting_map.get((home, away, sort_key))
        bat_against_home = batting_map.get((away, home, sort_key))

        results.append(
            {
                "team": home,
                "opponent": away,
                "season": season,
                "date": date_display,
                "sort_key": sort_key,
                "runs_for": hs,
                "runs_against": as_,
                "is_win": hs > as_,
                "is_loss": hs < as_,
                "hits_for": (bat_for_home or {}).get("hits_for", 0),
                "hits_against": (bat_against_home or {}).get("hits_for", 0),
                "hr_for": (bat_for_home or {}).get("hr_for", 0),
                "hr_against": (bat_against_home or {}).get("hr_for", 0),
            }
        )

        # Away view
        bat_for_away = batting_map.get((away, home, sort_key))
        bat_against_away = batting_map.get((home, away, sort_key))

        results.append(
            {
                "team": away,
                "opponent": home,
                "season": season,
                "date": date_display,
                "sort_key": sort_key,
                "runs_for": as_,
                "runs_against": hs,
                "is_win": as_ > hs,
                "is_loss": as_ < hs,
                "hits_for": (bat_for_away or {}).get("hits_for", 0),
                "hits_against": (bat_against_away or {}).get("hits_for", 0),
                "hr_for": (bat_for_away or {}).get("hr_for", 0),
                "hr_against": (bat_against_away or {}).get("hr_for", 0),
            }
        )

    logger.debug(
        "get_team_game_results_with_batting -> %d team-game rows (season=%r regular_only=%r)",
        len(results),
        season_label,
        regular_only,
    )
    return results


def get_team_trends(conn, span_len=10, season_label=None, regular_only=False):
    """
    For each team, compute best span_len-game spans for:
      - Wins (best stretch)
      - Losses (worst stretch)
      - Runs for / against
      - Hits for / against
      - HR for / against

    Returns one row per team with metrics + span start/end dates.
    """
    try:
        span_len = int(span_len)
    except Exception:
        span_len = 10

    if span_len <= 0:
        span_len = 1

    rows = get_team_game_results_with_batting(
        conn,
        season_label,
        regular_only=regular_only,
    )
    if not rows:
        return []

    by_team: dict[str, list[dict]] = {}
    for r in rows:
        team = r["team"]
        by_team.setdefault(team, []).append(r)

    results = []

    for team, logs in by_team.items():
        # Ensure chronological order
        logs.sort(
            key=lambda x: (
                x.get("sort_key") or 0,
                x.get("date") or "",
                x.get("opponent") or "",
            )
        )

        if len(logs) < span_len:
            continue

        # Track best values + their spans
        best = {
            "wins": None, "wins_span": None,
            "losses": None, "losses_span": None,
            "runs_for": None, "runs_for_span": None,
            "runs_against": None, "runs_against_span": None,
            "hits_for": None, "hits_for_span": None,
            "hits_against": None, "hits_against_span": None,
            "hr_for": None, "hr_for_span": None,
            "hr_against": None, "hr_against_span": None,
        }

        # Sliding window sums
        sums = {
            "wins": 0,
            "losses": 0,
            "runs_for": 0,
            "runs_against": 0,
            "hits_for": 0,
            "hits_against": 0,
            "hr_for": 0,
            "hr_against": 0,
        }

        start = 0

        for end in range(len(logs)):
            g = logs[end]

            if g["is_win"]:
                sums["wins"] += 1
            if g["is_loss"]:
                sums["losses"] += 1

            sums["runs_for"] += g["runs_for"] or 0
            sums["runs_against"] += g["runs_against"] or 0
            sums["hits_for"] += g["hits_for"] or 0
            sums["hits_against"] += g["hits_against"] or 0
            sums["hr_for"] += g["hr_for"] or 0
            sums["hr_against"] += g["hr_against"] or 0

            # Shrink to span_len
            while (end - start + 1) > span_len:
                g0 = logs[start]
                if g0["is_win"]:
                    sums["wins"] -= 1
                if g0["is_loss"]:
                    sums["losses"] -= 1

                sums["runs_for"] -= g0["runs_for"] or 0
                sums["runs_against"] -= g0["runs_against"] or 0
                sums["hits_for"] -= g0["hits_for"] or 0
                sums["hits_against"] -= g0["hits_against"] or 0
                sums["hr_for"] -= g0["hr_for"] or 0
                sums["hr_against"] -= g0["hr_against"] or 0

                start += 1

            if (end - start + 1) != span_len:
                continue

            span_start_date = logs[start]["date"]
            span_end_date = logs[end]["date"]

            def update_max(key, value):
                if value is None:
                    return
                if best[key] is None or value > best[key]:
                    best[key] = value
                    best[key + "_span"] = {
                        "start_date": span_start_date,
                        "end_date": span_end_date,
                    }

            # Best stretches (max values)
            update_max("wins", sums["wins"])
            update_max("losses", sums["losses"])
            update_max("runs_for", sums["runs_for"])
            update_max("runs_against", sums["runs_against"])
            update_max("hits_for", sums["hits_for"])
            update_max("hits_against", sums["hits_against"])
            update_max("hr_for", sums["hr_for"])
            update_max("hr_against", sums["hr_against"])

        if best["wins"] is None and best["runs_for"] is None:
            continue

        results.append(
            {
                "team": team,
                "span_len": span_len,
                "best_wins": best["wins"],
                "best_wins_start": (best["wins_span"] or {}).get("start_date"),
                "best_wins_end": (best["wins_span"] or {}).get("end_date"),
                "worst_losses": best["losses"],
                "worst_losses_start": (best["losses_span"] or {}).get("start_date"),
                "worst_losses_end": (best["losses_span"] or {}).get("end_date"),
                "most_runs_for": best["runs_for"],
                "most_runs_for_start": (best["runs_for_span"] or {}).get("start_date"),
                "most_runs_for_end": (best["runs_for_span"] or {}).get("end_date"),
                "most_runs_against": best["runs_against"],
                "most_runs_against_start": (best["runs_against_span"] or {}).get("start_date"),
                "most_runs_against_end": (best["runs_against_span"] or {}).get("end_date"),
                "most_hits_for": best["hits_for"],
                "most_hits_for_start": (best["hits_for_span"] or {}).get("start_date"),
                "most_hits_for_end": (best["hits_for_span"] or {}).get("end_date"),
                "most_hits_against": best["hits_against"],
                "most_hits_against_start": (best["hits_against_span"] or {}).get("start_date"),
                "most_hits_against_end": (best["hits_against_span"] or {}).get("end_date"),
                "most_hr_for": best["hr_for"],
                "most_hr_for_start": (best["hr_for_span"] or {}).get("start_date"),
                "most_hr_for_end": (best["hr_for_span"] or {}).get("end_date"),
                "most_hr_against": best["hr_against"],
                "most_hr_against_start": (best["hr_against_span"] or {}).get("start_date"),
                "most_hr_against_end": (best["hr_against_span"] or {}).get("end_date"),
            }
        )

    # default sort: best winning stretch first
    results.sort(key=lambda r: (r["best_wins"] or 0), reverse=True)
    logger.debug("get_team_trends -> %d teams", len(results))
    return results


@app.get("/api/teams/trends")
def api_teams_trends():
    """
    Team trends over X-game spans.

    Example:
      /api/teams/trends?span_len=10&season=ALPB- 2025
      /api/teams/trends?span_len=10&season=regular_only

    Returns, per team:
      - best_wins, best_wins_start, best_wins_end
      - worst_losses, worst_losses_start, worst_losses_end
      - most_runs_for / against + dates
      - most_hits_for / against + dates
      - most_hr_for / against + dates
    """
    conn = get_db()
    season_label = request.args.get("season")
    span_len = request.args.get("span_len", "10")

    regular_only = season_label == "regular_only"

    if not season_label or season_label.lower() == "all" or season_label == "regular_only":
        season_for_query = None
    else:
        season_for_query = season_label

    rows = get_team_trends(
        conn,
        span_len=span_len,
        season_label=season_for_query,
        regular_only=regular_only,
    )

    return jsonify(
        {
            "season": season_label or "all",
            "span_len": int(span_len) if str(span_len).isdigit() else 10,
            "regular_only": regular_only,
            "rows": rows,
        }
    )


def get_player_career_summary(conn, player_id):
    """
    Compute a simple career summary + derived stats for a player,
    for use in the compare tool.
    """
    player_id_str = str(player_id)

    # Determine batter vs pitcher the same way as in get_player_profile
    has_pitch_row = conn.execute(
        f"""
        SELECT 1 FROM pitchers
        WHERE player_id = ?
          AND {SEASON_FILTER_PLAYERS}
        LIMIT 1;
        """,
        (player_id_str,),
    ).fetchone()

    if has_pitch_row:
        player_type = "pitcher"
        table = "pitchers"
    else:
        player_type = "batter"
        table = "batters"

    if player_type == "batter":
        sql = f"""
        SELECT
            player_id,
            player,
            MAX(team) AS last_team,
            SUM(CAST(NULLIF(h, '')   AS REAL)) AS H,
            SUM(CAST(NULLIF(col_2b, '') AS REAL)) AS _2B,
            SUM(CAST(NULLIF(col_3b, '') AS REAL)) AS _3B,
            SUM(CAST(NULLIF(hr, '')  AS REAL)) AS HR,
            SUM(CAST(NULLIF(r, '')   AS REAL)) AS R,
            SUM(CAST(NULLIF(rbi, '') AS REAL)) AS RBI,
            SUM(CAST(NULLIF(bb, '')  AS REAL)) AS BB,
            SUM(CAST(NULLIF(so, '')  AS REAL)) AS SO,
            SUM(CAST(NULLIF(sb, '')  AS REAL)) AS SB,
            SUM(CAST(NULLIF(ab, '')  AS REAL)) AS AB
        FROM batters
        WHERE player_id = ?
          AND {SEASON_FILTER_PLAYERS}
        GROUP BY player_id, player;
        """
        row = conn.execute(sql, (player_id_str,)).fetchone()
        if not row:
            return None

        d = dict(row)
        H = d.get("H") or 0.0
        _2B = d.get("_2B") or 0.0
        _3B = d.get("_3B") or 0.0
        HR = d.get("HR") or 0.0
        AB = d.get("AB") or 0.0
        BB = d.get("BB") or 0.0

        singles = max(H - _2B - _3B - HR, 0.0)

        if AB > 0:
            avg = H / AB
            slg = (singles + 2 * _2B + 3 * _3B + 4 * HR) / AB
        else:
            avg = 0.0
            slg = 0.0

        denom_ob = AB + BB
        obp = (H + BB) / denom_ob if denom_ob > 0 else 0.0
        ops = obp + slg

        return {
            "player_id": player_id_str,
            "player": d["player"],
            "team": d["last_team"],
            "player_type": "batter",
            "totals": {
                "AB": int(AB),
                "H": int(H),
                "2B": int(_2B),
                "3B": int(_3B),
                "HR": int(HR),
                "R": int(d.get("R") or 0),
                "RBI": int(d.get("RBI") or 0),
                "BB": int(BB),
                "SO": int(d.get("SO") or 0),
                "SB": int(d.get("SB") or 0),
            },
            "rates": {
                "AVG": round(avg, 3),
                "OBP": round(obp, 3),
                "SLG": round(slg, 3),
                "OPS": round(ops, 3),
            },
        }

    else:
        # pitcher
        sql = f"""
        SELECT
            player_id,
            player,
            MAX(team) AS last_team,
            SUM(CAST(NULLIF(ip, '')  AS REAL)) AS IP,
            SUM(CAST(NULLIF(so, '')  AS REAL)) AS SO,
            SUM(CAST(NULLIF(bb, '')  AS REAL)) AS BB,
            SUM(CAST(NULLIF(h, '')   AS REAL)) AS H,
            SUM(CAST(NULLIF(r, '')   AS REAL)) AS R,
            SUM(CAST(NULLIF(er, '')  AS REAL)) AS ER,
            SUM(CAST(NULLIF(sv, '')  AS REAL)) AS SV,
            SUM(CAST(NULLIF(bf, '')  AS REAL)) AS BF
        FROM pitchers
        WHERE player_id = ?
          AND {SEASON_FILTER_PLAYERS}
        GROUP BY player_id, player;
        """
        row = conn.execute(sql, (player_id_str,)).fetchone()
        if not row:
            return None

        d = dict(row)
        IP = float(d.get("IP") or 0.0)
        ER = float(d.get("ER") or 0.0)
        BB = float(d.get("BB") or 0.0)
        H = float(d.get("H") or 0.0)
        SO = float(d.get("SO") or 0.0)

        if IP > 0:
            era = 9.0 * ER / IP
            whip = (BB + H) / IP
            k9 = 9.0 * SO / IP
            bb9 = 9.0 * BB / IP
        else:
            era = whip = k9 = bb9 = 0.0

        return {
            "player_id": player_id_str,
            "player": d["player"],
            "team": d["last_team"],
            "player_type": "pitcher",
            "totals": {
                "IP": round(IP, 1),
                "SO": int(SO),
                "BB": int(BB),
                "H": int(H),
                "R": int(d.get("R") or 0),
                "ER": int(ER),
                "SV": int(d.get("SV") or 0),
                "BF": int(d.get("BF") or 0),
            },
            "rates": {
                "ERA": round(era, 2),
                "WHIP": round(whip, 2),
                "K9": round(k9, 2),
                "BB9": round(bb9, 2),
            },
        }


@app.get("/api/compare_players")
def api_compare_players():
    """
    Compare two players by career summary.

    Example:
      /api/compare_players?player1_id=123&player2_id=456
    """
    conn = get_db()
    p1_id = request.args.get("player1_id")
    p2_id = request.args.get("player2_id")

    if not p1_id or not p2_id:
        return jsonify({"error": "Missing player1_id or player2_id"}), 400

    p1 = get_player_career_summary(conn, p1_id)
    p2 = get_player_career_summary(conn, p2_id)

    if not p1 or not p2:
        return jsonify({"error": "One or both players not found"}), 404

    return jsonify({"player1": p1, "player2": p2})

# ---------------------------------------------------------------------
# Multi-stat finder helpers (career / season / rolling window)
# ---------------------------------------------------------------------

def _parse_multi_conditions(args):
    """
    Parse stat0/min0, stat1/min1, ... into a list of:
    [{"stat": "h", "min_value": 100.0}, ...]
    """
    conditions = []
    idx = 0
    while True:
        stat_key = f"stat{idx}"
        min_key = f"min{idx}"
        stat = args.get(stat_key)
        if stat is None:
            break
        min_str = args.get(min_key, "")
        try:
            min_val = float(min_str)
        except (TypeError, ValueError):
            idx += 1
            continue
        conditions.append({"stat": stat, "min_value": min_val})
        idx += 1
    return conditions

def _build_multi_where_and_params(base_filter, season_label, team):
    """
    Build WHERE + params for batters/pitchers.

    season_label:
      - "" or None         => all regular seasons (no postseason filter here)
      - "regular_only"     => all regular seasons (we'll handle postseason
                              exclusion elsewhere, e.g., in career mode)
      - "ALPB- 2022", etc  => specific season only
    """
    where_parts = [base_filter]
    params = []

    # Specific season label (e.g. "ALPB- 2022")
    if season_label and season_label not in ("", "regular_only"):
        where_parts.append("season = ?")
        params.append(season_label)

    if team:
        where_parts.append("team = ?")
        params.append(team)

    return " AND ".join(where_parts), params

def get_multi_season_records(conn, category, season_label, team, conditions, limit=200):
    """
    Multi-stat over a *single season*.

    Implementation:
      - Pull per-game rows from batters/pitchers.
      - Aggregate in Python by (player_id, season) across ALL teams.
      - Apply thresholds in Python.
    """
    if not conditions:
        return []

    if category == "pitching":
        table = "pitchers"
        base_filter = SEASON_FILTER_PITCHERS
    else:
        table = "batters"
        base_filter = SEASON_FILTER_PLAYERS

    where_sql, params = _build_multi_where_and_params(base_filter, season_label, team)

    # Stats we need to sum
    stat_cols = [c["stat"] for c in conditions]

    select_cols = [
        "player_id",
        "player",
        "team",
        "season",
        "date",
    ] + stat_cols

    sql = f"""
        SELECT
            {", ".join(select_cols)}
        FROM {table}
        WHERE {where_sql}
        ORDER BY player_id, season, date
    """

    raw_rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not raw_rows:
        logger.debug("get_multi_season_records -> 0 raw rows after SELECT")
        return []

    from collections import defaultdict

    def safe_val(v):
        if v is None or v == "":
            return 0.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    # Aggregate by (player_id, season) across all teams
    by_player_season = defaultdict(lambda: {
        "player_id": None,
        "player": None,
        "team": None,
        "season": None,
        "games": 0,
        "start_date": None,
        "end_date": None,
    })

    # Initialize totals for each stat in each group
    for row in raw_rows:
        key = (row["player_id"], row["season"])
        agg = by_player_season[key]

        if agg["player_id"] is None:
            agg["player_id"] = row["player_id"]
            agg["player"] = row["player"]
            agg["team"] = row["team"]      # will be overridden if they change teams
            agg["season"] = row["season"]
            # init stat totals
            for col in stat_cols:
                agg[col] = 0.0

        # If the player changed teams mid-season, keep the latest team label
        if row.get("team"):
            agg["team"] = row["team"]

        # Game count
        agg["games"] += 1

        # Track season start/end dates
        d = row.get("date")
        if d is not None:
            if agg["start_date"] is None or d < agg["start_date"]:
                agg["start_date"] = d
            if agg["end_date"] is None or d > agg["end_date"]:
                agg["end_date"] = d

        # Add stats
        for col in stat_cols:
            agg[col] += safe_val(row.get(col))

    aggregated_rows = list(by_player_season.values())

    # Enforce thresholds in Python
    filtered = _filter_multi_rows(aggregated_rows, conditions)

    # Sort by the primary stat desc, then by games desc so the “top season” looks right
    primary_stat = conditions[0]["stat"]
    filtered.sort(
        key=lambda r: ((r.get(primary_stat) or 0.0) * -1, -(r.get("games") or 0)),
    )

    logger.debug(
        "get_multi_season_records (python) -> %d raw groups, %d after filtering",
        len(aggregated_rows),
        len(filtered),
    )

    return filtered[:limit]



def get_multi_career_records(conn, category, team, conditions, limit=200):
    """
    Multi-stat across *entire regular-season career*.

    Implementation:
      - Regular seasons ONLY.
      - Aggregate in Python by player_id across all seasons.
      - Track first_season / last_season and total games.
    """
    if not conditions:
        return []

    if category == "pitching":
        table = "pitchers"
        base_filter = SEASON_FILTER_PITCHERS
    else:
        table = "batters"
        base_filter = SEASON_FILTER_PLAYERS

    # Regular seasons ONLY
    where_parts = [base_filter]
    params = []

    # Exclude playoffs / World Series etc the same way other endpoints do
    _apply_regular_season_filter(where_parts, "season")

    if team:
        where_parts.append("team = ?")
        params.append(team)

    where_sql = " AND ".join(where_parts)

    stat_cols = [c["stat"] for c in conditions]

    select_cols = [
        "player_id",
        "player",
        "team",
        "season",
        "date",
    ] + stat_cols

    sql = f"""
        SELECT
            {", ".join(select_cols)}
        FROM {table}
        WHERE {where_sql}
        ORDER BY player_id, season, date
    """

    raw_rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not raw_rows:
        logger.debug("get_multi_career_records -> 0 raw rows after SELECT")
        return []

    from collections import defaultdict

    def safe_val(v):
        if v is None or v == "":
            return 0.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    # Aggregate by player_id across all seasons
    by_player = defaultdict(lambda: {
        "player_id": None,
        "player": None,
        "team": None,
        "first_season": None,
        "last_season": None,
        "games": 0,
    })

    for row in raw_rows:
        key = row["player_id"]
        agg = by_player[key]

        if agg["player_id"] is None:
            agg["player_id"] = row["player_id"]
            agg["player"] = row["player"]
            agg["team"] = row["team"]
            # init stat totals
            for col in stat_cols:
                agg[col] = 0.0

        # If they bounce around teams, keep the latest non-empty team label
        if row.get("team"):
            agg["team"] = row["team"]

        # Update seasons
        season_label = row.get("season")
        if season_label is not None:
            if agg["first_season"] is None or season_label < agg["first_season"]:
                agg["first_season"] = season_label
            if agg["last_season"] is None or season_label > agg["last_season"]:
                agg["last_season"] = season_label

        # Count games
        agg["games"] += 1

        # Add stats
        for col in stat_cols:
            agg[col] += safe_val(row.get(col))

    aggregated_rows = list(by_player.values())

    # Enforce thresholds in Python
    filtered = _filter_multi_rows(aggregated_rows, conditions)

    primary_stat = conditions[0]["stat"]
    filtered.sort(
        key=lambda r: ((r.get(primary_stat) or 0.0) * -1, -(r.get("games") or 0)),
    )

    logger.debug(
        "get_multi_career_records (python) -> %d raw players, %d after filtering",
        len(aggregated_rows),
        len(filtered),
    )

    return filtered[:limit]




def get_multi_span_records(conn, category, season_label, team, conditions, span_len, limit=200):
    """
    Multi-stat finder over a *rolling N-game window*.
    We do the rolling-window logic in Python so the thresholds are applied cleanly.
    """
    if not conditions or not span_len or span_len <= 0:
        return []

    if category == "pitching":
        table = "pitchers"
        base_filter = SEASON_FILTER_PITCHERS
    else:
        table = "batters"
        base_filter = SEASON_FILTER_PLAYERS

    where_sql, params = _build_multi_where_and_params(base_filter, season_label, team)

    stat_cols = [c["stat"] for c in conditions]

    select_cols = [
        "player_id",
        "player",
        "team",
        "season",
        "date",
    ] + stat_cols

    sql = f"""
        SELECT
            {", ".join(select_cols)}
        FROM {table}
        WHERE {where_sql}
        ORDER BY player_id, season, date
    """

    raw_rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not raw_rows:
        return []

    # Group by player + season so windows don't cross seasons
    from collections import defaultdict

    by_player_season = defaultdict(list)
    for row in raw_rows:
        key = (row["player_id"], row["season"])
        by_player_season[key].append(row)

    results = []

    def safe_val(v):
        if v is None or v == "":
            return 0.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    for (player_id, season), games in by_player_season.items():
        if len(games) < span_len:
            continue

        # Sliding window over that player's games in that season
        for start_idx in range(0, len(games) - span_len + 1):
            window = games[start_idx:start_idx + span_len]

            totals = {}
            meets_all = True
            for cond in conditions:
                col = cond["stat"]
                min_val = float(cond["min_value"])
                total = sum(safe_val(g[col]) for g in window)
                totals[col] = total
                if total < min_val:
                    meets_all = False
                    break

            if not meets_all:
                continue

            first = window[0]
            last = window[-1]

            result_row = {
                "player_id": first["player_id"],
                "player": first["player"],
                "team": first["team"],
                "season": first["season"],
                "games": span_len,
                "span_len": span_len,
                "start_date": first.get("date"),
                "end_date": last.get("date"),
            }
            result_row.update(totals)
            results.append(result_row)

    if not results:
        logger.debug("get_multi_span_records -> 0 rows after scanning spans")
        return []

    # Safety: enforce thresholds in Python as well
    filtered = _filter_multi_rows(results, conditions)

    primary_stat = conditions[0].get("stat")
    filtered.sort(key=lambda r: r.get(primary_stat) or 0.0, reverse=True)
    logger.debug(
        "get_multi_span_records -> %d raw rows, %d after filtering",
        len(results),
        len(filtered),
    )
    return filtered[:limit]



# ---------------------------------------------------------------------
# Multi-stat Finder API
# ---------------------------------------------------------------------

@app.get("/api/leaderboards/multi")
def api_leaderboards_multi():
    """
    Multi-stat finder.

    Query params:
      category = "batting" or "pitching"
      season_label = "" (all) or "regular_only" or "ALPB- 2022", etc
      team = optional team name
      mode = "season" (default), "career", or "rolling"
      span_len = N (for rolling)
      stat0, min0, stat1, min1, ... = stat column + minimum value

    Returns:
      {
        "mode": ...,
        "conditions": [...],
        "rows": [...]
      }
    """
    category = request.args.get("category", "batting")
    if category not in ("batting", "pitching"):
        category = "batting"

    season_label = request.args.get("season_label", "regular_only")
    team = request.args.get("team", "") or ""
    mode = request.args.get("mode", "season")

    conditions = _parse_multi_conditions(request.args)
    if not conditions:
        return jsonify({"mode": mode, "conditions": [], "rows": []})

    conn = get_db()

    if mode == "career":
        rows = get_multi_career_records(conn, category, team, conditions, limit=200)
    elif mode == "rolling":
        try:
            span_len = int(request.args.get("span_len", "5"))
        except ValueError:
            span_len = 5
        if span_len <= 0:
            span_len = 5
        rows = get_multi_span_records(
            conn,
            category,
            season_label,
            team,
            conditions,
            span_len,
            limit=200,
        )
    else:  # default "season"
        rows = get_multi_season_records(
            conn,
            category,
            season_label,
            team,
            conditions,
            limit=200,
        )
        mode = "season"

    return jsonify(
        {
            "mode": mode,
            "conditions": conditions,
            "rows": rows,
        }
    )


def _filter_multi_rows(rows, conditions):
    """
    Final safety check in Python: make sure every returned row actually
    meets all of the numeric thresholds in *conditions*.

    This protects us even if something odd happens at the SQL layer.
    """
    if not conditions:
        return rows

    filtered = []
    for row in rows:
        ok = True
        for cond in conditions:
            stat = cond.get("stat")
            if not stat:
                continue

            # Threshold we expect
            try:
                min_value = float(cond.get("min_value", 0))
            except (TypeError, ValueError):
                min_value = 0.0

            # Value from the row
            try:
                val_raw = row.get(stat)
                val = float(val_raw) if val_raw not in (None, "") else 0.0
            except (TypeError, ValueError):
                val = 0.0

            if val < min_value:
                ok = False
                break

        if ok:
            filtered.append(row)

    return filtered


# --- Team vs Team "Versus" helpers --------------------------------------


def _compute_versus_games(conn, team_a, team_b, season_label=None, regular_only=False):
    """
    Use _get_parsed_games to get all games, then filter down to matchups
    between team_a and team_b only.
    Returns a list of dicts with parsed scores and metadata.
    """
    if not team_a or not team_b or team_a == team_b:
        return []

    games = _get_parsed_games(conn, season_label, regular_only=regular_only)
    team_a_norm = normalize_team(team_a)
    team_b_norm = normalize_team(team_b)
    if not team_a_norm or not team_b_norm:
        return []

    pair_set = {team_a_norm, team_b_norm}

    series_games = []
    for g in games:
        home = g.get("home")
        away = g.get("away")
        if not home or not away:
            continue
        if {home, away} != pair_set:
            continue
        series_games.append(g)

    return series_games


def _summarize_versus(series_games, team_a, team_b):
    """
    Compute headline rivalry stats:
      - total games
      - wins by team
      - first/last meeting
      - biggest blowout
      - longest win streaks
      - average runs for / against
    """
    team_a_norm = normalize_team(team_a)
    team_b_norm = normalize_team(team_b)
    if not series_games or not team_a_norm or not team_b_norm:
        return {
            "total_games": 0,
            "wins_a": 0,
            "wins_b": 0,
            "avg_runs_a": 0.0,
            "avg_runs_b": 0.0,
            "first_meeting": None,
            "last_meeting": None,
            "biggest_blowout": None,
            "longest_streak_a": {"length": 0},
            "longest_streak_b": {"length": 0},
        }

    total_games = 0
    wins_a = 0
    wins_b = 0
    runs_a = 0
    runs_b = 0

    # streaks
    cur_streak_a = 0
    cur_streak_b = 0
    best_streak_a = {"length": 0}
    best_streak_b = {"length": 0}

    # blowout
    biggest = None  # (run_diff_abs, game_dict, winner_name, loser_name)

    # Assuming series_games already sorted by sort_key in _get_parsed_games
    first_meeting = None
    last_meeting = None

    for g in series_games:
        total_games += 1
        home = g["home"]
        away = g["away"]
        hs = g["home_score"]
        as_ = g["away_score"]
        rd = hs - as_

        # Determine winner from perspective of A/B
        if hs > as_:
            winner = home
            loser = away
        elif as_ > hs:
            winner = away
            loser = home
        else:
            winner = None
            loser = None

        # Assign runs_for to A/B
        if home == team_a_norm:
            runs_a += hs
            runs_b += as_
        elif home == team_b_norm:
            runs_b += hs
            runs_a += as_
        else:
            # Should not happen if filtering is correct
            continue

        if winner == team_a_norm:
            wins_a += 1
            cur_streak_a += 1
            cur_streak_b = 0
            if cur_streak_a > best_streak_a["length"]:
                best_streak_a = {
                    "length": cur_streak_a,
                    "ending_game": {
                        "seasonlabel": g["seasonlabel"],
                        "date": g["date_display"],
                        "home": home,
                        "away": away,
                        "home_score": hs,
                        "away_score": as_,
                    },
                }
        elif winner == team_b_norm:
            wins_b += 1
            cur_streak_b += 1
            cur_streak_a = 0
            if cur_streak_b > best_streak_b["length"]:
                best_streak_b = {
                    "length": cur_streak_b,
                    "ending_game": {
                        "seasonlabel": g["seasonlabel"],
                        "date": g["date_display"],
                        "home": home,
                        "away": away,
                        "home_score": hs,
                        "away_score": as_,
                    },
                }
        else:
            # tie / malformed; break both streaks
            cur_streak_a = 0
            cur_streak_b = 0

        # biggest blowout (by absolute run diff)
        diff_abs = abs(rd)
        if biggest is None or diff_abs > biggest[0]:
            if winner:
                winner_name = winner
                loser_name = loser
            else:
                winner_name = None
                loser_name = None
            biggest = (
                diff_abs,
                {
                    "seasonlabel": g["seasonlabel"],
                    "date": g["date_display"],
                    "home": home,
                    "away": away,
                    "home_score": hs,
                    "away_score": as_,
                },
                winner_name,
                loser_name,
            )

        # first/last meeting
        if first_meeting is None:
            first_meeting = {
                "seasonlabel": g["seasonlabel"],
                "date": g["date_display"],
                "home": home,
                "away": away,
                "home_score": hs,
                "away_score": as_,
            }
        # since games are sorted chronologically, last_meeting just tracks current
        last_meeting = {
            "seasonlabel": g["seasonlabel"],
            "date": g["date_display"],
            "home": home,
            "away": away,
            "home_score": hs,
            "away_score": as_,
        }

    avg_runs_a = runs_a / total_games if total_games else 0.0
    avg_runs_b = runs_b / total_games if total_games else 0.0

    biggest_payload = None
    if biggest is not None:
        diff_abs, game_info, winner_name, loser_name = biggest
        if winner_name and loser_name:
            biggest_payload = {
                "run_diff": diff_abs,
                "winner": winner_name,
                "loser": loser_name,
                "game": game_info,
            }
        else:
            biggest_payload = {
                "run_diff": diff_abs,
                "winner": None,
                "loser": None,
                "game": game_info,
            }

    return {
        "total_games": total_games,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "avg_runs_a": avg_runs_a,
        "avg_runs_b": avg_runs_b,
        "first_meeting": first_meeting,
        "last_meeting": last_meeting,
        "biggest_blowout": biggest_payload,
        "longest_streak_a": best_streak_a,
        "longest_streak_b": best_streak_b,
    }


def _season_breakdown_versus(series_games, team_a, team_b):
    """
    Return per-season summary between the two teams.
    """
    team_a_norm = normalize_team(team_a)
    team_b_norm = normalize_team(team_b)
    by_season = {}

    for g in series_games:
        season = g["seasonlabel"]
        home = g["home"]
        away = g["away"]
        hs = g["home_score"]
        as_ = g["away_score"]

        rec = by_season.get(
            season,
            {
                "seasonlabel": season,
                "games": 0,
                "wins_a": 0,
                "wins_b": 0,
                "runs_a": 0,
                "runs_b": 0,
            },
        )

        rec["games"] += 1

        if home == team_a_norm:
            rec["runs_a"] += hs
            rec["runs_b"] += as_
            if hs > as_:
                rec["wins_a"] += 1
            elif as_ > hs:
                rec["wins_b"] += 1
        elif home == team_b_norm:
            rec["runs_b"] += hs
            rec["runs_a"] += as_
            if hs > as_:
                rec["wins_b"] += 1
            elif as_ > hs:
                rec["wins_a"] += 1
        else:
            # shouldn't happen
            pass

        by_season[season] = rec

    rows = sorted(by_season.values(), key=lambda r: r["seasonlabel"])
    return rows


def _batting_leaders_versus(conn, team_a, team_b, season_label=None, regular_only=False, limit=25):
    """
    Aggregate batting stats for all players who have appeared in this series.
    We treat both teams symmetrically and then split into team_a / team_b
    based on which side they played more games for in the series.
    """
    team_a_norm = normalize_team(team_a)
    team_b_norm = normalize_team(team_b)
    if not team_a_norm or not team_b_norm or team_a_norm == team_b_norm:
        return {"team_a": [], "team_b": []}

    where_clauses = [
        SEASON_FILTER_PLAYERS,
        "team IS NOT NULL",
        "opponent IS NOT NULL",
    ]
    params = []

    if regular_only:
        _apply_regular_season_filter(where_clauses, "season")

    if season_label and season_label.lower() != "all":
        where_clauses.append("season = ?")
        params.append(season_label)

    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        player_id,
        player,
        team,
        opponent,
        season,
        date,
        CAST(NULLIF(ab, '') AS REAL)      AS ab,
        CAST(NULLIF(h, '') AS REAL)       AS h,
        CAST(NULLIF(hr, '') AS REAL)      AS hr,
        CAST(NULLIF(rbi, '') AS REAL)     AS rbi,
        CAST(NULLIF(sb, '') AS REAL)      AS sb,
        CAST(NULLIF(col_2b, '') AS REAL)  AS col_2b,
        CAST(NULLIF(col_3b, '') AS REAL)  AS col_3b
    FROM batters
    WHERE {where_sql};
    """

    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not rows:
        return {"team_a": [], "team_b": []}

    from collections import defaultdict

    def safe(v):
        if v is None:
            return 0.0
        try:
            return float(v)
        except Exception:
            return 0.0

    players = defaultdict(lambda: {
        "player_id": None,
        "player": None,
        "games": 0,
        "ab": 0.0,
        "h": 0.0,
        "hr": 0.0,
        "rbi": 0.0,
        "sb": 0.0,
        "doubles": 0.0,
        "triples": 0.0,
        "games_as_a": 0,
        "games_as_b": 0,
        "last_team": None,
    })

    for r in rows:
        raw_team = r["team"]
        raw_opp = r["opponent"]
        team_norm = normalize_team(raw_team)
        opp_norm = normalize_team(raw_opp)

        # Only keep rows where the matchup is exactly A vs B
        if not team_norm or not opp_norm:
            continue
        pair = {team_norm, opp_norm}
        if pair != {team_a_norm, team_b_norm}:
            continue

        key = r["player_id"] or r["player"]
        p = players[key]
        if p["player_id"] is None:
            p["player_id"] = r["player_id"]
            p["player"] = r["player"]

        p["games"] += 1
        p["ab"] += safe(r.get("ab"))
        p["h"] += safe(r.get("h"))
        p["hr"] += safe(r.get("hr"))
        p["rbi"] += safe(r.get("rbi"))
        p["sb"] += safe(r.get("sb"))
        p["doubles"] += safe(r.get("col_2b"))
        p["triples"] += safe(r.get("col_3b"))

        if team_norm == team_a_norm:
            p["games_as_a"] += 1
        elif team_norm == team_b_norm:
            p["games_as_b"] += 1

        if team_norm:
            p["last_team"] = team_norm

    all_players = list(players.values())
    if not all_players:
        return {"team_a": [], "team_b": []}

    # Decide which side they "belong" to in the context of this rivalry
    for p in all_players:
        if p["games_as_a"] >= p["games_as_b"]:
            p["side"] = "team_a"
        else:
            p["side"] = "team_b"

        if p["ab"] > 0:
            p["avg"] = p["h"] / p["ab"]
        else:
            p["avg"] = 0.0

    # Split and sort by hits desc, then games desc
    team_a_players = [p for p in all_players if p.get("side") == "team_a"]
    team_b_players = [p for p in all_players if p.get("side") == "team_b"]

    team_a_players.sort(key=lambda p: (-(p["h"]), -(p["games"])))
    team_b_players.sort(key=lambda p: (-(p["h"]), -(p["games"])))

    return {
        "team_a": team_a_players[:limit],
        "team_b": team_b_players[:limit],
    }


@app.get("/api/versus")
def api_versus():
    """
    Team-vs-team history endpoint.

    Query params:
      - team_a (required)
      - team_b (required)
      - season (optional):
          * "regular_only" => all regular seasons, no postseason
          * specific season label (e.g. "ALPB- 2023")
          * "all" or missing => all seasons as in other endpoints
    """
    team_a = request.args.get("team_a") or ""
    team_b = request.args.get("team_b") or ""
    season_label = request.args.get("season")
    logger.debug(
        "/api/versus called team_a=%r team_b=%r season=%r",
        team_a,
        team_b,
        season_label,
    )

    if not team_a or not team_b or team_a == team_b:
        return jsonify(
            {
                "team_a": team_a,
                "team_b": team_b,
                "season": season_label or "all",
                "regular_only": False,
                "summary": None,
                "season_breakdown": [],
                "batting_leaders": {"team_a": [], "team_b": []},
                "games": [],
            }
        )

    regular_only = False
    if season_label == "regular_only":
        season_for_helpers = None
        regular_only = True
    else:
        if not season_label or (isinstance(season_label, str) and season_label.lower() == "all"):
            season_for_helpers = None
        else:
            season_for_helpers = season_label

    conn = get_db()

    series_games = _compute_versus_games(
        conn,
        team_a,
        team_b,
        season_label=season_for_helpers,
        regular_only=regular_only,
    )

    summary = _summarize_versus(series_games, team_a, team_b)
    season_rows = _season_breakdown_versus(series_games, team_a, team_b)

    batting_leaders = _batting_leaders_versus(
        conn,
        team_a,
        team_b,
        season_label=season_for_helpers,
        regular_only=regular_only,
        limit=25,
    )

    # For full game list, return a simpler projection
    games_payload = []
    for g in series_games:
        games_payload.append(
            {
                "gameid": g["gameid"],
                "seasonlabel": g["seasonlabel"],
                "date": g["date_display"],
                "home": g["home"],
                "away": g["away"],
                "home_score": g["home_score"],
                "away_score": g["away_score"],
            }
        )

    return jsonify(
        {
            "team_a": normalize_team(team_a),
            "team_b": normalize_team(team_b),
            "season": season_label or "all",
            "regular_only": regular_only,
            "summary": summary,
            "season_breakdown": season_rows,
            "batting_leaders": batting_leaders,
            "games": games_payload,
        }
    )

def get_games_by_date_with_records(conn, date_iso: str, season_label: str | None = None, regular_only: bool = False):
    """
    For a given calendar date (YYYY-MM-DD), return all games played that day
    plus each team's W-L record *entering* that game in that season.

    Records are computed from all prior games in the same seasonlabel
    (using normalized team names from _get_parsed_games).
    """
    if not date_iso:
        return []

    try:
        dt = datetime.fromisoformat(date_iso)
    except Exception:
        logger.debug("get_games_by_date_with_records: invalid date %r", date_iso)
        return []

    target_ord = dt.toordinal()

    # Get ALL parsed games (optionally restricted by season_label / regular_only)
    games = _get_parsed_games(conn, season_label, regular_only=regular_only)

    # Running records: (seasonlabel, team) -> {"w": int, "l": int}
    records: dict[tuple[str, str], dict[str, int]] = {}

    results = []

    for g in games:
        season = g["seasonlabel"]
        home = g["home"]
        away = g["away"]
        sort_key = g["sort_key"]

        if home is None or away is None or sort_key is None:
            # Skip malformed rows
            continue

        key_home = (season, home)
        key_away = (season, away)

        rec_home = records.get(key_home, {"w": 0, "l": 0})
        rec_away = records.get(key_away, {"w": 0, "l": 0})

        # If this game is ON the target date, capture the pre-game records
        if sort_key == target_ord:
            results.append(
                {
                    "gameid": g["gameid"],
                    "gamepk": g.get("gamepk"),
                    "seasonlabel": season,
                    "date": g["date_display"],
                    "home": home,
                    "away": away,
                    "home_score": g["home_score"],
                    "away_score": g["away_score"],
                    "home_record": f"{rec_home['w']}-{rec_home['l']}",
                    "away_record": f"{rec_away['w']}-{rec_away['l']}",
                }
            )

        # Now update records AFTER this game
        hs = g["home_score"]
        as_ = g["away_score"]

        if hs > as_:
            rec_home["w"] += 1
            rec_away["l"] += 1
        elif as_ > hs:
            rec_home["l"] += 1
            rec_away["w"] += 1
        else:
            # Tie or invalid; do nothing
            pass

        records[key_home] = rec_home
        records[key_away] = rec_away

    logger.debug(
        "get_games_by_date_with_records -> %d games on %s",
        len(results),
        date_iso,
    )
    return results

@app.get("/api/games_by_date")
def api_games_by_date():
    """
    Game Finder endpoint.

    Query params:
      - date (required): YYYY-MM-DD
      - season (optional): specific seasonlabel or "all"/missing for all seasons
      - regular_only (optional): "1"/"true" to exclude postseason/etc using existing filters
    """
    date_iso = request.args.get("date")
    season_label = request.args.get("season")
    regular_only_param = request.args.get("regular_only", "0")

    regular_only = str(regular_only_param).lower() in ("1", "true", "yes")

    if not date_iso:
        return jsonify({"error": "Missing 'date' (YYYY-MM-DD)"}), 400

    logger.debug(
        "/api/games_by_date called date=%r season=%r regular_only=%r",
        date_iso,
        season_label,
        regular_only,
    )

    # Normalize season param: None/""/"all" all behave like "all seasons"
    if season_label and season_label.lower() == "all":
        season_label = None

    conn = get_db()
    games = get_games_by_date_with_records(conn, date_iso, season_label, regular_only=regular_only)

    return jsonify(
        {
            "date": date_iso,
            "season": season_label or "all",
            "regular_only": regular_only,
            "games": games,
        }
    )

# --- Batted-ball (TrackMan + Savant) endpoints -----------------------------

def _bb_base_subquery() -> str:
    """
    Common subquery for BB that:
      * casts numeric columns properly
      * classifies the result as single/double/triple/homerun/out
      * filters to rows with a distance
    """
    # NOTE: hit_distance, exit_velocity, launch_angle, pitch_velocity are stored as text in CSV;
    # we cast them to REAL so ORDER BY and AVG do the right thing.
    return """
        SELECT
            gamepk,
            team,
            game_title,
            game_date,
            batter_name,
            pa_number,
            inning,
            result,
            CAST(NULLIF(exit_velocity, '') AS REAL) AS exit_velocity,
            CAST(NULLIF(launch_angle, '') AS REAL) AS launch_angle,
            CAST(NULLIF(hit_distance, '') AS REAL) AS hit_distance,
            CAST(NULLIF(pitch_velocity, '') AS REAL) AS pitch_velocity,
            CASE
                WHEN LOWER(COALESCE(result, '')) LIKE '%home run%'
                  OR LOWER(COALESCE(result, '')) LIKE '%homerun%'
                  OR LOWER(COALESCE(result, '')) LIKE '%home-run%'
                  OR LOWER(COALESCE(result, '')) LIKE 'hr'
                  OR LOWER(COALESCE(result, '')) LIKE 'hr %'
                THEN 'homerun'
                WHEN LOWER(COALESCE(result, '')) LIKE '%triple%' THEN 'triple'
                WHEN LOWER(COALESCE(result, '')) LIKE '%double%' THEN 'double'
                WHEN LOWER(COALESCE(result, '')) LIKE '%single%' THEN 'single'
                ELSE 'out'
            END AS result_type
        FROM BB
        WHERE hit_distance IS NOT NULL
          AND TRIM(hit_distance) <> ''
    """


@app.get("/api/bb/records")
def api_bb_records():
    """
    Farthest-hit balls leaderboard.

    Query params:
      - result_type: one of [all, homerun, triple, double, single, out]
      - team: optional team abbreviation (normalized, e.g. 'YRK', 'HOUNDS')
      - batter: optional substring match on batter_name
      - limit: max rows (default 100)

    Always returns:
      gamepk, team, game_title, game_date, batter_name, pa_number,
      inning, result, exit_velocity, launch_angle, hit_distance,
      pitch_velocity
    """
    conn = get_db()
    result_type = (request.args.get("result_type") or "all").lower()
    team = (request.args.get("team") or "").strip()
    batter = (request.args.get("batter") or "").strip()
    limit = int(request.args.get("limit", 100))

    logger.debug(
        "/api/bb/records result_type=%s team=%s batter=%s limit=%s",
        result_type,
        team,
        batter,
        limit,
    )

    sub = _bb_base_subquery()
    sql = f"""
        SELECT
            gamepk,
            team,
            game_title,
            game_date,
            batter_name,
            pa_number,
            inning,
            result,
            exit_velocity,
            launch_angle,
            hit_distance,
            pitch_velocity
        FROM (
            {sub}
        ) t
        WHERE 1=1
    """
    params: list[object] = []

    # filter by result category if requested
    if result_type in {"homerun", "triple", "double", "single", "out"}:
        sql += " AND t.result_type = ?"
        params.append(result_type)

    # filter by team
    if team:
        sql += " AND t.team = ?"
        params.append(team)

    # filter by batter substring
    if batter:
        sql += " AND t.batter_name LIKE ?"
        params.append(f"%{batter}%")

    sql += " ORDER BY t.hit_distance DESC, t.exit_velocity DESC LIMIT ?"
    params.append(limit)

    cur = conn.execute(sql, params)
    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("/api/bb/records -> %d rows", len(rows))
    return jsonify({"rows": rows})


@app.get("/api/bb/player_averages")
def api_bb_player_averages():
    """
    Average distance by player.

    Query params:
      - mode: 'all' (avg of all batted balls) or 'top' (avg of top N distances)
      - top_n: only used when mode='top' (default 10)
      - result_type: same as /api/bb/records
      - team: optional team abbreviation filter
      - min_balls: minimum batted balls required (default 5)

    Returns rows:
      batter_name, team, ball_count, avg_distance
    """
    conn = get_db()
    mode = (request.args.get("mode") or "all").lower()
    result_type = (request.args.get("result_type") or "all").lower()
    team = (request.args.get("team") or "").strip()
    top_n = int(request.args.get("top_n", 10))
    min_balls = int(request.args.get("min_balls", 5))

    logger.debug(
        "/api/bb/player_averages mode=%s result_type=%s team=%s top_n=%s min_balls=%s",
        mode,
        result_type,
        team,
        top_n,
        min_balls,
    )

    sub = _bb_base_subquery()

    # Apply result_type + team filters inside the CTE so they affect counts
    where_extra = "WHERE 1=1"
    params: list[object] = []

    if result_type in {"homerun", "triple", "double", "single", "out"}:
        where_extra += " AND t.result_type = ?"
        params.append(result_type)

    if team:
        where_extra += " AND t.team = ?"
        params.append(team)

    if mode == "top":
        # Use window functions to average each player's top N distances
        sql = f"""
            WITH t AS (
                {sub}
            ),
            ranked AS (
                SELECT
                    batter_name,
                    team,
                    hit_distance,
                    ROW_NUMBER() OVER (
                        PARTITION BY batter_name, team
                        ORDER BY hit_distance DESC
                    ) AS rn
                FROM t
                {where_extra}
            )
            SELECT
                batter_name,
                team,
                COUNT(*) AS ball_count,
                AVG(hit_distance) AS avg_distance
            FROM ranked
            WHERE rn <= ?
            GROUP BY batter_name, team
            HAVING ball_count >= ?
            ORDER BY avg_distance DESC
            LIMIT 200;
        """
        params_ext = params + [top_n, min_balls]
        cur = conn.execute(sql, params_ext)
    else:
        # Simple average across all batted balls per player
        sql = f"""
            WITH t AS (
                {sub}
            )
            SELECT
                batter_name,
                team,
                COUNT(*) AS ball_count,
                AVG(hit_distance) AS avg_distance
            FROM t
            {where_extra}
            GROUP BY batter_name, team
            HAVING ball_count >= ?
            ORDER BY avg_distance DESC
            LIMIT 200;
        """
        params_ext = params + [min_balls]
        cur = conn.execute(sql, params_ext)

    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("/api/bb/player_averages -> %d rows", len(rows))
    return jsonify({"rows": rows})


@app.get("/api/bb/team_hr_averages")
def api_bb_team_hr_averages():
    """
    Average home run distance per team.

    Always filters to result_type='homerun'.
    Optional query params:
      - min_hr: minimum HR per team to appear (default 3)
    """
    conn = get_db()
    min_hr = int(request.args.get("min_hr", 3))

    logger.debug("/api/bb/team_hr_averages min_hr=%s", min_hr)

    sub = _bb_base_subquery()
    sql = f"""
        WITH t AS (
            {sub}
        )
        SELECT
            team,
            COUNT(*) AS hr_count,
            AVG(hit_distance) AS avg_distance
        FROM t
        WHERE result_type = 'homerun'
          AND team IS NOT NULL
          AND TRIM(team) <> ''
        GROUP BY team
        HAVING hr_count >= ?
        ORDER BY avg_distance DESC;
    """
    cur = conn.execute(sql, (min_hr,))
    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("/api/bb/team_hr_averages -> %d teams", len(rows))
    return jsonify({"rows": rows})


@app.get("/api/bb/batters")
def api_bb_batters():
    """
    Simple autocomplete over batter_name in BB.

    Query params:
      - q: substring; if omitted/short, returns up to 200 distinct names.
    """
    conn = get_db()
    q = (request.args.get("q") or "").strip()
    logger.debug("/api/bb/batters q=%r", q)

    if len(q) < 2:
        sql = """
            SELECT DISTINCT batter_name
            FROM BB
            WHERE batter_name IS NOT NULL
              AND TRIM(batter_name) <> ''
            ORDER BY batter_name
            LIMIT 200;
        """
        params: tuple[object, ...] = ()
    else:
        sql = """
            SELECT DISTINCT batter_name
            FROM BB
            WHERE batter_name LIKE ?
            ORDER BY batter_name
            LIMIT 20;
        """
        params = (f"%{q}%",)

    cur = conn.execute(sql, params)
    names = [r["batter_name"] for r in cur.fetchall() if r["batter_name"]]
    logger.debug("/api/bb/batters -> %d names", len(names))
    return jsonify(names)


@app.get("/api/bb/teams")
def api_bb_teams():
    conn = get_db()
    sql = """
    SELECT DISTINCT team
    FROM BB
    WHERE team IS NOT NULL AND team <> ''
    ORDER BY team
    """
    rows = conn.execute(sql).fetchall()
    return jsonify([{"team": r["team"]} for r in rows])


@app.get("/api/bb/search_players")
def api_bb_search_players():
    q = (request.args.get("q") or "").strip()
    app.logger.debug("/api/bb/search_players q=%r", q)
    if len(q) < 3:
        return jsonify([])

    like = f"%{q}%"
    conn = get_db()
    sql = """
    SELECT batter_name AS player, team
    FROM BB
    WHERE batter_name LIKE ?
      AND batter_name IS NOT NULL
      AND batter_name <> ''
    GROUP BY batter_name, team
    ORDER BY batter_name
    LIMIT 50
    """
    rows = conn.execute(sql, (like,)).fetchall()
    return jsonify([dict(r) for r in rows])

@app.get("/api/trackman/hits")
def api_trackman_hits():
    conn = get_db()

    player = (request.args.get("player") or "").strip()
    team = (request.args.get("team") or "").strip()
    min_ev = request.args.get("min_ev", type=float)
    max_ev = request.args.get("max_ev", type=float)
    min_distance = request.args.get("min_distance", type=float)
    max_distance = request.args.get("max_distance", type=float)
    limit = request.args.get("limit", default=250, type=int)

    sql = """
    SELECT
        Date,
        Batter,
        BatterId,
        BatterTeam,
        Pitcher,
        PitcherTeam,
        ExitSpeed,
        Distance,
        Angle,
        Direction,
        PlayResult,
        TaggedHitType,
        PitchUID,
        GameID
    FROM bb
    WHERE 1=1
      AND ExitSpeed IS NOT NULL
    """
    params = []

    if player:
        sql += " AND Batter LIKE ?"
        params.append(f"%{player}%")

    if team:
        sql += " AND BatterTeam LIKE ?"
        params.append(f"%{team}%")

    if min_ev is not None:
        sql += " AND CAST(ExitSpeed AS REAL) >= ?"
        params.append(min_ev)

    if max_ev is not None:
        sql += " AND CAST(ExitSpeed AS REAL) <= ?"
        params.append(max_ev)

    if min_distance is not None:
        sql += " AND CAST(Distance AS REAL) >= ?"
        params.append(min_distance)

    if max_distance is not None:
        sql += " AND CAST(Distance AS REAL) <= ?"
        params.append(max_distance)

    sql += """
    ORDER BY CAST(ExitSpeed AS REAL) DESC, Date DESC
    LIMIT ?
    """
    params.append(limit)

    cur = conn.execute(sql, params)
    rows = [dict(r) for r in cur.fetchall()]

    return jsonify({
        "rows": rows,
        "filters": {
            "player": player or None,
            "team": team or None,
            "min_ev": min_ev,
            "max_ev": max_ev,
            "min_distance": min_distance,
            "max_distance": max_distance,
            "limit": limit,
        }
    })

@app.get("/api/trackman/leaderboards/avg_ev")
def api_trackman_avg_ev_leaderboard():
    conn = get_db()

    team = (request.args.get("team") or "").strip()
    player = (request.args.get("player") or "").strip()
    min_bbe = request.args.get("min_bbe", default=1, type=int)
    limit = request.args.get("limit", default=25, type=int)

    sql = """
    SELECT
        BatterId AS player_id,
        Batter AS player,
        BatterTeam AS team,
        COUNT(*) AS bbe,
        ROUND(AVG(CAST(ExitSpeed AS REAL)), 2) AS avg_ev,
        ROUND(MAX(CAST(ExitSpeed AS REAL)), 2) AS max_ev,
        ROUND(AVG(CAST(Distance AS REAL)), 2) AS avg_distance
    FROM bb
    WHERE ExitSpeed IS NOT NULL
      AND TRIM(ExitSpeed) <> ''
      AND Batter IS NOT NULL
      AND TRIM(Batter) <> ''
    """
    params = []

    if team:
        sql += " AND BatterTeam LIKE ?"
        params.append(f"%{team}%")

    if player:
        sql += " AND Batter LIKE ?"
        params.append(f"%{player}%")

    sql += """
    GROUP BY BatterId, Batter, BatterTeam
    HAVING COUNT(*) >= ?
    ORDER BY avg_ev DESC, max_ev DESC, bbe DESC
    LIMIT ?
    """
    params.extend([min_bbe, limit])

    cur = conn.execute(sql, params)
    rows = [dict(r) for r in cur.fetchall()]

    return jsonify({
        "rows": rows,
        "filters": {
            "team": team or None,
            "player": player or None,
            "min_bbe": min_bbe,
            "limit": limit,
        }
    })


@app.get("/api/trackman/leaderboards/team_avg_ev")
def api_trackman_team_avg_ev():
    conn = get_db()

    min_bbe = request.args.get("min_bbe", default=10, type=int)
    limit = request.args.get("limit", default=20, type=int)

    sql = """
    SELECT
        BatterTeam AS team,
        COUNT(*) AS bbe,
        ROUND(AVG(CAST(ExitSpeed AS REAL)), 2) AS avg_ev,
        ROUND(MAX(CAST(ExitSpeed AS REAL)), 2) AS top_ev
    FROM bb
    WHERE ExitSpeed IS NOT NULL
      AND TRIM(ExitSpeed) <> ''
      AND BatterTeam IS NOT NULL
      AND TRIM(BatterTeam) <> ''
    GROUP BY BatterTeam
    HAVING COUNT(*) >= ?
    ORDER BY avg_ev DESC, top_ev DESC, bbe DESC, team ASC
    LIMIT ?
    """
    cur = conn.execute(sql, (min_bbe, limit))
    rows = [dict(r) for r in cur.fetchall()]

    return jsonify({
        "rows": rows,
        "filters": {
            "min_bbe": min_bbe,
            "limit": limit,
        }
    })


@app.get("/api/dong/hits")
def api_dong_hits():
    """
    Batted balls from BB table for Would It Dong: game_date >= 2024-01-01.
    Returns rows with keys: Date, Batter, BatterTeam, HomeTeam, Distance, Direction,
    ExitSpeed, Angle, PlayResult, GameUID, PitchUID, Inning.
    Query params: player (substring), team (substring), player_id (resolve to names from batters).
    """
    conn = get_db()
    player = (request.args.get("player") or "").strip()
    team = (request.args.get("team") or "").strip()
    player_id = (request.args.get("player_id") or "").strip()

    # If player_id given, resolve to all name variants from batters so BB name matching works
    if player_id:
        name_rows = conn.execute(
            "SELECT DISTINCT player FROM batters WHERE player_id = ?",
            (player_id,),
        ).fetchall()
        names = list({r[0] for r in name_rows if r[0]})
        if player and player not in names:
            names.append(player)
        if not names and player:
            names = [player]
    else:
        names = [player] if player else []

    sql = """
    SELECT
        COALESCE(b.Date, b.game_date) AS Date,
        COALESCE(b.Batter, b.batter_name) AS Batter,
        COALESCE(b.BatterTeam, b.team) AS BatterTeam,
        COALESCE(b.HomeTeam, g.home) AS HomeTeam,
        CAST(NULLIF(TRIM(COALESCE(b.Distance, b.hit_distance, '')), '') AS REAL) AS Distance,
        COALESCE(CAST(NULLIF(TRIM(COALESCE(b.Direction, '')), '') AS REAL), 0) AS Direction,
        CAST(NULLIF(TRIM(COALESCE(b.ExitSpeed, b.exit_velocity, '')), '') AS REAL) AS ExitSpeed,
        CAST(NULLIF(TRIM(COALESCE(b.Angle, b.launch_angle, '')), '') AS REAL) AS Angle,
        COALESCE(b.PlayResult, b.result) AS PlayResult,
        COALESCE(b.GameUID, CAST(b.gamepk AS TEXT)) AS GameUID,
        COALESCE(b.PitchUID, (CAST(b.gamepk AS TEXT) || '_' || CAST(COALESCE(b.pa_number, 0) AS TEXT))) AS PitchUID,
        COALESCE(b.inning, b.Inning_1) AS Inning
    FROM BB b
    LEFT JOIN games g ON g.gamepk = b.gamepk
    WHERE (b.game_date >= '2024-01-01' OR b.Date >= '2024-01-01')
      AND (TRIM(COALESCE(b.Distance, '')) <> '' OR TRIM(COALESCE(b.hit_distance, '')) <> '')
    """
    params = []
    if names:
        placeholders = " OR ".join(["(b.Batter LIKE ? OR b.batter_name LIKE ?)"] * len(names))
        sql += " AND (" + placeholders + ")"
        for n in names:
            params.extend([f"%{n}%", f"%{n}%"])
    elif player:
        sql += " AND (b.Batter LIKE ? OR b.batter_name LIKE ?)"
        params.extend([f"%{player}%", f"%{player}%"])
    if team:
        sql += " AND (b.BatterTeam LIKE ? OR b.team LIKE ?)"
        params.extend([f"%{team}%", f"%{team}%"])
    sql += " ORDER BY b.game_date DESC, b.gamepk, b.pa_number"

    cur = conn.execute(sql, params)
    rows = [dict(r) for r in cur.fetchall()]
    logger.debug("/api/dong/hits GET: returning %d rows (player=%r team=%r)", len(rows), player, team)
    return jsonify({"rows": rows})


# ---------------------------------------------------------------------------
# BB Record Leaderboards  (live leaderboard tab)
# ---------------------------------------------------------------------------

_BB_BASE = """
    SELECT
        NULLIF(TRIM(b.batter_name), '')                  AS batter,
        NULLIF(TRIM(b.team),        '')                  AS team,
        NULL                                             AS pitcher,
        CAST(NULLIF(TRIM(b.exit_velocity),  '') AS REAL) AS ev,
        CAST(NULLIF(TRIM(b.hit_distance),   '') AS REAL) AS distance,
        CAST(NULLIF(TRIM(b.launch_angle),   '') AS REAL) AS launch_angle,
        b.game_date                                      AS game_date,
        b.result                                         AS result,
        CAST(b.gamepk AS TEXT)                           AS game_id
    FROM BB b
    WHERE CAST(NULLIF(TRIM(b.launch_angle), '') AS REAL) >= -5
      AND LOWER(TRIM(COALESCE(b.result, ''))) NOT IN ('undefined', '')
"""


@app.get("/api/bb/years")
def api_bb_years():
    """Distinct years available in the BB table, newest first."""
    conn = get_db()
    rows = conn.execute("""
        SELECT DISTINCT strftime('%Y', COALESCE(Date, game_date)) AS yr
        FROM BB
        WHERE COALESCE(Date, game_date) IS NOT NULL
          AND TRIM(COALESCE(Date, game_date)) <> ''
        ORDER BY yr DESC
    """).fetchall()
    return jsonify([r["yr"] for r in rows if r["yr"]])


@app.get("/api/bb/records_leaderboard")
def api_bb_records_leaderboard():
    """
    Top-N records for Exit Velocity or Distance.

    Query params:
      stat     – 'ev' | 'distance'          (default: ev)
      scope    – 'league' | 'team' | 'personal'  (default: league)
      season   – four-digit year | 'all'    (default: all)
      team     – team name / abbreviation substring  (required for scope=team)
      player   – batter name substring      (required for scope=personal)
      limit    – default 20 (league), 10 (team), 5 (personal)
    """
    from datetime import date, timedelta

    conn        = get_db()
    stat        = (request.args.get("stat")        or "ev").lower()
    scope       = (request.args.get("scope")       or "league").lower()
    season      = (request.args.get("season")      or "all").strip()
    date_range  = (request.args.get("date_range")  or "all").strip()  # all|30d|7d|since_opening
    team        = (request.args.get("team")        or "").strip()
    player      = (request.args.get("player")      or "").strip()

    default_limits = {"league": 20, "team": 10, "personal": 5}
    limit = int(request.args.get("limit", default_limits.get(scope, 20)))
    limit = min(limit, 100)

    order_col = "ev" if stat == "ev" else "distance"

    sql    = f"SELECT * FROM ({_BB_BASE}) t WHERE t.{order_col} IS NOT NULL"
    params: list = []

    # EV data before 2024 is unreliable (TrackMan sensor errors) — hard floor.
    # game_date may be M/D/YYYY or YYYY-MM-DD so extract year explicitly.
    if stat == "ev":
        sql += """
            AND CAST(CASE
                WHEN t.game_date LIKE '____-__-__' THEN SUBSTR(t.game_date, 1, 4)
                ELSE SUBSTR(t.game_date, LENGTH(t.game_date) - 3)
            END AS INTEGER) >= 2024
        """

    # Normalize M/D/YYYY or YYYY-MM-DD to ISO YYYY-MM-DD for proper comparison
    _norm = """CASE
        WHEN t.game_date LIKE '____-__-__' THEN t.game_date
        ELSE
            SUBSTR(t.game_date, LENGTH(t.game_date)-3) || '-' ||
            PRINTF('%02d', CAST(SUBSTR(t.game_date, 1, INSTR(t.game_date,'/')-1) AS INTEGER)) || '-' ||
            PRINTF('%02d', CAST(SUBSTR(SUBSTR(t.game_date, INSTR(t.game_date,'/')+1), 1,
                INSTR(SUBSTR(t.game_date, INSTR(t.game_date,'/')+1),'/')-1) AS INTEGER))
    END"""

    # Date range filter (league + team only; personal uses season)
    if date_range == "30d":
        cutoff = (date.today() - timedelta(days=30)).isoformat()
        sql += f" AND ({_norm}) >= ?"
        params.append(cutoff)
    elif date_range == "7d":
        cutoff = (date.today() - timedelta(days=7)).isoformat()
        sql += f" AND ({_norm}) >= ?"
        params.append(cutoff)
    elif date_range == "since_opening":
        sql += f" AND ({_norm}) >= '2026-04-20'"
    elif season != "all":
        sql += " AND strftime('%Y', t.game_date) = ?"
        params.append(season)

    if scope == "team" and team:
        sql += " AND t.team LIKE ?"
        params.append(f"%{team}%")
    elif scope == "personal" and player:
        sql += " AND t.batter LIKE ?"
        params.append(f"%{player}%")

    sql += f" ORDER BY t.{order_col} DESC LIMIT ?"
    params.append(limit)

    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    return jsonify({"rows": rows, "stat": stat, "scope": scope, "season": season, "date_range": date_range})


@app.get("/api/bb/check_record")
def api_bb_check_record():
    """
    Given a live hit, return where it ranks in league / team / personal lists
    (all-time and season).  Rank is 1-based; None means not in top-20/10/5.

    Query params:
      ev        – exit velocity (float)
      distance  – hit distance  (float)
      batter    – batter name
      team      – batter's team
      season    – four-digit year of the current game
    """
    conn    = get_db()
    ev      = request.args.get("ev",       type=float)
    dist    = request.args.get("distance", type=float)
    batter  = (request.args.get("batter")  or "").strip()
    team    = (request.args.get("team")    or "").strip()
    season  = (request.args.get("season")  or "").strip()

    def rank_for(stat_col, val, extra_where="", extra_params=None):
        """Count rows that beat val (= 1-based rank). Returns None if val is falsy."""
        if not val:
            return None
        p = [val] + (extra_params or [])
        w = f"AND {extra_where}" if extra_where else ""
        r = conn.execute(
            f"SELECT COUNT(*)+1 AS rnk FROM ({_BB_BASE}) t "
            f"WHERE t.{stat_col} > ? {w}",
            p
        ).fetchone()
        return r["rnk"] if r else None

    def season_filter():
        return ("strftime('%Y', t.game_date) = ?", [season]) if season else ("1=1", [])

    sf_clause, sf_params = season_filter()

    result = {}
    for stat_col, val in [("ev", ev), ("distance", dist)]:
        key = "ev" if stat_col == "ev" else "dist"
        # League all-time
        result[f"league_{key}_alltime"] = rank_for(stat_col, val)
        # League season
        result[f"league_{key}_season"]  = rank_for(stat_col, val, sf_clause, sf_params) if season else None
        # Team all-time
        if team:
            result[f"team_{key}_alltime"] = rank_for(stat_col, val, "t.team LIKE ?", [f"%{team}%"])
            result[f"team_{key}_season"]  = rank_for(stat_col, val,
                f"t.team LIKE ? AND {sf_clause}", [f"%{team}%"] + sf_params) if season else None
        # Personal all-time
        if batter:
            result[f"personal_{key}_alltime"] = rank_for(stat_col, val, "t.batter LIKE ?", [f"%{batter}%"])
            result[f"personal_{key}_season"]  = rank_for(stat_col, val,
                f"t.batter LIKE ? AND {sf_clause}", [f"%{batter}%"] + sf_params) if season else None

    return jsonify(result)


# --- TrackMan-based park factors (bb table) ---------------------------------

def _classify_result(result_text: str) -> tuple[str, int]:
    """
    Very simple classification from the 'result' / PlayResult text
    into (result_type, total_bases).

    result_type is one of: 'hr', '3b', '2b', '1b', 'out'.
    """
    if not result_text:
        return "out", 0

    t = result_text.lower()

    if "home run" in t or "homerun" in t:
        return "hr", 4
    if "triple" in t:
        return "3b", 3
    if "double" in t:
        return "2b", 2
    if "single" in t:
        return "1b", 1

    return "out", 0


def recompute_park_factors():
    """
    Statcast-style park effects using TrackMan bb table.

    For each (season, month, park (HomeTeam), batter_side (L/R), pitcher_side (L/R)),
    we compute park vs elsewhere for each batter, then aggregate up.

    Metrics tracked:
      - HR, 3B, 2B, 1B, H (hits)
      - SO (strikeouts), BB (walks) from KorBB
      - PA in park and elsewhere

    The API later aggregates these rows into a single line per park and
    computes the requested metric's rate and index.
    """
    import sqlite3
    from collections import defaultdict
    from datetime import datetime

    logger.info("Recomputing park factors (multi-metric) from bb table...")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        cur = conn.cursor()

        # Drop & recreate to guarantee schema matches
        cur.execute("DROP TABLE IF EXISTS parkfactors")
        cur.execute(
            """
            CREATE TABLE parkfactors (
                season        INTEGER,
                month         INTEGER,
                team          TEXT,   -- park: HomeTeam short name
                batter_side   TEXT,   -- 'L' or 'R'
                pitcher_side  TEXT,   -- 'L' or 'R'

                pa_park       INTEGER,
                pa_other      INTEGER,

                hr_park       INTEGER,
                hr_other      INTEGER,

                triple_park   INTEGER,
                triple_other  INTEGER,

                double_park   INTEGER,
                double_other  INTEGER,

                single_park   INTEGER,
                single_other  INTEGER,

                so_park       INTEGER,
                so_other      INTEGER,

                bb_park       INTEGER,
                bb_other      INTEGER,

                hits_park     INTEGER,

                PRIMARY KEY (season, month, team, batter_side, pitcher_side)
            );
            """
        )

        # Only TrackMan rows (Pitcher not null) with usable handedness
        bb_sql = """
        SELECT
            Date,
            HomeTeam,
            Batter,
            BatterSide,
            PitcherThrows,
            result,
            Pitcher,
            KorBB,
            PitchCall,
            PlayResult
        FROM bb
        WHERE Pitcher IS NOT NULL
        AND TRIM(Pitcher) <> ''
        AND Batter IS NOT NULL
        AND TRIM(Batter) <> ''
        AND BatterSide IS NOT NULL
        AND TRIM(BatterSide) <> ''
        AND PitcherThrows IS NOT NULL
        AND TRIM(PitcherThrows) <> ''
        AND HomeTeam IS NOT NULL
        AND TRIM(HomeTeam) <> '';
        """


        rows = cur.execute(bb_sql).fetchall()
        logger.info("TrackMan bb rows considered for park factors: %d", len(rows))

        def classify_hit(result_text: str):
            """
            Return one of {'HR','3B','2B','1B','OUT'}
            based on the result text.
            """
            if not result_text:
                return "OUT"
            t = result_text.lower()
            if "home run" in t or "homerun" in t:
                return "HR"
            if "triple" in t:
                return "3B"
            if "double" in t:
                return "2B"
            if "single" in t:
                return "1B"
            return "OUT"

        def classify_korbb(row):
            """
            Detect SO / BB from KorBB + PitchCall + PlayResult.

            We count exactly one event per pitch row that clearly represents
            the *result of the plate appearance*.
            """
            so_flag = 0
            bb_flag = 0

            korbb = (row["KorBB"] or "").strip().lower()
            pitch_call = (row["PitchCall"] or "").strip().lower()
            play_result = (row["PlayResult"] or "").strip().lower()
            result_field = (row["result"] or "").strip().lower()

            # Primary: KorBB is trustworthy when present
            if "strikeout" in korbb:
                so_flag = 1
            elif "walk" in korbb:
                bb_flag = 1
            else:
                # Fallbacks (in case KorBB is empty in a lot of rows)
                # Many TrackMan feeds encode walks/strikeouts in PlayResult or result.
                if "strikeout" in play_result or "strikeout" in result_field:
                    so_flag = 1
                elif "walk" in play_result or "base on balls" in play_result or "walk" in result_field:
                    bb_flag = 1

                # As an extra safety net, treat a BallCalled with no hit result + 4th ball
                # as a walk in some feeds (if you later want to track ball count, but for
                # now we'll rely on the explicit strings above).
                # You can expand this if you discover other encodings in your data.

            return so_flag, bb_flag


        # Per-batter totals (per season, month, batter, handedness matchup)
        # key_player = (season, month, batter_name, b_side, p_side)
        player_totals = defaultdict(
            lambda: {
                "pa_total": 0,
                "hr_total": 0,
                "triple_total": 0,
                "double_total": 0,
                "single_total": 0,
                "so_total": 0,
                "bb_total": 0,
            }
        )

        # Per-batter, per-park totals within that bucket
        # key_park_player = (season, month, park, batter_name, b_side, p_side)
        park_player_totals = defaultdict(
            lambda: {
                "pa_park": 0,
                "hr_park": 0,
                "triple_park": 0,
                "double_park": 0,
                "single_park": 0,
                "so_park": 0,
                "bb_park": 0,
                "hits_park": 0,
            }
        )

        # Pass 1: build player + park-player totals
        for row in rows:
            date_raw = row["Date"]
            if not date_raw:
                continue

            dt = None
            for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(date_raw, fmt)
                    break
                except Exception:
                    continue
            if dt is None:
                continue

            if (dt.year == 2024 and dt >= datetime(2024, 9, 17)) or \
                (dt.year == 2025 and dt >= datetime(2025, 9, 20)):
                continue

            season = dt.year
            month = dt.month

            park = row["HomeTeam"]
            batter_name = row["Batter"]

            b_side_raw = (row["BatterSide"] or "").strip()
            p_side_raw = (row["PitcherThrows"] or "").strip()
            if not b_side_raw or not p_side_raw:
                continue

            b_side = b_side_raw[0].upper()
            p_side = p_side_raw[0].upper()

            # Only straight L/R (skip switch / unknown)
            if b_side not in ("L", "R"):
                continue
            if p_side not in ("L", "R"):
                continue

            hit_type = classify_hit(row["result"])
            so_flag, bb_flag = classify_korbb(row)


            hr_flag = 1 if hit_type == "HR" else 0
            triple_flag = 1 if hit_type == "3B" else 0
            double_flag = 1 if hit_type == "2B" else 0
            single_flag = 1 if hit_type == "1B" else 0
            hit_flag = 1 if hit_type in ("HR", "3B", "2B", "1B") else 0

            key_player = (season, month, batter_name, b_side, p_side)
            key_park_player = (season, month, park, batter_name, b_side, p_side)

            # Every bb row is one PA
            pt = player_totals[key_player]
            pt["pa_total"] += 1
            pt["hr_total"] += hr_flag
            pt["triple_total"] += triple_flag
            pt["double_total"] += double_flag
            pt["single_total"] += single_flag
            pt["so_total"] += so_flag
            pt["bb_total"] += bb_flag

            pp = park_player_totals[key_park_player]
            pp["pa_park"] += 1
            pp["hr_park"] += hr_flag
            pp["triple_park"] += triple_flag
            pp["double_park"] += double_flag
            pp["single_park"] += single_flag
            pp["so_park"] += so_flag
            pp["bb_park"] += bb_flag
            if hit_flag:
                pp["hits_park"] += 1

        logger.info(
            "Player totals: %d keys; park-player totals: %d keys",
            len(player_totals),
            len(park_player_totals),
        )

        # Optional: sanity log for how many BB/SO events we saw
        total_so = sum(v["so_total"] for v in player_totals.values())
        total_bb = sum(v["bb_total"] for v in player_totals.values())
        logger.info("ParkFactors: detected %d strikeouts and %d walks in raw TrackMan data", total_so, total_bb)


        # Pass 2: aggregate per park, but only include batters who have BOTH
        # in-park and out-of-park PAs for that season/month/handedness.
        # key_group = (season, month, park, b_side, p_side)
        park_agg = defaultdict(
            lambda: {
                "pa_park_sum": 0,
                "pa_other_sum": 0,
                "hr_park_sum": 0,
                "hr_other_sum": 0,
                "triple_park_sum": 0,
                "triple_other_sum": 0,
                "double_park_sum": 0,
                "double_other_sum": 0,
                "single_park_sum": 0,
                "single_other_sum": 0,
                "so_park_sum": 0,
                "so_other_sum": 0,
                "bb_park_sum": 0,
                "bb_other_sum": 0,
                "hits_park_sum": 0,
            }
        )

        for (season, month, park, batter_name, b_side, p_side), park_tot in park_player_totals.items():
            pa_park = park_tot["pa_park"]

            player_key = (season, month, batter_name, b_side, p_side)
            totals = player_totals.get(player_key)
            if not totals:
                continue

            pa_total = totals["pa_total"]
            pa_other = pa_total - pa_park

            # Must have both environments to compare
            if pa_park <= 0 or pa_other <= 0:
                continue

            # Compute "other" portions for each metric
            hr_park = park_tot["hr_park"]
            hr_total = totals["hr_total"]
            hr_other = hr_total - hr_park

            triple_park = park_tot["triple_park"]
            triple_total = totals["triple_total"]
            triple_other = triple_total - triple_park

            double_park = park_tot["double_park"]
            double_total = totals["double_total"]
            double_other = double_total - double_park

            single_park = park_tot["single_park"]
            single_total = totals["single_total"]
            single_other = single_total - single_park

            so_park = park_tot["so_park"]
            so_total = totals["so_total"]
            so_other = so_total - so_park

            bb_park = park_tot["bb_park"]
            bb_total = totals["bb_total"]
            bb_other = bb_total - bb_park

            group_key = (season, month, park, b_side, p_side)
            agg = park_agg[group_key]

            agg["pa_park_sum"] += pa_park
            agg["pa_other_sum"] += pa_other
            agg["hr_park_sum"] += hr_park
            agg["hr_other_sum"] += hr_other
            agg["triple_park_sum"] += triple_park
            agg["triple_other_sum"] += triple_other
            agg["double_park_sum"] += double_park
            agg["double_other_sum"] += double_other
            agg["single_park_sum"] += single_park
            agg["single_other_sum"] += single_other
            agg["so_park_sum"] += so_park
            agg["so_other_sum"] += so_other
            agg["bb_park_sum"] += bb_park
            agg["bb_other_sum"] += bb_other
            agg["hits_park_sum"] += park_tot["hits_park"]

        # Pass 3: write rows per (season, month, park, L/R vs L/R bucket)
        insert_sql = """
        INSERT INTO parkfactors (
            season, month, team, batter_side, pitcher_side,
            pa_park, pa_other,
            hr_park, hr_other,
            triple_park, triple_other,
            double_park, double_other,
            single_park, single_other,
            so_park, so_other,
            bb_park, bb_other,
            hits_park
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """

        rows_inserted = 0

        for (season, month, park, b_side, p_side), agg in park_agg.items():
            cur.execute(
                insert_sql,
                (
                    season,
                    month,
                    park,
                    b_side,
                    p_side,
                    agg["pa_park_sum"],
                    agg["pa_other_sum"],
                    agg["hr_park_sum"],
                    agg["hr_other_sum"],
                    agg["triple_park_sum"],
                    agg["triple_other_sum"],
                    agg["double_park_sum"],
                    agg["double_other_sum"],
                    agg["single_park_sum"],
                    agg["single_other_sum"],
                    agg["so_park_sum"],
                    agg["so_other_sum"],
                    agg["bb_park_sum"],
                    agg["bb_other_sum"],
                    agg["hits_park_sum"],
                ),
            )
            rows_inserted += 1

        conn.commit()
        logger.info("Park factors recomputed (multi-metric): %d rows inserted", rows_inserted)

    except Exception:
        logger.exception("Error computing park factors")
        conn.rollback()
    finally:
        conn.close()


@app.get("/api/parkfactors")
def api_parkfactors():
    """
    Return aggregated park factors: ONE ROW PER PARK.

    Query params:
      batter_side: 'L' or 'R' (optional, default all)
      pitcher_side: 'L' or 'R' (optional, default all)
      month: 4..10 (optional, default all)
      seasons_back: integer (optional, relative to max season)
    """
    from collections import defaultdict

    conn = get_db()

    batter_side = request.args.get("batter_side")
    pitcher_side = request.args.get("pitcher_side")
    month = request.args.get("month")
    seasons_back = request.args.get("seasons_back")

    where_clauses = ["1=1"]
    params = []

    if batter_side in ("L", "R"):
        where_clauses.append("batter_side = ?")
        params.append(batter_side)

    if pitcher_side in ("L", "R"):
        where_clauses.append("pitcher_side = ?")
        params.append(pitcher_side)

    if month and month.isdigit():
        where_clauses.append("month = ?")
        params.append(int(month))

    # Seasons-back filter relative to latest season present
    max_row = conn.execute("SELECT MAX(season) AS max_season FROM parkfactors").fetchone()
    max_season = max_row["max_season"] if max_row else None

    if max_season is not None and seasons_back and seasons_back.isdigit():
        n = int(seasons_back)
        if n > 0:
            min_season = max_season - n + 1
            where_clauses.append("season >= ?")
            params.append(min_season)

    where_sql = " AND ".join(where_clauses)

    sql = f"""
    SELECT
        season,
        month,
        team,
        batter_side,
        pitcher_side,
        pa_park,
        pa_other,
        hr_park,
        hr_other,
        triple_park,
        triple_other,
        double_park,
        double_other,
        single_park,
        single_other,
        so_park,
        so_other,
        bb_park,
        bb_other,
        hits_park
    FROM parkfactors
    WHERE {where_sql};
    """

    cur = conn.execute(sql, params)
    rows = cur.fetchall()

    # Aggregate to one row per park (team) for the current filter set
    agg = defaultdict(
        lambda: {
            "pa_park": 0,
            "pa_other": 0,
            "hr_park": 0,
            "hr_other": 0,
            "triple_park": 0,
            "triple_other": 0,
            "double_park": 0,
            "double_other": 0,
            "single_park": 0,
            "single_other": 0,
            "so_park": 0,
            "so_other": 0,
            "bb_park": 0,
            "bb_other": 0,
            "hits_park": 0,
        }
    )

    for r in rows:
        team = r["team"]
        a = agg[team]

        a["pa_park"]   += r["pa_park"] or 0
        a["pa_other"]  += r["pa_other"] or 0

        a["hr_park"]   += r["hr_park"] or 0
        a["hr_other"]  += r["hr_other"] or 0

        a["triple_park"]  += r["triple_park"] or 0
        a["triple_other"] += r["triple_other"] or 0

        a["double_park"]  += r["double_park"] or 0
        a["double_other"] += r["double_other"] or 0

        a["single_park"]  += r["single_park"] or 0
        a["single_other"] += r["single_other"] or 0

        a["so_park"]   += r["so_park"] or 0
        a["so_other"]  += r["so_other"] or 0

        a["bb_park"]   += r["bb_park"] or 0
        a["bb_other"]  += r["bb_other"] or 0

        a["hits_park"] += r["hits_park"] or 0

    result = []
    for team, a in agg.items():
        result.append(
            {
                "team": team,
                "pa_park": a["pa_park"],
                "pa_other": a["pa_other"],
                "hr_park": a["hr_park"],
                "hr_other": a["hr_other"],
                "triple_park": a["triple_park"],
                "triple_other": a["triple_other"],
                "double_park": a["double_park"],
                "double_other": a["double_other"],
                "single_park": a["single_park"],
                "single_other": a["single_other"],
                "so_park": a["so_park"],
                "so_other": a["so_other"],
                "bb_park": a["bb_park"],
                "bb_other": a["bb_other"],
                "hits_park": a["hits_park"],
            }
        )

    # Sort parks by HR index as a default "power" sort, but front-end now
    # chooses which metric to display in the index. You can keep HR-based
    # sort or change later.
    def hr_index_for_row(r):
        pa_park = r["pa_park"] or 0
        pa_other = r["pa_other"] or 0
        if pa_park <= 0 or pa_other <= 0:
            return 100.0
        hr_rate_park = (r["hr_park"] or 0) / pa_park
        hr_rate_other = (r["hr_other"] or 0) / pa_other
        if hr_rate_other <= 0:
            return 100.0
        return 100.0 * (hr_rate_park / hr_rate_other)

    result.sort(key=hr_index_for_row, reverse=True)

    return jsonify(result)


def _schedule_parkfactor_job():
    """
    Start a background thread that:
      1) Runs recompute_park_factors() once on startup
      2) Then runs it every day around 4:00 AM server time
    """

    def runner():
        # Initial run
        try:
            logger.info("Initial park factor recompute on startup...")
            recompute_park_factors()
        except Exception:
            logger.exception("Error computing park factors on startup")

        while True:
            now = datetime.now()
            # Target = next 4:00 AM
            target = now.replace(hour=4, minute=0, second=0, microsecond=0)
            if target <= now:
                target = target + timedelta(days=1)

            sleep_seconds = (target - now).total_seconds()
            # Safety: never spin in a tight loop
            time.sleep(max(60, sleep_seconds))

            try:
                logger.info("Nightly 4AM park factor recompute...")
                recompute_park_factors()
            except Exception:
                logger.exception("Error in nightly park factor recompute job")

    t = threading.Thread(target=runner, daemon=True)
    t.start()

# TrackMan webhook and API endpoints are now handled by trackman.routes.trackman_bp
# (registered above via app.register_blueprint).  See trackman/routes.py.

if __name__ == "__main__":
    # Avoid double-scheduling when Flask debug reloader is active
    is_reloader_child = os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    if not app.debug or is_reloader_child:
        _schedule_parkfactor_job()

    # threaded=True is required for concurrent SSE connections.
    # Each SSE client holds an open HTTP connection; without threading they
    # block each other and only one stream works at a time.
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
