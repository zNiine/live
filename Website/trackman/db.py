"""
trackman/db.py

Migration-safe database setup for tm.db.
All schema changes are additive: columns/tables/indexes are only created if
they do not already exist. Existing data is never deleted.

Call run_migrations() once at app startup.
"""

import os
import sqlite3
import logging

logger = logging.getLogger(__name__)

TM_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tm.db")


def get_conn(path: str = None) -> sqlite3.Connection:
    """
    Open a WAL-mode connection with a 30-second timeout.
    Returns a connection with row_factory=sqlite3.Row set.
    """
    p = path or TM_DB_PATH
    conn = sqlite3.connect(p, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


# ---------------------------------------------------------------------------
# Schema introspection helpers
# ---------------------------------------------------------------------------

def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    cur = conn.execute(f"PRAGMA table_info({table})")
    return any(row["name"] == column for row in cur.fetchall())


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    )
    return cur.fetchone() is not None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_migrations(path: str = None) -> None:
    """
    Idempotent schema upgrade — safe to call every time the app starts.
    Never drops tables, never deletes rows.

    1. Creates trackman_events if it does not exist (fresh install).
    2. Adds any missing columns to trackman_events.
    3. Creates trackman_sessions if it does not exist.
    4. Creates auth tables (users, referral_codes).
    5. Creates any missing indexes.
    """
    conn = get_conn(path)
    try:
        _ensure_base_table(conn)
        _migrate_trackman_events(conn)
        _create_trackman_sessions(conn)
        _create_auth_tables(conn)
        _create_indexes(conn)
        conn.commit()
        logger.info("TrackMan DB migrations completed successfully.")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Migration steps
# ---------------------------------------------------------------------------

def _ensure_base_table(conn: sqlite3.Connection) -> None:
    """
    Create trackman_events with its original columns if it doesn't exist.
    If the table already exists this is a no-op.

    Index creation is intentionally NOT done here — indexes are created in
    _create_indexes() which runs after _migrate_trackman_events() has had a
    chance to add any missing columns.  Creating indexes here would fail on a
    pre-migration table that doesn't yet have event_id / session_id / etc.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trackman_events (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            received_at      TEXT    NOT NULL,
            event_id         TEXT,
            event_type       TEXT,
            subject          TEXT,
            play_id          TEXT,
            session_id       TEXT,
            event_time       TEXT,
            data_time        TEXT,
            sequence_number  INTEGER,
            data_json        TEXT    NOT NULL
        )
    """)


def _migrate_trackman_events(conn: sqlite3.Connection) -> None:
    """
    Additive ALTER TABLE: add new columns to trackman_events only if missing.

    Includes both the "original" columns (event_id, session_id, etc.) that
    older tables may not have, and the new ML/session enrichment columns.
    """
    new_columns = [
        # Base columns that old tables may be missing
        ("event_id",                         "TEXT"),
        ("event_type",                        "TEXT"),
        ("subject",                           "TEXT"),
        ("play_id",                           "TEXT"),
        ("session_id",                        "TEXT"),
        ("event_time",                        "TEXT"),
        ("data_time",                         "TEXT"),
        ("sequence_number",                   "INTEGER"),
        # New enrichment + ML columns
        ("venue_name",                        "TEXT"),
        ("field_name",                        "TEXT"),
        ("field_short_name",                  "TEXT"),
        ("game_reference",                    "TEXT"),
        ("predicted_pitch_type",              "TEXT"),
        ("predicted_pitch_type_confidence",   "REAL"),
        ("predicted_inplay_hit_probability",  "REAL"),
        ("predicted_inplay_out_probability",  "REAL"),
        ("prediction_model_version",          "TEXT"),
        ("prediction_status",                 "TEXT"),
    ]
    for col, coltype in new_columns:
        if not _column_exists(conn, "trackman_events", col):
            conn.execute(
                f"ALTER TABLE trackman_events ADD COLUMN {col} {coltype}"
            )
            logger.info("Migration: added trackman_events.%s (%s)", col, coltype)


def _create_trackman_sessions(conn: sqlite3.Connection) -> None:
    """
    Create the trackman_sessions lookup table if it doesn't already exist.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trackman_sessions (
            session_id          TEXT PRIMARY KEY,
            game_reference      TEXT,
            venue_name          TEXT,
            field_name          TEXT,
            field_short_name    TEXT,
            home_team_id        TEXT,
            home_team_name      TEXT,
            away_team_id        TEXT,
            away_team_name      TEXT,
            session_state       TEXT,
            session_started_utc TEXT,
            session_ended_utc   TEXT,
            last_event_time     TEXT,
            raw_json            TEXT
        )
    """)


def _create_auth_tables(conn: sqlite3.Connection) -> None:
    """Create users and referral_codes tables if they don't already exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            username           TEXT    NOT NULL UNIQUE,
            password_hash      TEXT    NOT NULL,
            referral_code_used TEXT,
            created_at         TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS referral_codes (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            code     TEXT NOT NULL UNIQUE,
            used_by  TEXT,
            used_at  TEXT
        )
    """)


def _create_indexes(conn: sqlite3.Connection) -> None:
    """
    Create indexes only when the referenced column actually exists.
    Every index uses IF NOT EXISTS so this is safe to re-run at startup.
    trackman_events indexes are guarded because the table may have been created
    before the new columns were added (pre-migration schema).
    """
    # ── trackman_events ───────────────────────────────────────────────────────
    if _column_exists(conn, "trackman_events", "event_id"):
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_trackman_event_id
            ON trackman_events(event_id)
        """)

    if _column_exists(conn, "trackman_events", "session_id"):
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_trackman_session_id
            ON trackman_events(session_id)
        """)

    if _column_exists(conn, "trackman_events", "play_id"):
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_trackman_play_id
            ON trackman_events(play_id)
        """)

    if _column_exists(conn, "trackman_events", "received_at"):
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_trackman_received_at
            ON trackman_events(received_at)
        """)

    if _column_exists(conn, "trackman_events", "event_time"):
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tm_event_time
            ON trackman_events(event_time)
        """)

    # ── trackman_sessions (all columns present at creation time) ─────────────
    if _table_exists(conn, "trackman_sessions"):
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tm_sess_venue
            ON trackman_sessions(venue_name)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tm_sess_field
            ON trackman_sessions(field_name)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tm_sess_last
            ON trackman_sessions(last_event_time)
        """)
