"""
trackman/backfill.py

Backfill routines — all idempotent, all non-destructive.

Functions
---------
backfill_sessions_from_events()
    Parse already-stored PlayByPlaySession events and upsert into
    trackman_sessions.  Recovers session metadata from raw JSON so that
    older events can be enriched.

backfill_event_metadata()
    For events where venue_name / event_id are still NULL, look up the
    session and fill them in.  Also back-populates event_id, event_time,
    data_time, sequence_number from the stored raw_json envelope.

backfill_pitch_predictions()
    Run the pitch-type model against historical BallData (Pitch) rows
    that are missing a prediction.

backfill_inplay_predictions()
    Run the in-play model against historical BallData (Hit) rows that are
    missing an in-play prediction.

run_all_backfills()
    Convenience wrapper that calls all four functions in order.

Each function processes rows in batches (LIMIT) to avoid holding a huge
result set in memory for large databases.  Run it again if you want to
process more rows.
"""

import json
import logging
from datetime import datetime

from .db import get_conn

logger = logging.getLogger(__name__)

BATCH = 5_000   # rows per call — increase if your DB is small / fast


# ---------------------------------------------------------------------------
# 1. Rebuild trackman_sessions from stored events
# ---------------------------------------------------------------------------

def backfill_sessions_from_events() -> int:
    """
    Scan trackman_events for PlayByPlaySession rows and upsert into
    trackman_sessions.  Returns the number of session rows upserted.
    """
    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT id, data_json
            FROM   trackman_events
            WHERE  event_type LIKE '%PlayByPlaySession%'
            ORDER  BY id ASC
        """).fetchall()

        logger.info(
            "backfill_sessions: scanning %d PlayByPlaySession events", len(rows)
        )
        upserted = 0

        for row in rows:
            try:
                evt    = json.loads(row["data_json"])
                data   = evt.get("data", {}) or {}
                sid    = data.get("SessionId")
                if not sid:
                    continue

                loc    = data.get("Location", {}) or {}
                venue  = loc.get("Venue", {}) or {}
                field  = loc.get("Field", {}) or {}
                home   = data.get("HomeTeam", {}) or {}
                away   = data.get("AwayTeam", {}) or {}
                raw_state = data.get("SessionState", "") or ""
                # SessionState may arrive as a dict {"Value": "Started"} or plain string
                if isinstance(raw_state, dict):
                    state = str(raw_state.get("Value", "") or "")
                else:
                    state = str(raw_state)
                etime  = evt.get("eventTime")

                started = etime if state == "Started" else None
                ended   = etime if state in ("Ended", "Stopped") else None

                conn.execute("""
                    INSERT INTO trackman_sessions (
                        session_id,      game_reference,
                        venue_name,      field_name,      field_short_name,
                        home_team_id,    home_team_name,
                        away_team_id,    away_team_name,
                        session_state,
                        session_started_utc, session_ended_utc,
                        last_event_time, raw_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        game_reference      = COALESCE(excluded.game_reference,
                                                       trackman_sessions.game_reference),
                        venue_name          = COALESCE(excluded.venue_name,
                                                       trackman_sessions.venue_name),
                        field_name          = COALESCE(excluded.field_name,
                                                       trackman_sessions.field_name),
                        field_short_name    = COALESCE(excluded.field_short_name,
                                                       trackman_sessions.field_short_name),
                        home_team_id        = COALESCE(excluded.home_team_id,
                                                       trackman_sessions.home_team_id),
                        home_team_name      = COALESCE(excluded.home_team_name,
                                                       trackman_sessions.home_team_name),
                        away_team_id        = COALESCE(excluded.away_team_id,
                                                       trackman_sessions.away_team_id),
                        away_team_name      = COALESCE(excluded.away_team_name,
                                                       trackman_sessions.away_team_name),
                        session_state       = excluded.session_state,
                        session_started_utc = COALESCE(
                                                trackman_sessions.session_started_utc,
                                                excluded.session_started_utc),
                        session_ended_utc   = COALESCE(
                                                excluded.session_ended_utc,
                                                trackman_sessions.session_ended_utc),
                        last_event_time     = COALESCE(excluded.last_event_time,
                                                       trackman_sessions.last_event_time),
                        raw_json            = excluded.raw_json
                """, (
                    sid,
                    data.get("GameReference"),
                    venue.get("Name"),
                    field.get("Name"),
                    field.get("ShortName"),
                    home.get("Id"),
                    home.get("Name"),
                    away.get("Id"),
                    away.get("Name"),
                    state,
                    started,
                    ended,
                    etime,
                    json.dumps(evt),
                ))
                upserted += 1

            except Exception as exc:
                logger.warning(
                    "backfill_sessions: error on event row id=%s: %s",
                    row["id"], exc
                )

        conn.commit()
        logger.info("backfill_sessions: upserted %d session records", upserted)
        return upserted
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. Enrich event rows with metadata from sessions and raw JSON
# ---------------------------------------------------------------------------

def backfill_event_metadata() -> int:
    """
    For events that still have NULL venue_name or event_id, fill in:
      - event_id, event_time, data_time, sequence_number  (from raw JSON)
      - session_id                                        (if missing)
      - venue_name, field_name, field_short_name, game_reference
                                                          (from trackman_sessions)

    Returns number of rows updated.
    """
    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT id, session_id, data_json
            FROM   trackman_events
            WHERE  venue_name IS NULL OR event_id IS NULL
            ORDER  BY id ASC
            LIMIT  ?
        """, (BATCH,)).fetchall()

        logger.info(
            "backfill_event_metadata: %d rows need enrichment", len(rows)
        )
        updated = 0

        for row in rows:
            try:
                evt    = json.loads(row["data_json"])
                data   = evt.get("data", {}) or {}
                sid    = row["session_id"] or data.get("SessionId")

                # Envelope-level metadata
                event_id   = evt.get("id")
                event_time = evt.get("eventTime")
                tagger     = data.get("TaggerBehavior", {}) or {}
                seq        = tagger.get("SequenceNumber")
                data_time  = data.get("Time") or data.get("DataTime")

                # Session enrichment
                sess = {}
                if sid:
                    sess_row = conn.execute(
                        "SELECT venue_name, field_name, field_short_name, game_reference "
                        "FROM trackman_sessions WHERE session_id = ?",
                        (sid,)
                    ).fetchone()
                    if sess_row:
                        sess = dict(sess_row)

                conn.execute("""
                    UPDATE trackman_events SET
                        event_id         = COALESCE(event_id,         ?),
                        event_time       = COALESCE(event_time,       ?),
                        data_time        = COALESCE(data_time,        ?),
                        sequence_number  = COALESCE(sequence_number,  ?),
                        session_id       = COALESCE(session_id,       ?),
                        venue_name       = COALESCE(venue_name,       ?),
                        field_name       = COALESCE(field_name,       ?),
                        field_short_name = COALESCE(field_short_name, ?),
                        game_reference   = COALESCE(game_reference,   ?)
                    WHERE id = ?
                """, (
                    event_id,   event_time,             data_time,
                    seq,        sid,
                    sess.get("venue_name"),
                    sess.get("field_name"),
                    sess.get("field_short_name"),
                    sess.get("game_reference"),
                    row["id"],
                ))
                updated += 1

            except Exception as exc:
                logger.warning(
                    "backfill_event_metadata: error on row id=%s: %s",
                    row["id"], exc
                )

        conn.commit()
        logger.info("backfill_event_metadata: updated %d rows", updated)
        return updated
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. Pitch-type predictions for historical pitch events
# ---------------------------------------------------------------------------

def backfill_pitch_predictions() -> int:
    """
    Run the pitch-type model on BallData (Pitch) events that have no
    prediction yet.  Writes prediction columns back into the same row.

    Returns number of rows processed (including "not_a_pitch" skips).
    """
    from .models import run_pitch_inference  # lazy import avoids circular dep

    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT id, data_json
            FROM   trackman_events
            WHERE  (prediction_status IS NULL
                    OR prediction_status = 'model_not_loaded'
                    OR prediction_status LIKE 'error:%'
                    OR prediction_status LIKE 'insufficient%')
              AND  predicted_pitch_type IS NULL
              AND  event_type LIKE '%BallData%'
            ORDER  BY id ASC
            LIMIT  ?
        """, (BATCH,)).fetchall()

        logger.info(
            "backfill_pitch_predictions: processing %d candidate rows", len(rows)
        )
        processed = 0

        for row in rows:
            try:
                evt  = json.loads(row["data_json"])
                data = evt.get("data", {}) or {}
                ball = data.get("Ball", {}) or {}
                kind = ball.get("Kind") or data.get("Kind")

                if kind != "Pitch":
                    conn.execute(
                        "UPDATE trackman_events "
                        "SET prediction_status = ? "
                        "WHERE id = ?",
                        ("not_a_pitch", row["id"]),
                    )
                    processed += 1
                    continue

                result = run_pitch_inference(data)
                conn.execute("""
                    UPDATE trackman_events SET
                        predicted_pitch_type            = ?,
                        predicted_pitch_type_confidence = ?,
                        prediction_model_version        = ?,
                        prediction_status               = ?
                    WHERE id = ?
                """, (
                    result.get("predicted_pitch_type"),
                    result.get("confidence"),
                    result.get("model_version"),
                    result.get("status"),
                    row["id"],
                ))
                processed += 1

            except Exception as exc:
                logger.warning(
                    "backfill_pitch_predictions: error on row id=%s: %s",
                    row["id"], exc
                )
                try:
                    conn.execute(
                        "UPDATE trackman_events "
                        "SET prediction_status = ? "
                        "WHERE id = ?",
                        (f"backfill_error: {exc}", row["id"]),
                    )
                except Exception:
                    pass

        conn.commit()
        logger.info(
            "backfill_pitch_predictions: processed %d rows", processed
        )
        return processed
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. In-play predictions for historical hit events
# ---------------------------------------------------------------------------

def backfill_inplay_predictions() -> int:
    """
    Run the in-play model on BallData (Hit) events that are missing
    predicted_inplay_hit_probability.

    Returns number of rows updated.
    """
    from .models import run_inplay_inference

    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT id, data_json
            FROM   trackman_events
            WHERE  predicted_inplay_hit_probability IS NULL
              AND  event_type LIKE '%BallData%'
            ORDER  BY id ASC
            LIMIT  ?
        """, (BATCH,)).fetchall()

        logger.info(
            "backfill_inplay_predictions: processing %d candidate rows", len(rows)
        )
        updated = 0

        for row in rows:
            try:
                evt  = json.loads(row["data_json"])
                data = evt.get("data", {}) or {}
                ball = data.get("Ball", {}) or {}
                kind = ball.get("Kind") or data.get("Kind")

                if kind != "Hit":
                    continue  # skip — only process in-play hits

                # Skip foul balls (horizontal angle outside -45 to 45 degrees)
                ha = (data.get("Hit") or {}).get("Launch", {}).get("HorizontalAngle")
                if ha is not None and not (-45 <= float(ha) <= 45):
                    continue

                result = run_inplay_inference(data)
                conn.execute("""
                    UPDATE trackman_events SET
                        predicted_inplay_hit_probability = ?,
                        predicted_inplay_out_probability = ?,
                        prediction_model_version         = ?,
                        prediction_status                = ?
                    WHERE id = ?
                """, (
                    result.get("hit_probability"),
                    result.get("out_probability"),
                    result.get("model_version"),
                    result.get("status"),
                    row["id"],
                ))
                updated += 1

            except Exception as exc:
                logger.warning(
                    "backfill_inplay_predictions: error on row id=%s: %s",
                    row["id"], exc
                )

        conn.commit()
        logger.info(
            "backfill_inplay_predictions: updated %d rows", updated
        )
        return updated
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Convenience: run all four
# ---------------------------------------------------------------------------

def run_all_backfills() -> None:
    """Run every backfill routine in the correct dependency order."""
    logger.info("=== Starting full TrackMan backfill ===")
    n1 = backfill_sessions_from_events()
    n2 = backfill_event_metadata()
    n3 = backfill_pitch_predictions()
    n4 = backfill_inplay_predictions()
    logger.info(
        "=== Backfill complete: sessions=%d, metadata=%d, pitches=%d, inplay=%d ===",
        n1, n2, n3, n4,
    )
