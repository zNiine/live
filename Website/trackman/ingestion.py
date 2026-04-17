"""
trackman/ingestion.py

Saves incoming TrackMan EventGrid webhook events to tm.db.

Responsibilities
----------------
- Extract metadata fields from the EventGrid envelope (id, eventTime, etc.)
- Upsert into trackman_sessions when a PlayByPlaySession event arrives
- Enrich the trackman_events row with session metadata (venue, field, game)
- Run lightweight ML inference inline for pitch and hit events
- Store prediction results alongside the event row

The function save_trackman_event() is called once per EventGrid event object
and is designed to be fast: DB round-trips are minimised and model inference
is optional / gracefully skipped if the model is not loaded.
"""

import json
import logging
from datetime import datetime

from .db import get_conn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def _upsert_session(conn, data: dict, raw_evt: dict) -> None:
    """
    Insert or update a row in trackman_sessions from a PlayByPlaySession event.

    Uses ON CONFLICT … DO UPDATE with COALESCE so that
    - session_started_utc is set only once (first Started event)
    - session_ended_utc is set when state is Ended/Stopped and never overwritten
      with NULL on subsequent events
    - All other fields always reflect the latest event
    """
    session_id = data.get("SessionId")
    if not session_id:
        return

    location = data.get("Location", {}) or {}
    venue    = location.get("Venue", {}) or {}
    field    = location.get("Field", {}) or {}
    home     = data.get("HomeTeam", {}) or {}
    away     = data.get("AwayTeam", {}) or {}
    # SessionState can be a plain string (v1) or an object (v2.0.0)
    now  = datetime.utcnow().isoformat()
    _ss  = data.get("SessionState") or {}
    if isinstance(_ss, dict):
        state           = _ss.get("State", "")
        session_started = _ss.get("SessionStartedUtc")
        session_ended   = _ss.get("SessionEndedUtc")
    else:
        state           = str(_ss)
        session_started = now if state == "Started" else None
        session_ended   = now if state in ("Ended", "Stopped") else None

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
            game_reference   = excluded.game_reference,
            venue_name       = excluded.venue_name,
            field_name       = excluded.field_name,
            field_short_name = excluded.field_short_name,
            home_team_id     = excluded.home_team_id,
            home_team_name   = excluded.home_team_name,
            away_team_id     = excluded.away_team_id,
            away_team_name   = excluded.away_team_name,
            session_state    = excluded.session_state,
            session_started_utc = COALESCE(
                                    trackman_sessions.session_started_utc,
                                    excluded.session_started_utc),
            session_ended_utc   = COALESCE(
                                    excluded.session_ended_utc,
                                    trackman_sessions.session_ended_utc),
            last_event_time  = excluded.last_event_time,
            raw_json         = excluded.raw_json
    """, (
        session_id,
        data.get("GameReference"),
        venue.get("Name"),
        field.get("Name"),
        field.get("ShortName"),
        home.get("Id"),
        home.get("Name"),
        away.get("Id"),
        away.get("Name"),
        state,
        session_started,
        session_ended,
        now,
        json.dumps(raw_evt),
    ))

    # Retroactively stamp any events that arrived before this session event
    # (i.e. events whose venue_name is still NULL for this session_id).
    if venue.get("Name"):
        conn.execute("""
            UPDATE trackman_events
            SET venue_name       = ?,
                field_name       = ?,
                field_short_name = ?,
                game_reference   = ?
            WHERE session_id = ?
              AND venue_name IS NULL
        """, (
            venue.get("Name"),
            field.get("Name"),
            field.get("ShortName"),
            data.get("GameReference"),
            session_id,
        ))


def _get_session_enrichment(conn, session_id: str) -> dict:
    """Return venue/field/game_reference from trackman_sessions, or {}."""
    if not session_id:
        return {}
    row = conn.execute(
        "SELECT venue_name, field_name, field_short_name, game_reference "
        "FROM trackman_sessions WHERE session_id = ?",
        (session_id,)
    ).fetchone()
    return dict(row) if row else {}


# ---------------------------------------------------------------------------
# Inference dispatch
# ---------------------------------------------------------------------------

def _run_inference(kind: str, data: dict) -> dict:
    """
    Dispatch inference to the appropriate model.
    Always returns a dict; never raises.
    """
    # Import here to avoid circular imports at module load time
    from .models import run_pitch_inference, run_inplay_inference

    try:
        if kind == "Pitch":
            return run_pitch_inference(data)
        elif kind == "Hit":
            # Skip foul balls (horizontal angle outside -45 to 45 degrees)
            ha = (data.get("Hit") or {}).get("Launch", {}).get("HorizontalAngle")
            if ha is not None and not (-45 <= float(ha) <= 45):
                return {"status": "skipped_foul"}
            return run_inplay_inference(data)
    except Exception as exc:
        logger.warning("Inference dispatch error (kind=%s): %s", kind, exc)
        return {"status": f"dispatch_error: {exc}"}
    return {}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def save_trackman_event(evt: dict) -> None:
    """
    Persist a single EventGrid event dict into tm.db.

    Steps:
      1. Extract envelope-level metadata (id, eventTime, subject, eventType)
      2. Extract data-level fields (SessionId, PlayId, TaggerBehavior, etc.)
      3. If PlayByPlaySession: upsert into trackman_sessions
      4. Otherwise: update last_event_time on the session
      5. Look up session enrichment (venue / field / game)
      6. Run ML inference for Pitch or Hit events
      7. INSERT OR IGNORE into trackman_events (event_id uniqueness is enforced
         by the unique index; duplicate events from EventGrid retries are dropped)

    This function commits its own transaction and is safe to call concurrently
    because SQLite WAL mode allows multiple readers and one writer at a time,
    and the timeout=30 setting prevents short bursts from erroring.
    """
    received_at = datetime.utcnow().isoformat()

    # ---- EventGrid envelope fields ----------------------------------------
    event_id        = evt.get("id")
    event_type      = evt.get("eventType", "")
    subject         = evt.get("subject")
    event_time_raw  = evt.get("eventTime")

    # ---- Data payload -------------------------------------------------------
    data            = evt.get("data", {}) or {}
    play_id         = data.get("PlayId")
    session_id      = data.get("SessionId")

    tagger          = data.get("TaggerBehavior", {}) or {}
    sequence_number = tagger.get("SequenceNumber")
    data_time       = data.get("Time") or data.get("DataTime")

    # ---- Skip warmup pitches -----------------------------------------------
    # BallDataReceived events where TaggerBehavior.IsWarmup is True are
    # bullpen/warm-up throws — not real in-game pitches, don't store them.
    if tagger.get("IsWarmup") is True and "BallDataReceived" in (event_type or ""):
        logger.debug("Skipping warmup event id=%s (IsWarmup=True)", event_id)
        return

    # ---- Ball kind (Pitch / Hit) -------------------------------------------
    ball = data.get("Ball", {}) or {}
    kind = ball.get("Kind") or data.get("Kind")

    conn = get_conn()
    try:
        # ---- Session upsert / last_event_time update ----------------------
        if "PlayByPlaySession" in (event_type or ""):
            _upsert_session(conn, data, evt)
        elif session_id:
            # Auto-create a stub row for sessions that arrive without a
            # PlayByPlaySession event first (e.g. TrackMan v2.1 ordering).
            conn.execute("""
                INSERT OR IGNORE INTO trackman_sessions
                    (session_id, session_state, last_event_time)
                VALUES (?, '', ?)
            """, (session_id, received_at))
            conn.execute(
                "UPDATE trackman_sessions "
                "SET last_event_time = ? "
                "WHERE session_id = ?",
                (received_at, session_id),
            )

        # ---- Session enrichment -------------------------------------------
        sess = _get_session_enrichment(conn, session_id)

        # ---- ML inference -------------------------------------------------
        pred_pitch_type  = None
        pred_pitch_conf  = None
        pred_hit_prob    = None
        pred_out_prob    = None
        pred_version     = None
        pred_status      = None

        if kind in ("Pitch", "Hit"):
            result = _run_inference(kind, data)
            pred_version = result.get("model_version")
            pred_status  = result.get("status")
            if kind == "Pitch":
                pred_pitch_type = result.get("predicted_pitch_type")
                pred_pitch_conf = result.get("confidence")
            else:
                pred_hit_prob = result.get("hit_probability")
                pred_out_prob = result.get("out_probability")

        # ---- Persist event ------------------------------------------------
        conn.execute("""
            INSERT OR IGNORE INTO trackman_events (
                received_at,         event_id,           event_type,
                subject,             play_id,            session_id,
                event_time,          data_time,          sequence_number,
                data_json,
                venue_name,          field_name,         field_short_name,
                game_reference,
                predicted_pitch_type,             predicted_pitch_type_confidence,
                predicted_inplay_hit_probability, predicted_inplay_out_probability,
                prediction_model_version,         prediction_status
            ) VALUES (
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?,
                ?, ?, ?,
                ?,
                ?, ?,
                ?, ?,
                ?, ?
            )
        """, (
            received_at,          event_id,           event_type,
            subject,              play_id,            session_id,
            event_time_raw,       data_time,          sequence_number,
            json.dumps(evt),
            sess.get("venue_name"),       sess.get("field_name"),
            sess.get("field_short_name"), sess.get("game_reference"),
            pred_pitch_type,       pred_pitch_conf,
            pred_hit_prob,         pred_out_prob,
            pred_version,          pred_status,
        ))
        conn.commit()

        # ---- Firebase push (non-blocking) ---------------------------------
        if kind in ("Pitch", "Hit"):
            try:
                from .firebase_push import push_event
                push_event(
                    venue_name  = sess.get("venue_name", ""),
                    evt         = evt,
                    predictions = {
                        "pitch_type":      pred_pitch_type,
                        "confidence":      pred_pitch_conf,
                        "hit_probability": pred_hit_prob,
                        "out_probability": pred_out_prob,
                        "model_version":   pred_version,
                    },
                )
            except Exception as fb_exc:
                logger.debug("Firebase push skipped: %s", fb_exc)

    except Exception:
        conn.rollback()
        logger.exception("Error saving trackman event id=%s", event_id)
        raise
    finally:
        conn.close()
