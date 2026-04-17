"""
trackman/routes.py

Flask Blueprint — all TrackMan-related HTTP endpoints.

Replaces the original inline webhook routes in app.py.
Register with:
    from trackman.routes import trackman_bp
    app.register_blueprint(trackman_bp)

Endpoints
---------
Webhook ingestion
    POST /webhook/trackman
    GET  /webhook/trackman/health

Session browsing
    GET  /api/trackman/sessions/active
    GET  /api/trackman/session/<session_id>/events
    GET  /api/trackman/session/<session_id>/stream        (SSE — one session)

Global live stream
    GET  /api/trackman/stream                             (SSE — all active sessions)
        ?session_id=   filter to one session
        ?kind=pitch    filter to Pitch events only
        ?kind=hit      filter to Hit events only

Play-level join
    GET  /api/trackman/session/<session_id>/play/<play_id>

Testing / inspection
    GET  /api/trackman/test/recent-pitches
    GET  /api/trackman/test/recent-inplay

Admin / backfill
    POST /api/trackman/admin/backfill
    POST /api/trackman/admin/reload-models

SSE event types emitted
-----------------------
    session_started       — new PlayByPlaySession detected
    PlayByPlaySession     — session state change
    BallDataReceived      — pitch or hit ball event (includes predictions)
    PlayMetadataReceived  — play metadata
    keepalive             — heartbeat every 15 s so proxies don't drop the connection
"""

import json
import logging
import time
from datetime import datetime, timedelta

from flask import Blueprint, Response, jsonify, request, stream_with_context

from .db import get_conn
from .ingestion import save_trackman_event

logger = logging.getLogger(__name__)

trackman_bp = Blueprint("trackman", __name__)


# ===========================================================================
# Webhook ingestion
# ===========================================================================

@trackman_bp.get("/webhook/trackman/health")
def trackman_health():
    return jsonify({"ok": True}), 200


@trackman_bp.post("/webhook/trackman")
def trackman_webhook():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Invalid JSON"}), 400

    events = payload if isinstance(payload, list) else [payload]

    # EventGrid validation handshake — must respond before processing
    for evt in events:
        if evt.get("eventType") == "Microsoft.EventGrid.SubscriptionValidationEvent":
            code = evt.get("data", {}).get("validationCode")
            return jsonify({"validationResponse": code}), 200

    errors = []
    for evt in events:
        try:
            save_trackman_event(evt)
        except Exception as exc:
            logger.exception("Failed to save event id=%s", evt.get("id"))
            errors.append(str(exc))

    if errors:
        # Return 200 so EventGrid doesn't retry; log the errors
        return jsonify({"status": "partial_error", "errors": errors}), 200

    return jsonify({"status": "ok"}), 200


# ===========================================================================
# Session endpoints
# ===========================================================================

@trackman_bp.get("/api/trackman/venues")
def api_venues():
    """Return all venues that have at least one stored session, with event counts."""
    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT
                COALESCE(s.venue_name, 'Unknown Venue') AS venue_name,
                COUNT(te.id) AS event_count
            FROM   trackman_sessions s
            LEFT JOIN trackman_events te ON te.session_id = s.session_id
            GROUP  BY s.venue_name
            ORDER  BY MAX(COALESCE(s.last_event_time, '')) DESC
        """).fetchall()
        return jsonify([dict(r) for r in rows])
    finally:
        conn.close()


@trackman_bp.get("/api/trackman/sessions")
def api_all_sessions():
    """
    Return sessions ordered by most-recent activity first.

    Query params:
        venue  — optional; substring match on venue_name
        limit  — max rows to return (default 200, max 500)
    """
    venue = request.args.get("venue", "").strip() or None
    limit = min(int(request.args.get("limit", 200) or 200), 500)
    conn = get_conn()
    try:
        if venue == "Unknown Venue":
            where  = "WHERE s.venue_name IS NULL"
            params = []
        elif venue:
            where  = "WHERE s.venue_name LIKE ?"
            params = [f"%{venue}%"]
        else:
            where  = ""
            params = []
        params = params + [limit]
        rows = conn.execute(f"""
            SELECT
                s.session_id,
                s.game_reference,
                s.venue_name,
                s.field_name,
                s.home_team_name,
                s.away_team_name,
                s.session_state,
                s.session_started_utc,
                s.session_ended_utc,
                s.last_event_time,
                COUNT(te.id) AS event_count
            FROM trackman_sessions s
            LEFT JOIN trackman_events te ON te.session_id = s.session_id
            {where}
            GROUP BY s.session_id
            ORDER BY COALESCE(s.last_event_time, s.session_started_utc) DESC
            LIMIT ?
        """, params).fetchall()
        return jsonify([dict(r) for r in rows])
    finally:
        conn.close()


@trackman_bp.get("/api/trackman/sessions/active")
def api_active_sessions():
    """
    Return sessions that are either:
      - Not yet ended (session_ended_utc IS NULL), OR
      - Had activity within the last 15 minutes
    """
    conn = get_conn()
    try:
        cutoff = (datetime.utcnow() - timedelta(minutes=15)).isoformat()
        rows = conn.execute("""
            SELECT
                session_id, game_reference,
                venue_name, field_name, field_short_name,
                home_team_name, away_team_name, session_state,
                session_started_utc, session_ended_utc, last_event_time
            FROM trackman_sessions
            WHERE session_ended_utc IS NULL
               OR last_event_time >= ?
            ORDER BY last_event_time DESC
        """, (cutoff,)).fetchall()
        return jsonify([dict(r) for r in rows])
    finally:
        conn.close()


@trackman_bp.get("/api/trackman/session/<session_id>/events")
def api_session_events(session_id: str):
    """
    Return events for one session ordered by id ASC.

    Query params:
        since_id  int  — return only rows with id > this value (for polling)
        limit     int  — max rows to return (default 500)
    """
    since_id = request.args.get("since_id", type=int, default=0)
    limit    = request.args.get("limit",    type=int, default=500)

    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT
                id, received_at, event_id, event_type, subject,
                play_id, session_id, event_time, data_time, sequence_number,
                venue_name, field_name, field_short_name, game_reference,
                predicted_pitch_type, predicted_pitch_type_confidence,
                predicted_inplay_hit_probability, predicted_inplay_out_probability,
                prediction_model_version, prediction_status,
                data_json
            FROM trackman_events
            WHERE session_id = ? AND id > ?
            ORDER BY id ASC
            LIMIT ?
        """, (session_id, since_id, limit)).fetchall()
        return jsonify([dict(r) for r in rows])
    finally:
        conn.close()


@trackman_bp.get("/api/trackman/session/<session_id>/stream")
def api_session_stream(session_id: str):
    """
    Server-Sent Events stream scoped to one session.

    The client may send a ``Last-Event-ID`` header to resume from a known
    row id.  Each SSE frame has:
        event: <short event type>
        id:    <row id>
        data:  <JSON payload including predictions>

    This endpoint polls SQLite every second.  For production scale, move
    the polling loop to a thread/process and push via a message broker,
    but the contract here is the same.
    """
    last_id_header = request.headers.get("Last-Event-ID", "").strip()
    try:
        last_id = int(last_id_header) if last_id_header else 0
    except ValueError:
        last_id = 0

    def generate():
        nonlocal last_id
        while True:
            conn = get_conn()
            try:
                rows = conn.execute("""
                    SELECT
                        id, event_type, data_json,
                        predicted_pitch_type, predicted_pitch_type_confidence,
                        predicted_inplay_hit_probability, predicted_inplay_out_probability,
                        prediction_status
                    FROM trackman_events
                    WHERE session_id = ? AND id > ?
                    ORDER BY id ASC
                    LIMIT 50
                """, (session_id, last_id)).fetchall()
            finally:
                conn.close()

            for row in rows:
                last_id = row["id"]
                # Shorten the event type to the final segment, e.g. "BallDataReceived"
                etype   = (row["event_type"] or "event").split(".")[-1]
                payload = {
                    "id":           row["id"],
                    "event_type":   row["event_type"],
                    "data":         json.loads(row["data_json"] or "{}"),
                    "predictions": {
                        "pitch_type":            row["predicted_pitch_type"],
                        "pitch_type_confidence": row["predicted_pitch_type_confidence"],
                        "inplay_hit_prob":       row["predicted_inplay_hit_probability"],
                        "inplay_out_prob":       row["predicted_inplay_out_probability"],
                        "status":                row["prediction_status"],
                    },
                }
                yield f"event: {etype}\nid: {last_id}\ndata: {json.dumps(payload)}\n\n"

            time.sleep(1)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",   # disable Nginx buffering if proxied
        },
    )


# ===========================================================================
# Global live stream  (all sessions, all event types)
# ===========================================================================

@trackman_bp.get("/api/trackman/stream")
def api_global_stream():
    """
    Global Server-Sent Events stream.  Delivers every stored event from all
    active sessions as it arrives, with ML predictions attached.

    Query params
    ------------
    venue       — optional; case-insensitive substring match on venue_name
                  e.g. ?venue=wellspan  matches "WellSpan Park"
    session_id  — optional; restrict to one session (same as the per-session
                  stream but discoverable without knowing the session ID first)
    kind        — optional; "pitch" or "hit" to filter ball events by kind
    last_id     — optional; resume from a known row id (alternative to the
                  Last-Event-ID header)

    SSE frame shape
    ---------------
        event: <PlayByPlaySession | BallDataReceived | PlayMetadataReceived | keepalive>
        id:    <row id>
        data:  {
                 "id":         <row id>,
                 "event_type": <full eventType string>,
                 "session_id": ...,
                 "play_id":    ...,
                 "venue_name": ...,
                 "field_name": ...,
                 "game_reference": ...,
                 "ball_kind":  "Pitch" | "Hit" | null,
                 "predictions": {
                   "pitch_type":            ...,
                   "pitch_type_confidence": ...,
                   "inplay_hit_prob":       ...,
                   "inplay_out_prob":       ...,
                   "status":               ...
                 },
                 "raw": <full stored JSON>
               }

    Reconnect / resume
    ------------------
    Browsers reconnect automatically using the last received SSE id.
    On reconnect, the stream picks up from that row id so no events are
    missed.  If starting fresh, all events from the last 60 seconds are
    replayed first so the client gets immediate context.
    """
    # Support both the standard Last-Event-ID header and a ?last_id= param
    header_last_id = request.headers.get("Last-Event-ID", "").strip()
    param_last_id  = request.args.get("last_id", "").strip()
    raw_last_id    = param_last_id or header_last_id
    try:
        last_id = int(raw_last_id) if raw_last_id else None
    except ValueError:
        last_id = None

    # Optional filters
    filter_venue   = request.args.get("venue",      "").strip() or None
    filter_session = request.args.get("session_id", "").strip() or None
    filter_kind    = (request.args.get("kind", "").strip().capitalize()) or None
    # normalize: "pitch" → "Pitch", "hit" → "Hit"

    def _build_where(last_id_val):
        parts  = ["te.id > ?"]
        params = [last_id_val]
        if filter_session:
            parts.append("te.session_id = ?")
            params.append(filter_session)
        if filter_venue:
            # LIKE with % on both sides → case-insensitive substring match
            parts.append("te.venue_name LIKE ?")
            params.append(f"%{filter_venue}%")
        return " AND ".join(parts), params

    def _seed_last_id():
        """
        On first connect with no Last-Event-ID, start from 60 seconds ago
        so the client gets a brief replay of recent context.
        On reconnect (Last-Event-ID present), resume exactly from that point.
        """
        if last_id is not None:
            return last_id
        conn = get_conn()
        try:
            cutoff = (datetime.utcnow() - timedelta(seconds=60)).isoformat()
            row = conn.execute(
                "SELECT COALESCE(MIN(id)-1, 0) as seed "
                "FROM trackman_events WHERE received_at >= ?",
                (cutoff,)
            ).fetchone()
            return row["seed"] if row else 0
        finally:
            conn.close()

    def _row_to_payload(row):
        raw  = json.loads(row["data_json"] or "{}")
        data = raw.get("data", {}) or {}
        ball = data.get("Ball", {}) or {}
        kind = ball.get("Kind") or data.get("Kind")
        return {
            "id":            row["id"],
            "event_type":    row["event_type"],
            "session_id":    row["session_id"],
            "play_id":       row["play_id"],
            "venue_name":    row["venue_name"],
            "field_name":    row["field_name"],
            "game_reference":row["game_reference"],
            "received_at":   row["received_at"],
            "ball_kind":     kind,
            "pitcher_name":  row["pitcher_name"],
            "batter_name":   row["batter_name"],
            "inning":        row["inning"],
            "top_bottom":    row["top_bottom"],
            "predictions": {
                "pitch_type":            row["predicted_pitch_type"],
                "pitch_type_confidence": row["predicted_pitch_type_confidence"],
                "inplay_hit_prob":       row["predicted_inplay_hit_probability"],
                "inplay_out_prob":       row["predicted_inplay_out_probability"],
                "status":                row["prediction_status"],
            },
            "raw": raw,
        }

    def generate():
        cursor      = _seed_last_id()
        last_hb     = time.time()          # heartbeat timer
        known_sids  = set()                # track sessions we've already announced

        while True:
            conn = get_conn()
            try:
                where, params = _build_where(cursor)
                rows = conn.execute(f"""
                    SELECT
                        te.id, te.event_type, te.data_json,
                        te.session_id, te.play_id,
                        te.venue_name, te.field_name, te.game_reference, te.received_at,
                        te.predicted_pitch_type, te.predicted_pitch_type_confidence,
                        te.predicted_inplay_hit_probability, te.predicted_inplay_out_probability,
                        te.prediction_status,
                        json_extract(pm.data_json, '$.data.Players.Pitcher.NameRef') AS pitcher_name,
                        json_extract(pm.data_json, '$.data.Players.Batter.NameRef')  AS batter_name,
                        json_extract(pm.data_json, '$.data.GameState.Inning')        AS inning,
                        json_extract(pm.data_json, '$.data.GameState.TopBottom')     AS top_bottom
                    FROM trackman_events te
                    LEFT JOIN (
                        SELECT play_id, session_id, MIN(id) AS min_id, data_json
                        FROM trackman_events
                        WHERE event_type = 'PlayMetadataReceived'
                        GROUP BY play_id, session_id
                    ) pm
                        ON  pm.play_id    = te.play_id
                        AND pm.session_id = te.session_id
                    WHERE {where}
                    ORDER BY te.id ASC
                    LIMIT 100
                """, params).fetchall()
            finally:
                conn.close()

            for row in rows:
                cursor = row["id"]
                etype  = (row["event_type"] or "event").split(".")[-1]
                data   = json.loads(row["data_json"] or "{}")
                ball   = (data.get("data", {}) or {}).get("Ball", {}) or {}
                kind   = ball.get("Kind") or (data.get("data", {}) or {}).get("Kind")

                # Apply kind filter if requested
                if filter_kind and kind != filter_kind:
                    continue

                # Announce newly-seen sessions with a special synthetic event
                sid = row["session_id"]
                if sid and sid not in known_sids:
                    known_sids.add(sid)
                    session_notice = json.dumps({
                        "session_id":    sid,
                        "venue_name":    row["venue_name"],
                        "field_name":    row["field_name"],
                        "game_reference":row["game_reference"],
                        "stream_url": f"/api/trackman/session/{sid}/stream",
                        "events_url": f"/api/trackman/session/{sid}/events",
                    })
                    yield f"event: session_started\nid: {cursor}\ndata: {session_notice}\n\n"

                payload = _row_to_payload(row)
                yield f"event: {etype}\nid: {cursor}\ndata: {json.dumps(payload)}\n\n"

            # Keepalive heartbeat every 15 s — prevents proxies / load balancers
            # from closing idle SSE connections
            now = time.time()
            if now - last_hb >= 15:
                last_hb = now
                yield f"event: keepalive\ndata: {json.dumps({'ts': datetime.utcnow().isoformat()})}\n\n"

            time.sleep(1)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ===========================================================================
# Play-level combined view
# ===========================================================================

@trackman_bp.get("/api/trackman/session/<session_id>/play/<play_id>")
def api_play_combined(session_id: str, play_id: str):
    """
    Reconstruct a single play by combining all stored events for that
    session_id + play_id.

    Returns:
        {
          "session_id": ...,
          "play_id":    ...,
          "metadata":   <PlayMetadataReceived event data | null>,
          "pitch":      <BallDataReceived Pitch data | null>,
          "hit":        <BallDataReceived Hit data | null>,
          "predictions": {
            "pitch_type":            ...,
            "pitch_type_confidence": ...,
            "inplay_hit_prob":       ...,
            "inplay_out_prob":       ...,
            "model_version":         ...,
            "pitch_status":          ...,
            "inplay_status":         ...,
          }
        }
    """
    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT
                id, event_type, data_json,
                predicted_pitch_type, predicted_pitch_type_confidence,
                predicted_inplay_hit_probability, predicted_inplay_out_probability,
                prediction_model_version, prediction_status
            FROM trackman_events
            WHERE session_id = ? AND play_id = ?
            ORDER BY id ASC
        """, (session_id, play_id)).fetchall()

        combined = {
            "session_id":  session_id,
            "play_id":     play_id,
            "metadata":    None,
            "pitch":       None,
            "hit":         None,
            "predictions": {},
        }

        for row in rows:
            etype = row["event_type"] or ""
            raw   = json.loads(row["data_json"] or "{}")
            data  = raw.get("data", {}) or {}
            ball  = data.get("Ball", {}) or {}
            kind  = ball.get("Kind") or data.get("Kind")

            if "PlayMetadata" in etype:
                combined["metadata"] = raw
            elif kind == "Pitch":
                combined["pitch"] = raw
                combined["predictions"].update({
                    "pitch_type":            row["predicted_pitch_type"],
                    "pitch_type_confidence": row["predicted_pitch_type_confidence"],
                    "model_version":         row["prediction_model_version"],
                    "pitch_status":          row["prediction_status"],
                })
            elif kind == "Hit":
                combined["hit"] = raw
                combined["predictions"].update({
                    "inplay_hit_prob": row["predicted_inplay_hit_probability"],
                    "inplay_out_prob": row["predicted_inplay_out_probability"],
                    "model_version":   row["prediction_model_version"],
                    "inplay_status":   row["prediction_status"],
                })

        return jsonify(combined)
    finally:
        conn.close()


# ===========================================================================
# ===========================================================================
# Historical events by venue
# ===========================================================================

@trackman_bp.get("/api/trackman/events")
def api_events_by_venue():
    """
    Return stored events for a venue or session (used by live.html on initial load).

    Query params:
      session_id — filter to one session (preferred; exact match)
      venue      — fallback; substring match on venue_name
      since_id   — optional; only return rows with id > since_id
      limit      — optional; default 8000, max 20000
    """
    session_id = request.args.get("session_id", "").strip() or None
    venue      = request.args.get("venue",      "").strip() or None
    since_id   = request.args.get("since_id", "0").strip()
    limit      = min(int(request.args.get("limit", 8000) or 8000), 20000)

    if not session_id and not venue:
        return jsonify({"error": "session_id or venue param required"}), 400

    try:
        since_id = int(since_id)
    except ValueError:
        since_id = 0

    # Build WHERE clause
    if session_id:
        where_clause = "te.session_id = ? AND te.id > ?"
        bind = [session_id, since_id]
    else:
        where_clause = "te.venue_name LIKE ? AND te.id > ?"
        bind = [f"%{venue}%", since_id]

    conn = get_conn()
    try:
        rows = conn.execute(f"""
            SELECT
                te.id, te.received_at, te.event_type, te.session_id, te.play_id,
                te.venue_name, te.field_name, te.game_reference,
                te.predicted_pitch_type, te.predicted_pitch_type_confidence,
                te.predicted_inplay_hit_probability, te.predicted_inplay_out_probability,
                te.prediction_status, te.data_json,
                json_extract(pm.data_json, '$.data.Players.Pitcher.NameRef')   AS pitcher_name,
                json_extract(pm.data_json, '$.data.Players.Batter.NameRef')    AS batter_name,
                json_extract(pm.data_json, '$.data.GameState.Inning')          AS inning,
                json_extract(pm.data_json, '$.data.GameState.TopBottom')       AS top_bottom
            FROM trackman_events te
            LEFT JOIN (
                SELECT play_id, session_id, MIN(id) AS min_id, data_json
                FROM trackman_events
                WHERE event_type = 'PlayMetadataReceived'
                GROUP BY play_id, session_id
            ) pm
                ON  pm.play_id    = te.play_id
                AND pm.session_id = te.session_id
            WHERE {where_clause}
            ORDER BY te.id ASC
            LIMIT ?
        """, bind + [limit]).fetchall()

        results = []
        for row in rows:
            raw  = json.loads(row["data_json"] or "{}")
            data = raw.get("data", {}) or {}
            ball = data.get("Ball", {}) or {}
            kind = ball.get("Kind") or data.get("Kind")
            results.append({
                "id":            row["id"],
                "received_at":   row["received_at"],
                "event_type":    row["event_type"],
                "session_id":    row["session_id"],
                "play_id":       row["play_id"],
                "venue_name":    row["venue_name"],
                "field_name":    row["field_name"],
                "game_reference":row["game_reference"],
                "ball_kind":     kind,
                "pitcher_name":  row["pitcher_name"],
                "batter_name":   row["batter_name"],
                "inning":        row["inning"],
                "top_bottom":    row["top_bottom"],
                "predictions": {
                    "pitch_type":            row["predicted_pitch_type"],
                    "pitch_type_confidence": row["predicted_pitch_type_confidence"],
                    "inplay_hit_prob":       row["predicted_inplay_hit_probability"],
                    "inplay_out_prob":       row["predicted_inplay_out_probability"],
                    "status":                row["prediction_status"],
                },
                "raw": raw,
            })

        return jsonify({"events": results, "count": len(results)})
    finally:
        conn.close()


# ===========================================================================
# Testing / inspection endpoints
# ===========================================================================

@trackman_bp.get("/api/trackman/test/recent-pitches")
def api_test_recent_pitches():
    """
    Return up to 20 of the most recent stored Pitch events with key metrics
    and prediction results.  Useful for verifying model inference against
    real stored data.
    """
    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT
                id, received_at, session_id, play_id, event_type,
                venue_name, field_name, game_reference,
                predicted_pitch_type, predicted_pitch_type_confidence,
                prediction_model_version, prediction_status,
                data_json
            FROM trackman_events
            WHERE event_type LIKE '%BallData%'
            ORDER BY id DESC
            LIMIT 200
        """).fetchall()

        results = []
        for row in rows:
            d   = dict(row)
            raw = json.loads(d.pop("data_json", "{}"))
            data = raw.get("data", {}) or {}
            ball = data.get("Ball", {}) or {}
            kind = ball.get("Kind") or data.get("Kind")
            if kind != "Pitch":
                continue
            release = ball.get("Release", {}) or {}
            d["ball_kind"]  = "Pitch"
            d["rel_speed"]  = release.get("Speed")
            d["spin_rate"]  = ball.get("SpinRate")
            d["plate_loc_height"] = (ball.get("Plate", {}) or {}).get("Height")
            d["plate_loc_side"]   = (ball.get("Plate", {}) or {}).get("Side")
            results.append(d)
            if len(results) >= 20:
                break

        return jsonify(results)
    finally:
        conn.close()


@trackman_bp.get("/api/trackman/test/recent-inplay")
def api_test_recent_inplay():
    """
    Return up to 20 of the most recent stored Hit (in-play) events with key
    metrics and in-play prediction results.
    """
    conn = get_conn()
    try:
        rows = conn.execute("""
            SELECT
                id, received_at, session_id, play_id, event_type,
                venue_name, field_name, game_reference,
                predicted_inplay_hit_probability, predicted_inplay_out_probability,
                prediction_model_version, prediction_status,
                data_json
            FROM trackman_events
            WHERE event_type LIKE '%BallData%'
            ORDER BY id DESC
            LIMIT 200
        """).fetchall()

        results = []
        for row in rows:
            d    = dict(row)
            raw  = json.loads(d.pop("data_json", "{}"))
            data = raw.get("data", {}) or {}
            ball = data.get("Ball", {}) or {}
            kind = ball.get("Kind") or data.get("Kind")
            if kind != "Hit":
                continue
            hit    = ball.get("Hit", {}) or {}
            launch = hit.get("Launch", {}) or {}
            landing= hit.get("LandingFlat", {}) or {}
            d["ball_kind"]    = "Hit"
            d["exit_speed"]   = launch.get("Speed")
            d["launch_angle"] = launch.get("VerticalAngle")
            d["distance"]     = landing.get("Distance")
            results.append(d)
            if len(results) >= 20:
                break

        return jsonify(results)
    finally:
        conn.close()


# ===========================================================================
# Admin / utility
# ===========================================================================

@trackman_bp.post("/api/trackman/admin/backfill")
def api_admin_backfill():
    """
    Trigger backfill routines on demand (runs synchronously — may be slow
    for large DBs; move to a background thread for production use).
    """
    from .backfill import run_all_backfills
    try:
        run_all_backfills()
        return jsonify({"status": "ok"})
    except Exception as exc:
        logger.exception("Backfill error")
        return jsonify({"status": "error", "detail": str(exc)}), 500


@trackman_bp.post("/api/trackman/admin/reload-models")
def api_admin_reload_models():
    """Hot-reload models from disk without restarting the app."""
    from .models import reload_models
    try:
        reload_models()
        return jsonify({"status": "ok"})
    except Exception as exc:
        logger.exception("Model reload error")
        return jsonify({"status": "error", "detail": str(exc)}), 500


# ===========================================================================
# Mock event injection  (development / testing)
# ===========================================================================
import random as _random
import uuid   as _uuid_mod
from datetime import datetime as _dt

# Realistic stat ranges per pitch type (for a RHP; all distances in feet/inches)
_PITCH_PROFILES = {
    "Four-Seam": dict(
        speed=(88,97), spin=(2100,2600), spin_axis=(195,225),
        ivb=(10,18),  hb=(-14,-4),  vaa=(-6.5,-4.5), haa=(-2,2),
        plh=(1.8,3.6), pls=(-0.65,0.65), ext=(5.5,7.0),
    ),
    "Sinker": dict(
        speed=(86,94), spin=(1900,2300), spin_axis=(215,250),
        ivb=(2,9),    hb=(-18,-8),  vaa=(-7.5,-5.5), haa=(-3,0),
        plh=(1.4,2.8), pls=(-0.55,0.55), ext=(5.5,6.8),
    ),
    "Slider": dict(
        speed=(82,89), spin=(2200,2800), spin_axis=(80,130),
        ivb=(-8,2),   hb=(2,14),    vaa=(-4,-1),     haa=(0.5,4),
        plh=(1.2,2.5), pls=(-0.3,0.9),  ext=(5.0,6.5),
    ),
    "Curveball": dict(
        speed=(73,82), spin=(2400,3200), spin_axis=(40,75),
        ivb=(-16,-5), hb=(3,16),    vaa=(-1,3),      haa=(0,4),
        plh=(1.0,2.8), pls=(-0.2,0.8),  ext=(4.5,6.0),
    ),
    "Changeup": dict(
        speed=(80,87), spin=(1500,1900), spin_axis=(185,220),
        ivb=(5,13),   hb=(-16,-6),  vaa=(-7,-5),     haa=(-2,2),
        plh=(1.3,2.7), pls=(-0.5,0.7),  ext=(5.0,6.5),
    ),
    "Cutter": dict(
        speed=(84,91), spin=(2200,2600), spin_axis=(150,185),
        ivb=(3,9),    hb=(-2,7),    vaa=(-5.5,-3.5), haa=(-1,3),
        plh=(1.8,3.2), pls=(-0.5,0.7),  ext=(5.2,6.5),
    ),
}


def _r(lo, hi):
    return round(_random.uniform(lo, hi), 2)


def _make_session_evt(session_id, venue, field, home, away, game_ref=None):
    return {
        "id":        str(_uuid_mod.uuid4()),
        "eventType": "TrackMan.PlayByPlaySession",
        "subject":   f"mock/session/{session_id}",
        "eventTime": _dt.utcnow().isoformat() + "Z",
        "data": {
            "SessionId":      session_id,
            "GameReference":  game_ref or f"MOCK-{session_id[:8].upper()}",
            "SessionState":   "Started",
            "Location": {
                "Venue": {"Name": venue},
                "Field": {"Name": field, "ShortName": field[:2].upper()},
            },
            "HomeTeam": {"Id": "1", "Name": home},
            "AwayTeam": {"Id": "2", "Name": away},
        },
    }


def _make_pitch_evt(session_id, play_id, body, seq=1):
    pt = body.get("pitch_type") or _random.choice(list(_PITCH_PROFILES.keys()))
    p  = _PITCH_PROFILES.get(pt, _PITCH_PROFILES["Four-Seam"])

    speed = body.get("speed")              or _r(*p["speed"])
    spin  = body.get("spin_rate")          or _r(*p["spin"])
    axis  = body.get("spin_axis")          or _r(*p["spin_axis"])
    ivb   = body.get("induced_vert_break") or _r(*p["ivb"])
    hb    = body.get("horz_break")         or _r(*p["hb"])
    vaa   = body.get("vert_appr_angle")    or _r(*p["vaa"])
    haa   = body.get("horz_appr_angle")    or _r(*p["haa"])
    plh   = body.get("plate_loc_height")   or _r(*p["plh"])
    pls   = body.get("plate_loc_side")     or _r(*p["pls"])
    ext   = body.get("extension")          or _r(*p["ext"])
    relH  = _r(5.2, 6.2)
    relS  = _r(-2.5, -1.0)

    return {
        "id":        str(_uuid_mod.uuid4()),
        "eventType": "TrackMan.BallDataReceived",
        "subject":   f"mock/ball/{play_id}/pitch",
        "eventTime": _dt.utcnow().isoformat() + "Z",
        "data": {
            "SessionId": session_id,
            "PlayId":    play_id,
            "Time":      _dt.utcnow().isoformat() + "Z",
            "TaggerBehavior": {"SequenceNumber": seq},
            "Ball": {
                "Kind":         "Pitch",
                "SpinRate":     round(spin),
                "SpinAxis":     round(axis),
                "VertApprAngle": vaa,
                "HorzApprAngle": haa,
                "ZoneSpeed":    round(speed - _r(1.5, 3.0), 1),
                "Release": {
                    "Speed": speed, "Height": relH,
                    "Side":  relS,  "Extension": ext,
                },
                "Movement": {
                    "InducedVertical": ivb,
                    "Horizontal":      hb,
                    "Vertical":        round(ivb + _r(8, 14), 2),
                },
                "Plate": {"Height": plh, "Side": pls},
            },
            "Pitcher": {"Throws": body.get("pitcher_throws", "Right")},
            "Batter":  {"Side":   body.get("batter_side",    "Right")},
            "Count": {
                "Balls":   body.get("balls",   _random.randint(0, 3)),
                "Strikes": body.get("strikes", _random.randint(0, 2)),
            },
            "_mock": True, "_pitch_type_label": pt,
        },
    }


def _make_hit_evt(session_id, play_id, body, seq=2):
    exit_speed   = body.get("exit_speed")    or _r(68, 112)
    launch_angle = body.get("launch_angle")  or _r(5, 35)
    bearing      = body.get("bearing")       or _r(-40, 40)
    distance     = body.get("distance") or round(
        max(20, exit_speed * 4.2 * (1 - abs(launch_angle - 22) / 45))
    )
    hang_time    = body.get("hang_time") or round(_r(2.8, 6.2), 1)

    return {
        "id":        str(_uuid_mod.uuid4()),
        "eventType": "TrackMan.BallDataReceived",
        "subject":   f"mock/ball/{play_id}/hit",
        "eventTime": _dt.utcnow().isoformat() + "Z",
        "data": {
            "SessionId": session_id,
            "PlayId":    play_id,
            "Time":      _dt.utcnow().isoformat() + "Z",
            "TaggerBehavior": {"SequenceNumber": seq},
            "Ball": {
                "Kind": "Hit",
                "Hit": {
                    "Launch": {
                        "Speed":           exit_speed,
                        "VerticalAngle":   launch_angle,
                        "HorizontalAngle": bearing,
                        "SpinRate":        round(_r(1800, 3200)),
                    },
                    "LandingFlat": {
                        "Distance": distance,
                        "Bearing":  bearing,
                        "Time":     hang_time,
                    },
                },
            },
            "_mock": True,
        },
    }


@trackman_bp.post("/api/trackman/mock")
def api_mock_event():
    """
    Inject fake TrackMan events to test the SSE pipeline end-to-end.

    Body (all optional):
      kind         "pitch" | "hit" | "play" | "session"  (default "pitch")
                   "play" = session (if none) + pitch + hit, same play_id
      venue        venue name string
      home_team / away_team
      session_id   pin to a specific session (auto-found or created if omitted)
      play_id      pin play (auto-generated if omitted)
      pitch_type   "Four-Seam" | "Sinker" | "Slider" | "Curveball" | "Changeup" | "Cutter"
      speed / spin_rate / plate_loc_height / plate_loc_side / ...  (override any pitch stat)
      exit_speed / launch_angle / bearing / distance               (override any hit stat)
    """
    body     = request.get_json(silent=True) or {}
    kind     = body.get("kind",      "pitch").lower()
    venue    = body.get("venue",     "WellSpan Park")
    field    = body.get("field",     "Main Field")
    home     = body.get("home_team", "York Revolution")
    away     = body.get("away_team", "Lancaster Stormers")
    game_ref = body.get("game_ref")

    # Reuse an existing open session for this venue, or create one
    session_id = body.get("session_id")
    if not session_id:
        conn = get_conn()
        try:
            row = conn.execute("""
                SELECT session_id FROM trackman_sessions
                WHERE venue_name LIKE ? AND session_ended_utc IS NULL
                ORDER BY last_event_time DESC LIMIT 1
            """, (f"%{venue}%",)).fetchone()
            if row:
                session_id = row["session_id"]
        finally:
            conn.close()

    play_id   = body.get("play_id") or str(_uuid_mod.uuid4())
    saved_ids = []

    if not session_id or kind == "session":
        session_id = body.get("session_id") or str(_uuid_mod.uuid4())
        evt = _make_session_evt(session_id, venue, field, home, away, game_ref)
        save_trackman_event(evt)
        saved_ids.append(evt["id"])

    if kind in ("pitch", "play"):
        evt = _make_pitch_evt(session_id, play_id, body, seq=1)
        save_trackman_event(evt)
        saved_ids.append(evt["id"])

    if kind in ("hit", "play"):
        evt = _make_hit_evt(session_id, play_id, body, seq=2)
        save_trackman_event(evt)
        saved_ids.append(evt["id"])

    return jsonify({
        "status":       "ok",
        "session_id":   session_id,
        "play_id":      play_id,
        "kind":         kind,
        "events_saved": len(saved_ids),
    })


# ---------------------------------------------------------------------------
# Daily Records  (today in EDT = UTC-4)
# ---------------------------------------------------------------------------

@trackman_bp.get("/api/trackman/daily_records")
def api_daily_records():
    """
    Today's top 10 pitch speeds, exit velocities, and distances from tm.db.
    Times are converted from UTC to EDT (UTC-4) to determine "today".

    Returns:
      {
        "date_edt": "2026-04-17",
        "pitch_speed": [ {speed, pitcher, batter, session_id, venue, event_time}, ...],
        "exit_velocity": [...],
        "distance": [...]
      }
    """
    conn = get_conn()
    try:
        today_edt = conn.execute(
            "SELECT DATE(datetime('now', '-4 hours')) AS d"
        ).fetchone()["d"]

        # Subquery: enrich BallDataReceived events with pitcher/batter from
        # the nearest PlayMetadataReceived event for the same play.
        pm_sub = """
            SELECT play_id, session_id,
                   json_extract(data_json, '$.data.Players.Pitcher.NameRef') AS pitcher,
                   json_extract(data_json, '$.data.Players.Batter.NameRef')  AS batter
            FROM trackman_events
            WHERE event_type = 'PlayMetadataReceived'
        """

        def fetch_top(extra_select, extra_where, order_expr, label):
            # GROUP BY play_id to deduplicate — TrackMan sends multiple
            # BallDataReceived events per play; take the best reading each.
            sql = f"""
                SELECT
                    MAX(CAST(({extra_select}) AS REAL)) AS val,
                    COALESCE(MAX(pm.pitcher), '') AS pitcher,
                    COALESCE(MAX(pm.batter),  '') AS batter,
                    te.session_id,
                    COALESCE(MAX(te.venue_name), '') AS venue,
                    MAX(te.event_time) AS event_time
                FROM trackman_events te
                LEFT JOIN ({pm_sub}) pm
                    ON pm.play_id    = te.play_id
                    AND pm.session_id = te.session_id
                WHERE te.event_type = 'BallDataReceived'
                  AND DATE(datetime(te.received_at, '-4 hours')) = ?
                  AND ({extra_where}) IS NOT NULL
                  AND CAST(({extra_where}) AS REAL) > 0
                GROUP BY te.play_id, te.session_id
                ORDER BY val DESC
                LIMIT 10
            """
            rows = conn.execute(sql, (today_edt,)).fetchall()
            return [dict(r) for r in rows]

        pitch_expr = "json_extract(te.data_json, '$.data.Pitch.Release.Speed')"
        ev_expr    = "json_extract(te.data_json, '$.data.Hit.Launch.Speed')"
        dist_expr  = "json_extract(te.data_json, '$.data.Hit.LandingFlat.Distance')"

        return jsonify({
            "date_edt":      today_edt,
            "pitch_speed":   fetch_top(pitch_expr, pitch_expr, pitch_expr, "pitch_speed"),
            "exit_velocity": fetch_top(ev_expr,    ev_expr,    ev_expr,    "exit_velocity"),
            "distance":      fetch_top(dist_expr,  dist_expr,  dist_expr,  "distance"),
        })
    finally:
        conn.close()
