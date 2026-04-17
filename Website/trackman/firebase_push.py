"""
trackman/firebase_push.py

Pushes TrackMan pitch/hit events to Firebase Realtime Database.

Venue routing:
  York (PA)         → revs.json  → revs-2c987-default-rtdb
  High Point (NC)   → hp.json    → high-point-b1fe4-default-rtdb

Push is non-blocking: events are queued and sent by a background thread
so the webhook endpoint is never delayed by a Firebase network call.
"""

import json
import logging
import os
import queue
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# ── Venue keyword → (app_name, project_id) ──────────────────────────────────
_VENUE_ROUTES = [
    ("york",        "revs", "revs-2c987"),
    ("high point",  "hp",   "high-point-b1fe4"),
    ("highpoint",   "hp",   "high-point-b1fe4"),
    ("high_point",  "hp",   "high-point-b1fe4"),
]

# Initialized firebase_admin App objects keyed by app_name
_apps: dict = {}
_push_queue: queue.Queue = queue.Queue(maxsize=1000)
_worker_started = False
_lock = threading.Lock()


def _cred_path(name: str) -> str:
    """Absolute path to <name>.json next to the project root."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, f"{name}.json")


def _init_app(app_name: str, project_id: str) -> bool:
    """Initialize a Firebase app if not already done. Returns True on success."""
    if app_name in _apps:
        return True
    try:
        import firebase_admin
        from firebase_admin import credentials

        path = _cred_path(app_name)
        if not os.path.exists(path):
            logger.warning("Firebase cred not found: %s", path)
            return False

        cred    = credentials.Certificate(path)
        db_url  = f"https://{project_id}-default-rtdb.firebaseio.com/"
        app     = firebase_admin.initialize_app(cred, {"databaseURL": db_url}, name=app_name)
        _apps[app_name] = app
        logger.info("Firebase app '%s' initialized → %s", app_name, db_url)
        return True
    except Exception as exc:
        logger.error("Firebase init failed ('%s'): %s", app_name, exc)
        return False


def _route(venue_name: str) -> Optional[tuple]:
    """Return (app_name, project_id) for a venue, or None if not mapped."""
    if not venue_name:
        return None
    v = venue_name.lower()
    for keyword, app_name, project_id in _VENUE_ROUTES:
        if keyword in v:
            return app_name, project_id
    return None


def _worker():
    """Background daemon thread — drains the push queue."""
    while True:
        try:
            item = _push_queue.get(timeout=10)
        except queue.Empty:
            continue
        try:
            _do_push(item)
        except Exception as exc:
            logger.error("Firebase worker unhandled error: %s", exc)


def _do_push(item: dict):
    from firebase_admin import db as fdb
    app  = _apps.get(item["app_name"])
    if app is None:
        return
    fdb.reference("trackman/pitches", app=app).push(item["payload"])
    logger.debug("Firebase push OK → %s (kind=%s)", item["app_name"], item["payload"].get("kind"))


def _ensure_worker():
    global _worker_started
    with _lock:
        if not _worker_started:
            t = threading.Thread(target=_worker, daemon=True, name="fb-push")
            t.start()
            _worker_started = True


# ── Public API ───────────────────────────────────────────────────────────────

def push_event(venue_name: str, evt: dict, predictions: dict) -> None:
    """
    Queue a TrackMan event for Firebase push.  Returns immediately.

    venue_name  – e.g. "York (PA)" or "High Point (NC)"
    evt         – full EventGrid event dict (as stored in trackman_events)
    predictions – {pitch_type, confidence, hit_probability, out_probability, model_version}
    """
    route = _route(venue_name)
    if route is None:
        return  # venue not mapped

    app_name, project_id = route

    # Lazy-init on first event for this venue
    if app_name not in _apps:
        if not _init_app(app_name, project_id):
            return

    data = evt.get("data", {}) or {}
    ball = data.get("Ball", {}) or {}
    kind = ball.get("Kind") or data.get("Kind")

    # Build the payload pushed to Firebase
    payload = {
        "EventId":   evt.get("id"),
        "EventTime": evt.get("eventTime"),
        "SessionId": data.get("SessionId"),
        "PlayId":    data.get("PlayId"),
        "Venue":     venue_name,
        "Kind":      kind,
        # Core ball data — nested PascalCase to match test.html expectations
        "Pitch": _extract_pitch(data) if kind == "Pitch" else None,
        "Hit":   _extract_hit(data)   if kind == "Hit"   else None,
        # ML predictions
        "Predictions": _build_predictions(kind, predictions),
    }

    _ensure_worker()
    try:
        _push_queue.put_nowait({"app_name": app_name, "payload": payload})
    except queue.Full:
        logger.warning("Firebase push queue full — dropping event")


def _extract_pitch(data: dict) -> dict:
    """Pull pitch fields in PascalCase nested format matching test.html expectations."""
    pitch    = data.get("Pitch", {}) or {}
    release  = pitch.get("Release", {}) or {}
    movement = pitch.get("Movement", {}) or {}
    nineP    = pitch.get("NineP", {}) or {}
    loc      = pitch.get("Location", {}) or {}
    tagger   = data.get("TaggerBehavior", {}) or {}
    return {
        "Speed":      release.get("Speed"),
        "SpinRate":   release.get("SpinRate"),
        "SpinAxis":   movement.get("SpinAxis"),
        "Tilt":       movement.get("Tilt"),
        "Extension":  release.get("Extension"),
        "Vaa":        release.get("VerticalAngle"),
        "Haa":        release.get("HorizontalAngle"),
        "InducedVertBreak": (
            movement.get("InducedVertical")
            or movement.get("InducedVertBreak")
            or nineP.get("Pfxz")
        ),
        "HorzBreak": (
            movement.get("Horizontal")
            or movement.get("HorzBreak")
            or nineP.get("Pfxx")
        ),
        # Location sub-object used by drawStrikeZone(card, loc.Y, loc.Z)
        "Location": {
            "Y": loc.get("Height"),
            "Z": loc.get("Side"),
        },
        "Release": {
            "Height": release.get("Height"),
            "Side":   release.get("Side"),
        },
        "SequenceNumber": tagger.get("SequenceNumber"),
    }


def _extract_hit(data: dict) -> dict:
    """Pull hit fields in PascalCase nested format matching test.html expectations."""
    hit     = data.get("Hit", {}) or {}
    launch  = hit.get("Launch", {}) or {}
    landing = hit.get("LandingFlat", {}) or {}
    return {
        "Speed":    launch.get("Speed"),        # exit velocity
        "Angle":    launch.get("VerticalAngle"), # launch angle
        "Distance": landing.get("Distance"),
        "Bearing":  landing.get("Bearing"),
        "HangTime": landing.get("Time"),
        "SpinRate": launch.get("SpinRate"),
        "SpinAxis": launch.get("SpinAxis"),
        # Launch sub-object used by drawSprayChart(card, dir, hit.Distance)
        "Launch": {
            "HorizontalAngle": launch.get("HorizontalAngle"),
        },
    }


def _build_predictions(kind: str, predictions: dict) -> dict:
    """Build PascalCase predictions block for the Firebase payload."""
    out = {}
    if predictions.get("model_version"):
        out["ModelVersion"] = predictions["model_version"]
    if kind == "Pitch":
        if predictions.get("pitch_type"):
            out["PitchType"]   = predictions["pitch_type"]
        if predictions.get("confidence") is not None:
            out["Confidence"]  = predictions["confidence"]
    elif kind == "Hit":
        if predictions.get("hit_probability") is not None:
            out["HitProbability"] = predictions["hit_probability"]
        if predictions.get("out_probability") is not None:
            out["OutProbability"] = predictions["out_probability"]
    return out
