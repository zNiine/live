"""
trackman/feature_extraction.py

Maps raw TrackMan webhook event data payloads into the exact feature vectors
that the trained ML models expect.

Feature names here MUST match the column names used during offline training
(see ml/train_pitch_type.py and ml/train_inplay.py).
"""

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pitch-type model features
# ---------------------------------------------------------------------------
# These names map directly to pitch.db columns used in training.
# Order matters — must match the feature list saved in models/pitch_type_meta.json.
PITCH_NUMERIC_FEATURES = [
    "RelSpeed",
    "EffectiveVelo",      # may be absent in live webhook; imputed if missing
    "SpinRate",
    "InducedVertBreak",
    "HorzBreak",
    "VertApprAngle",
    "HorzApprAngle",
    "PlateLocHeight",
    "PlateLocSide",
    "Balls",
    "Strikes",
    "Outs",
]

PITCH_CATEGORICAL_FEATURES = [
    "PitcherThrows",
    "BatterSide",
]

PITCH_ALL_FEATURES = PITCH_NUMERIC_FEATURES + PITCH_CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# In-play model features
# ---------------------------------------------------------------------------
INPLAY_NUMERIC_FEATURES = [
    "ExitSpeed",
    "Angle",      # launch angle; mapped from Hit.Launch.VerticalAngle
    "Distance",
]

INPLAY_ALL_FEATURES = INPLAY_NUMERIC_FEATURES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sf(v):
    """Safe float conversion; returns None if not convertible."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _si(v):
    """Safe int conversion; returns None if not convertible."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Pitch feature extraction
# ---------------------------------------------------------------------------

def extract_pitch_features(event_data: dict) -> dict:
    """
    Map a BallDataReceived webhook event's ``data`` dict (Kind == "Pitch")
    into the feature dict expected by the pitch-type model.

    Actual webhook shape:
        event_data = {
            "Kind": "Pitch",
            "Pitch": {
                "Release":  { "Speed", "SpinRate", "Extension",
                              "VerticalAngle", "HorizontalAngle", ... },
                "Location": { "Height", "Side", ... },   # plate location
                "Movement": { "InducedVertical", "Horizontal", ... },
            },
            "Count":   { "Balls", "Strikes", "Outs" },
            "Pitcher": { "Throws", ... },
            "Batter":  { "Side", ... },
        }

    Returns a dict keyed by PITCH_ALL_FEATURES.
    Missing values are None (the model pipeline handles imputation).
    """
    pitch    = event_data.get("Pitch", {}) or {}
    release  = pitch.get("Release",  {}) or {}
    movement = pitch.get("Movement", {}) or {}
    nineP    = pitch.get("NineP",    {}) or {}   # v2.1+ nine-parameter trajectory
    location = pitch.get("Location", {}) or {}   # plate location

    pitcher  = event_data.get("Pitcher", {}) or {}
    batter   = event_data.get("Batter",  {}) or {}
    count    = event_data.get("Count",   {}) or {}

    # Movement values: prefer Movement block (v1.x), fall back to NineP (v2.1+)
    # NineP.Pfxz = induced vertical break (inches), NineP.Pfxx = horizontal break (inches)
    ivb = (movement.get("InducedVertical")
           or movement.get("InducedVertBreak")
           or nineP.get("Pfxz"))
    hb  = (movement.get("Horizontal")
           or movement.get("HorzBreak")
           or nineP.get("Pfxx"))

    return {
        # ---- numeric pitch metrics ----------------------------------------
        "RelSpeed":         _sf(release.get("Speed")),
        "EffectiveVelo":    None,   # not present in live webhooks; imputed
        "SpinRate":         _sf(release.get("SpinRate")),
        "InducedVertBreak": _sf(ivb),
        "HorzBreak":        _sf(hb),
        "VertApprAngle":    _sf(release.get("VerticalAngle")),
        "HorzApprAngle":    _sf(release.get("HorizontalAngle")),
        "PlateLocHeight":   _sf(location.get("Height")),
        "PlateLocSide":     _sf(location.get("Side")),
        # ---- count context --------------------------------------------------
        "Balls":    _si(count.get("Balls")),
        "Strikes":  _si(count.get("Strikes")),
        "Outs":     _si(count.get("Outs") or event_data.get("Outs")),
        # ---- categorical context --------------------------------------------
        "PitcherThrows": pitcher.get("Throws") or pitcher.get("Hand"),
        "BatterSide":    batter.get("Side")    or batter.get("BatSide"),
    }


# ---------------------------------------------------------------------------
# In-play feature extraction
# ---------------------------------------------------------------------------

def extract_inplay_features(event_data: dict) -> dict:
    """
    Map a BallDataReceived webhook event's ``data`` dict (Kind == "Hit")
    into the feature dict expected by the in-play model.

    Actual webhook shape:
        event_data = {
            "Kind": "Hit",
            "Hit": {
                "Launch":      { "Speed", "VerticalAngle", "HorizontalAngle" },
                "LandingFlat": { "Distance", "Bearing", ... },
            },
        }

    Returns a dict keyed by INPLAY_ALL_FEATURES.
    Missing values are None.
    """
    hit_obj = event_data.get("Hit", {}) or {}
    launch  = hit_obj.get("Launch",      {}) or {}
    landing = hit_obj.get("LandingFlat", {}) or {}

    return {
        "ExitSpeed": _sf(launch.get("Speed")),
        # Webhook uses VerticalAngle; training DB uses Angle — same physical value
        "Angle":     _sf(launch.get("VerticalAngle")),
        "Distance":  _sf(landing.get("Distance")),
    }
