"""
trackman/models.py

Loads pitch-type and in-play models from disk and exposes inference functions.

If a model file is absent (not yet trained) or fails to load, every inference
call returns a graceful dict with prediction_status explaining why rather than
raising an exception.  This keeps the webhook handler fast and safe.

Models are stored under models/ at the project root:
    models/pitch_type_model.pkl
    models/pitch_type_meta.json
    models/inplay_model.pkl
    models/inplay_meta.json
"""

import json
import logging
import os
import pickle

logger = logging.getLogger(__name__)

# Project root is one directory above this file
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

# ---------------------------------------------------------------------------
# Module-level state (loaded once at startup)
# ---------------------------------------------------------------------------
_pitch_model         = None
_pitch_feature_list  = None   # ordered list of feature names (matches training)
_pitch_label_map     = None   # int index -> pitch-type string
_pitch_model_version = None

_inplay_model         = None
_inplay_feature_list  = None
_inplay_model_version = None


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_models(model_dir: str = None) -> None:
    """
    Load both models from disk.  Safe to call even if the files don't exist yet
    (pre-training).  Logs info/warning but never raises.
    """
    global _pitch_model, _pitch_feature_list, _pitch_label_map, _pitch_model_version
    global _inplay_model, _inplay_feature_list, _inplay_model_version

    d = model_dir or MODEL_DIR
    os.makedirs(d, exist_ok=True)

    # ---- pitch type model --------------------------------------------------
    pitch_pkl  = os.path.join(d, "pitch_type_model.pkl")
    pitch_meta = os.path.join(d, "pitch_type_meta.json")

    if os.path.exists(pitch_pkl) and os.path.exists(pitch_meta):
        try:
            with open(pitch_pkl, "rb") as f:
                _pitch_model = pickle.load(f)
            with open(pitch_meta) as f:
                meta = json.load(f)
            _pitch_feature_list  = meta["features"]
            _pitch_label_map     = {int(k): v for k, v in meta["label_map"].items()}
            _pitch_model_version = meta.get("version", "unknown")
            logger.info(
                "Pitch-type model loaded — version=%s, %d features, %d classes",
                _pitch_model_version, len(_pitch_feature_list), len(_pitch_label_map),
            )
        except Exception as exc:
            logger.warning("Failed to load pitch-type model: %s", exc)
            _pitch_model = None
    else:
        logger.info(
            "Pitch-type model not found at %s — "
            "run ml/train_pitch_type.py to train it.", pitch_pkl
        )

    # ---- in-play model -----------------------------------------------------
    inplay_pkl  = os.path.join(d, "inplay_model.pkl")
    inplay_meta = os.path.join(d, "inplay_meta.json")

    if os.path.exists(inplay_pkl) and os.path.exists(inplay_meta):
        try:
            with open(inplay_pkl, "rb") as f:
                _inplay_model = pickle.load(f)
            with open(inplay_meta) as f:
                meta = json.load(f)
            _inplay_feature_list  = meta["features"]
            _inplay_model_version = meta.get("version", "unknown")
            logger.info(
                "In-play model loaded — version=%s, %d features",
                _inplay_model_version, len(_inplay_feature_list),
            )
        except Exception as exc:
            logger.warning("Failed to load in-play model: %s", exc)
            _inplay_model = None
    else:
        logger.info(
            "In-play model not found at %s — "
            "run ml/train_inplay.py to train it.", inplay_pkl
        )


def reload_models(model_dir: str = None) -> None:
    """Hot-reload models without restarting the app."""
    global _pitch_model, _pitch_feature_list, _pitch_label_map, _pitch_model_version
    global _inplay_model, _inplay_feature_list, _inplay_model_version
    _pitch_model = _inplay_model = None
    load_models(model_dir)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_pitch_inference(event_data: dict) -> dict:
    """
    Run pitch-type multiclass classification on a webhook ball event.

    ``event_data`` is the ``data`` dict from the EventGrid event
    (i.e. ``evt["data"]``).

    Returns:
        {
          "predicted_pitch_type": str | None,
          "confidence":           float | None,
          "model_version":        str | None,
          "status":               str,
        }
    """
    if _pitch_model is None:
        return {"status": "model_not_loaded"}

    try:
        import numpy as np
        import pandas as pd
        from .feature_extraction import extract_pitch_features

        raw = extract_pitch_features(event_data)
        vec = {f: raw.get(f) for f in _pitch_feature_list}

        # Require at least a few non-null numeric features
        numeric_present = sum(
            1 for f, v in vec.items()
            if v is not None and isinstance(v, (int, float))
        )
        if numeric_present < 3:
            return {
                "status": f"insufficient_features (only {numeric_present} numeric present)"
            }

        # Build a single-row DataFrame — ColumnTransformer requires column names
        X = pd.DataFrame([vec])
        probs     = _pitch_model.predict_proba(X)[0]
        top_idx   = int(np.argmax(probs))
        label     = _pitch_label_map.get(top_idx, str(top_idx))
        confidence = float(probs[top_idx])

        return {
            "predicted_pitch_type": label,
            "confidence":           round(confidence, 4),
            "model_version":        _pitch_model_version,
            "status":               "ok",
        }
    except Exception as exc:
        logger.warning("Pitch inference error: %s", exc)
        return {"status": f"error: {exc}"}


def run_inplay_inference(event_data: dict) -> dict:
    """
    Run in-play hit/out binary classification on a webhook ball event.

    Returns:
        {
          "hit_probability": float | None,
          "out_probability": float | None,
          "model_version":   str | None,
          "status":          str,
        }
    """
    if _inplay_model is None:
        return {"status": "model_not_loaded"}

    try:
        import numpy as np
        import pandas as pd
        from .feature_extraction import extract_inplay_features

        raw = extract_inplay_features(event_data)
        vec = {f: raw.get(f) for f in _inplay_feature_list}

        numeric_present = sum(1 for v in vec.values() if v is not None)
        if numeric_present < 1:
            return {
                "status": f"insufficient_features (only {numeric_present} present)"
            }

        # Build a single-row DataFrame — ColumnTransformer requires column names
        X = pd.DataFrame([vec])
        probs = _inplay_model.predict_proba(X)[0]
        # class 0 = out, class 1 = hit  (set during training)
        out_prob = float(probs[0])
        hit_prob = float(probs[1])

        return {
            "hit_probability": round(hit_prob, 4),
            "out_probability": round(out_prob, 4),
            "model_version":   _inplay_model_version,
            "status":          "ok",
        }
    except Exception as exc:
        logger.warning("In-play inference error: %s", exc)
        return {"status": f"error: {exc}"}
