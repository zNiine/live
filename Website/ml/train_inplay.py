#!/usr/bin/env python
"""
ml/train_inplay.py
==================
Offline training pipeline for the in-play hit/out binary classifier.

Target:  Binary label derived from PlayResult
    hit  → Single, Double, Triple, HomeRun
    out  → Out, FieldersChoice, Sacrifice
    (Error is excluded — ambiguous outcome)

Source:  pitch.db → pitches table, PitchCall = 'InPlay'

Usage
-----
    python ml/train_inplay.py

    python ml/train_inplay.py --db path/to/pitch.db --out models/ --version v2

Output (written to models/)
---------------------------
    inplay_model.pkl   — serialised sklearn Pipeline
    inplay_meta.json   — feature list, version, evaluation metrics

Dependencies
------------
    pip install scikit-learn lightgbm pandas numpy
"""

import argparse
import json
import logging
import os
import pickle
import sqlite3
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature definitions
# These names MUST match trackman/feature_extraction.INPLAY_ALL_FEATURES.
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "ExitSpeed",
    "Angle",       # launch angle  (DB col: Angle)
    "Distance",
]

ALL_FEATURES = NUMERIC_FEATURES
TARGET_COL   = "PlayResult"

# Rows where PitchCall == 'InPlay' and PlayResult is in one of these sets
HIT_OUTCOMES = {"Single", "Double", "Triple", "HomeRun", "Homerun"}
OUT_OUTCOMES = {"Out", "FieldersChoice", "Sacrifice"}
# Error is deliberately excluded (ambiguous defensive failure, not true outcome)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(db_path: str) -> pd.DataFrame:
    logger.info("Loading in-play data from %s", db_path)
    conn = sqlite3.connect(db_path)
    cols = ALL_FEATURES + [TARGET_COL, "PitchCall"]
    existing = [r[1] for r in conn.execute("PRAGMA table_info(pitches)").fetchall()]
    cols_to_load = [c for c in cols if c in existing]
    missing = set(cols) - set(cols_to_load)
    if missing:
        logger.warning("Columns not found in pitch.db and will be skipped: %s", missing)
    sql = f"SELECT {', '.join(cols_to_load)} FROM pitches WHERE PitchCall = 'InPlay'"
    df = pd.read_sql_query(sql, conn)
    conn.close()
    logger.info("Loaded %d in-play rows", len(df))
    return df, cols_to_load


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame, cols_present: list):
    # Keep only clear hit or out outcomes
    df = df[df[TARGET_COL].isin(HIT_OUTCOMES | OUT_OUTCOMES)].copy()
    logger.info("%d rows after outcome filtering (hit/out only)", len(df))

    # Binary label: 1 = hit, 0 = out
    df["label"] = df[TARGET_COL].apply(
        lambda r: 1 if r in HIT_OUTCOMES else 0
    )

    hit_count = (df["label"] == 1).sum()
    out_count = (df["label"] == 0).sum()
    logger.info("Class distribution: hits=%d, outs=%d", hit_count, out_count)

    feature_cols = [c for c in ALL_FEATURES if c in cols_present]
    X = df[feature_cols].copy()
    y = df["label"].copy()

    return X, y, feature_cols


# ---------------------------------------------------------------------------
# Build sklearn Pipeline
# ---------------------------------------------------------------------------

def build_pipeline(feature_cols: list):
    preprocessor = ColumnTransformer(
        transformers=[("num", SimpleImputer(strategy="mean"), feature_cols)],
        remainder="drop",
    )

    # Preference order: LightGBM → HistGradientBoosting → RandomForest
    try:
        from lightgbm import LGBMClassifier
        base_clf = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        logger.info("Using LightGBM classifier")
    except ImportError:
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            base_clf = HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                random_state=42,
            )
            logger.info("Using HistGradientBoostingClassifier")
        except Exception:
            base_clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=20,
                random_state=42,
                n_jobs=-1,
            )
            logger.info("Using RandomForestClassifier")

    # Wrap in Platt scaling for well-calibrated probabilities
    calibrated_clf = CalibratedClassifierCV(base_clf, cv=3, method="sigmoid")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   calibrated_clf),
    ])
    return pipeline


# ---------------------------------------------------------------------------
# Calibration diagnostics
# ---------------------------------------------------------------------------

def calibration_summary(y_true, y_prob, n_bins=10):
    """Return mean calibration error and fraction-of-positives per bin."""
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    mce = float(np.mean(np.abs(frac_pos - mean_pred)))
    return {
        "mean_calibration_error": round(mce, 4),
        "bins": [
            {"predicted": round(float(p), 4), "actual": round(float(f), 4)}
            for p, f in zip(mean_pred, frac_pos)
        ],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    db_path     = args.db
    out_dir     = args.out
    version_tag = args.version or datetime.utcnow().strftime("v%Y%m%d_%H%M")

    os.makedirs(out_dir, exist_ok=True)

    # 1. Load
    df, cols_present = load_data(db_path)

    # 2. Preprocess
    X, y, feature_cols = preprocess(df, cols_present)
    logger.info(
        "Feature matrix: %d rows × %d features",
        len(X), len(feature_cols)
    )

    # 3. Train / val split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    logger.info("Train: %d  |  Val: %d", len(X_train), len(X_val))

    # 4. Fit
    pipeline = build_pipeline(feature_cols)
    logger.info("Fitting pipeline…")
    pipeline.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]   # P(hit)

    roc_auc   = roc_auc_score(y_val, y_prob)
    logloss   = log_loss(y_val, y_prob)
    report    = classification_report(y_val, y_pred,
                                      target_names=["out", "hit"],
                                      output_dict=True)
    cal_info  = calibration_summary(y_val, y_prob)

    logger.info("ROC-AUC:  %.4f", roc_auc)
    logger.info("Log loss: %.4f", logloss)
    logger.info("Mean calibration error: %.4f", cal_info["mean_calibration_error"])
    logger.info(
        "\nClassification report:\n%s",
        classification_report(y_val, y_pred, target_names=["out", "hit"])
    )

    # 6. Save model
    model_path = os.path.join(out_dir, "inplay_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Model saved to %s", model_path)

    # 7. Save metadata
    meta = {
        "version":    version_tag,
        "trained_at": datetime.utcnow().isoformat(),
        "features":   feature_cols,   # MUST match feature_extraction.INPLAY_ALL_FEATURES
        "target":     "binary: 0=out, 1=hit",
        "num_train":  int(len(X_train)),
        "num_val":    int(len(X_val)),
        "roc_auc":    round(roc_auc, 4),
        "log_loss":   round(logloss, 4),
        "calibration": cal_info,
        "per_class": {
            "out": {
                "precision": round(report["out"]["precision"], 4),
                "recall":    round(report["out"]["recall"],    4),
                "f1":        round(report["out"]["f1-score"],  4),
                "support":   int(report["out"]["support"]),
            },
            "hit": {
                "precision": round(report["hit"]["precision"], 4),
                "recall":    round(report["hit"]["recall"],    4),
                "f1":        round(report["hit"]["f1-score"],  4),
                "support":   int(report["hit"]["support"]),
            },
        },
    }
    meta_path = os.path.join(out_dir, "inplay_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("Metadata saved to %s", meta_path)

    logger.info("Done.  Version: %s", version_tag)
    return pipeline, meta


if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser(
        description="Train in-play hit/out binary classifier"
    )
    parser.add_argument(
        "--db",
        default=os.path.join(_root, "pitch.db"),
        help="Path to pitch.db SQLite database",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(_root, "models"),
        help="Directory to save model and metadata",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Optional version tag (default: timestamp)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.db):
        logger.error("pitch.db not found at %s", args.db)
        sys.exit(1)

    main(args)
