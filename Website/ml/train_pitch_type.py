#!/usr/bin/env python
"""
ml/train_pitch_type.py
======================
Offline training pipeline for the pitch-type multiclass classifier.

Target:  AutoPitchType  (Four-Seam, Slider, Sinker, Changeup, Curveball, ...)
Source:  pitch.db → pitches table

Usage
-----
    # From the project root
    python ml/train_pitch_type.py

    # Optional overrides
    python ml/train_pitch_type.py --db path/to/pitch.db --out models/ --version v2

Output (written to models/)
---------------------------
    pitch_type_model.pkl   — serialised sklearn Pipeline
    pitch_type_meta.json   — feature list, label map, version, evaluation metrics

Dependencies
------------
    pip install scikit-learn lightgbm pandas numpy
    (LightGBM is used when available; falls back to HistGradientBoostingClassifier)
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
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature definitions
# These names MUST match what trackman/feature_extraction.py produces.
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "RelSpeed",
    "EffectiveVelo",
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

CATEGORICAL_FEATURES = [
    "PitcherThrows",
    "BatterSide",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL   = "AutoPitchType"

# Canonical label names (normalise variations found in real data)
LABEL_NORMALIZATION = {
    "FourSeamFastBall": "Four-Seam",
    "FourSeam":         "Four-Seam",
    "Four Seam":        "Four-Seam",
    "TwoSeamFastBall":  "Sinker",
    "TwoSeam":          "Sinker",
    "Two-Seam":         "Sinker",
    "Fastball":         "Four-Seam",
    "ChangeUp":         "Changeup",
    "Change-up":        "Changeup",
    "Knucklecurve":     "Curveball",
    "Sweeper":          "Slider",
    "SweepingCurve":    "Curveball",
}


def normalize_label(label):
    if not isinstance(label, str):
        return None
    label = label.strip()
    return LABEL_NORMALIZATION.get(label, label)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(db_path: str) -> pd.DataFrame:
    logger.info("Loading data from %s", db_path)
    conn = sqlite3.connect(db_path)
    cols = ALL_FEATURES + [TARGET_COL]
    # SELECT only the columns we need (graceful — if a column is missing it is skipped)
    existing = [
        r[1]
        for r in conn.execute("PRAGMA table_info(pitches)").fetchall()
    ]
    cols_to_load = [c for c in cols if c in existing]
    missing = set(cols) - set(cols_to_load)
    if missing:
        logger.warning(
            "Columns not found in pitch.db and will be skipped: %s", missing
        )
    sql = f"SELECT {', '.join(cols_to_load)} FROM pitches"
    df = pd.read_sql_query(sql, conn)
    conn.close()
    logger.info("Loaded %d rows, %d columns", len(df), len(df.columns))
    return df, cols_to_load


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame, cols_present: list):
    # Normalise target label
    df[TARGET_COL] = df[TARGET_COL].apply(normalize_label)

    # Drop rows with missing/blank target
    before = len(df)
    df = df[df[TARGET_COL].notna() & (df[TARGET_COL] != "")]
    logger.info(
        "Dropped %d rows with missing/blank AutoPitchType; %d remain",
        before - len(df), len(df)
    )

    # Drop very rare classes (< 10 samples) — they break stratified split
    counts = df[TARGET_COL].value_counts()
    rare   = counts[counts < 10].index
    if len(rare):
        logger.warning("Dropping rare classes (< 10 samples): %s", list(rare))
        df = df[~df[TARGET_COL].isin(rare)]

    # Separate features / labels
    # Only keep feature columns that actually exist in the DataFrame
    numeric_cols     = [c for c in NUMERIC_FEATURES     if c in cols_present]
    categorical_cols = [c for c in CATEGORICAL_FEATURES if c in cols_present]
    feature_cols     = numeric_cols + categorical_cols

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    return X, y, feature_cols, numeric_cols, categorical_cols


# ---------------------------------------------------------------------------
# Build sklearn Pipeline
# ---------------------------------------------------------------------------

def build_pipeline(numeric_cols: list, categorical_cols: list):
    # Numeric: impute with mean
    num_transformer = SimpleImputer(strategy="mean")

    # Categorical: impute with constant then ordinal-encode
    from sklearn.pipeline import Pipeline as skPipeline
    cat_transformer = skPipeline([
        ("impute",  SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode",  OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, numeric_cols),
            ("cat", cat_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    # Preference order: LightGBM → HistGradientBoosting → XGBoost → RandomForest
    # (XGBoost 2.0.x has __sklearn_tags__ incompatibilities with sklearn 1.6+,
    #  so it is tried last to avoid version-mismatch failures on some installs.)
    try:
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=20,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        logger.info("Using LightGBM classifier")
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            random_state=42,
        )
        logger.info("Using HistGradientBoostingClassifier")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   clf),
    ])
    return pipeline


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
    X, y, feature_cols, numeric_cols, categorical_cols = preprocess(df, cols_present)
    logger.info(
        "Feature matrix: %d rows × %d cols  |  classes: %s",
        len(X), len(feature_cols), sorted(y.unique()),
    )

    # Encode labels to integers for top-k accuracy
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    label_map = {int(i): cls for i, cls in enumerate(le.classes_)}
    logger.info("Label map: %s", label_map)

    # 3. Train / validation split (stratified, on integer-encoded labels)
    X_train, X_val, yenc_train, yenc_val = train_test_split(
        X, y_enc, test_size=0.15, random_state=42, stratify=y_enc
    )
    logger.info(
        "Train: %d  |  Val: %d", len(X_train), len(X_val)
    )

    # 4. Fit — use integer-encoded labels so XGBoost / LightGBM are happy
    pipeline = build_pipeline(numeric_cols, categorical_cols)
    logger.info("Fitting pipeline…")
    pipeline.fit(X_train, yenc_train)

    # 5. Evaluate — decode predictions back to string labels for reporting
    yenc_pred   = pipeline.predict(X_val)
    y_pred      = le.inverse_transform(yenc_pred)
    y_val_str   = le.inverse_transform(yenc_val)
    y_prob      = pipeline.predict_proba(X_val)
    acc         = accuracy_score(yenc_val, yenc_pred)
    top2_acc    = top_k_accuracy_score(yenc_val, y_prob, k=2)

    logger.info("Accuracy:       %.4f", acc)
    logger.info("Top-2 accuracy: %.4f", top2_acc)

    report = classification_report(y_val_str, y_pred, output_dict=True)
    logger.info("\nClassification report:\n%s",
                classification_report(y_val_str, y_pred))

    cm_labels = sorted(set(le.classes_))
    cm        = confusion_matrix(y_val_str, y_pred, labels=cm_labels)
    logger.info("Confusion matrix (rows=true, cols=predicted):\n%s\nlabels=%s",
                cm, cm_labels)

    # 6. Save model
    model_path = os.path.join(out_dir, "pitch_type_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Model saved to %s", model_path)

    # 7. Save metadata
    meta = {
        "version":    version_tag,
        "trained_at": datetime.utcnow().isoformat(),
        "features":   feature_cols,     # MUST match feature_extraction.PITCH_ALL_FEATURES order
        "label_map":  label_map,
        "num_train":  int(len(X_train)),
        "num_val":    int(len(X_val)),
        "accuracy":   round(acc, 4),
        "top2_accuracy": round(top2_acc, 4),
        "per_class":  {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall":    round(report[cls]["recall"],    4),
                "f1":        round(report[cls]["f1-score"],  4),
                "support":   int(report[cls]["support"]),
            }
            for cls in cm_labels if isinstance(report.get(cls), dict)
        },
    }
    meta_path = os.path.join(out_dir, "pitch_type_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("Metadata saved to %s", meta_path)

    logger.info("Done.  Version: %s", version_tag)
    return pipeline, meta


if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser(
        description="Train pitch-type multiclass classifier"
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
