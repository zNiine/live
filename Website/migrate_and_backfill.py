#!/usr/bin/env python
"""
migrate_and_backfill.py
=======================
Standalone script to:
  1. Run all additive DB migrations (safe to run on an existing tm.db).
  2. Rebuild trackman_sessions from stored PlayByPlaySession events.
  3. Enrich trackman_events rows with session metadata.
  4. Load ML models and run pitch-type predictions on historical pitch events.
  5. Run in-play hit/out predictions on historical hit events.

All operations are idempotent — running this script multiple times is safe.
No rows are deleted; existing data is only updated with COALESCE so previously
populated fields are never overwritten with NULL.

Usage
-----
    # From the project root
    python migrate_and_backfill.py

    # Skip prediction backfills (e.g. before models are trained)
    python migrate_and_backfill.py --no-predictions

    # Only run migrations (no backfill at all)
    python migrate_and_backfill.py --migrate-only

    # Show what would happen without writing
    python migrate_and_backfill.py --dry-run
"""

import argparse
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("migrate_and_backfill")

# Ensure the project root is on the path so `trackman` package resolves
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def step(label: str, fn, dry_run: bool = False):
    """Run a single step with timing and error isolation."""
    import time
    logger.info("── %s …", label)
    if dry_run:
        logger.info("   (dry-run: skipped)")
        return
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        if result is not None:
            logger.info("   ✓ done in %.1fs  (result=%s)", elapsed, result)
        else:
            logger.info("   ✓ done in %.1fs", elapsed)
    except Exception as exc:
        logger.exception("   ✗ FAILED: %s", exc)


def main():
    parser = argparse.ArgumentParser(
        description="Run TrackMan DB migrations and data backfills"
    )
    parser.add_argument(
        "--migrate-only",
        action="store_true",
        help="Only run schema migrations; skip all backfills",
    )
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip pitch-type and in-play prediction backfills",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without writing anything",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("TrackMan migration + backfill")
    logger.info("DB: %s", os.path.join(ROOT, "tm.db"))
    if args.dry_run:
        logger.info("DRY RUN — no writes will occur")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Schema migrations
    # ------------------------------------------------------------------
    from trackman.db import run_migrations
    step("Schema migrations", run_migrations, args.dry_run)

    if args.migrate_only:
        logger.info("--migrate-only flag set; stopping after migrations.")
        return

    # ------------------------------------------------------------------
    # Step 2: Load models (so prediction backfills can use them)
    # ------------------------------------------------------------------
    if not args.no_predictions and not args.dry_run:
        from trackman.models import load_models
        step("Load ML models", load_models, args.dry_run)

    # ------------------------------------------------------------------
    # Step 3: Rebuild sessions from stored events
    # ------------------------------------------------------------------
    from trackman.backfill import (
        backfill_sessions_from_events,
        backfill_event_metadata,
        backfill_pitch_predictions,
        backfill_inplay_predictions,
    )

    step("Rebuild trackman_sessions from stored events",
         backfill_sessions_from_events, args.dry_run)

    # ------------------------------------------------------------------
    # Step 4: Enrich event metadata
    # ------------------------------------------------------------------
    step("Enrich event metadata from sessions + raw JSON",
         backfill_event_metadata, args.dry_run)

    # ------------------------------------------------------------------
    # Step 5 & 6: Prediction backfills
    # ------------------------------------------------------------------
    if not args.no_predictions:
        step("Backfill pitch-type predictions",
             backfill_pitch_predictions, args.dry_run)
        step("Backfill in-play predictions",
             backfill_inplay_predictions, args.dry_run)
    else:
        logger.info("Skipping prediction backfills (--no-predictions)")

    logger.info("=" * 60)
    logger.info("All done.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
