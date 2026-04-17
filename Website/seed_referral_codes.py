"""
seed_referral_codes.py

Run this once on the VPS to insert all 500 referral codes into tm.db.
Safe to re-run — uses INSERT OR IGNORE so duplicates are skipped.

Usage:
    cd /home/zniine/alpb-api/nba-flask
    source venv/bin/activate
    python3 seed_referral_codes.py
"""

import os
import sqlite3

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tm.db")
CODES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "referral_codes.txt")

with open(CODES_FILE) as f:
    codes = [line.strip() for line in f if line.strip()]

conn = sqlite3.connect(DB_PATH)
conn.execute("PRAGMA journal_mode=WAL;")

inserted = 0
for code in codes:
    cur = conn.execute("INSERT OR IGNORE INTO referral_codes (code) VALUES (?)", (code,))
    if cur.rowcount:
        inserted += 1

conn.commit()
conn.close()

print(f"Done — {inserted} new codes inserted ({len(codes) - inserted} already existed).")
