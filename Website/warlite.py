import sqlite3
import csv

DB_PATH = "data.db"
OUTPUT_CSV = "warf_lite_2025.csv"
SEASON_ID = "34102"   # ALPB 2025


def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Verify WAR table exists
    cur.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table' AND name='warf_lite'
    """)
    if not cur.fetchone():
        raise RuntimeError("warf_lite table not found. Run warf_lite.py first.")

    # Pull leaderboard
    cur.execute(
        """
        SELECT
            player_name,
            player_id,
            pa,

            ROUND(warf_lite, 3) AS warf_lite,
            ROUND(rar, 2) AS runs_above_replacement,

            ROUND(bat_runs_above_avg, 2) AS batting_runs,
            ROUND(br_runs_above_avg, 2) AS baserunning_runs,
            ROUND(field_runs, 2) AS fielding_runs,
            ROUND(pos_runs, 2) AS positional_runs,
            ROUND(rep_runs, 2) AS replacement_runs,

            def_outs
        FROM warf_lite
        WHERE season_id = ?
        ORDER BY warf_lite DESC
        """,
        (SEASON_ID,),
    )

    rows = cur.fetchall()

    headers = [
        "Player",
        "PlayerID",
        "PA",
        "WARF_Lite",
        "RAR",
        "BattingRuns",
        "BaserunningRuns",
        "FieldingRuns",
        "PositionalRuns",
        "ReplacementRuns",
        "DefensiveOuts",
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    conn.close()

    print(f"\n✅ Export complete: {OUTPUT_CSV}")
    print(f"Players exported: {len(rows)}")


if __name__ == "__main__":
    main()