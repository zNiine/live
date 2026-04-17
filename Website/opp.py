#!/usr/bin/env python3
import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "data.db")

VALID_OPPONENTS = {
    "York",
    "Lancaster",
    "S Maryland",
    "L Island",
    "Somerset",
    "Bridgeport",
    "Sugar Land",
    "Camden",
    "High Point",
    "Gastonia",
    "Charleston",
    "Lexington",
    "N Britain",
    "Staten Island",
    "Long Island",
    "Hagerstown",
    "Newark",
    "Spire City",
    "RW",
    "R Warriors",
    "Kentucky"
}

TABLES = ["batters", "pitchers"]


def build_keep_clause_and_params():
    """
    Build a WHERE clause fragment like:
      (opponent LIKE ? OR opponent LIKE ? OR ...)
    and the corresponding params: ['%York%', '%Lancaster%', ...].
    """
    like_clauses = []
    params = []
    for name in VALID_OPPONENTS:
        like_clauses.append("opponent LIKE ?")
        params.append(f"%{name}%")
    keep_clause = " OR ".join(like_clauses)
    return f"({keep_clause})", params


def table_exists(conn, table_name: str) -> bool:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?;",
        (table_name,),
    )
    return cur.fetchone() is not None


def cleanup_table(conn, table: str):
    if not table_exists(conn, table):
        print(f"[!] Table '{table}' does not exist. Skipping.")
        return

    print(f"\n=== Cleaning table: {table} ===")

    # 1) Total rows
    total_rows = conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
    print(f"Total rows before cleanup: {total_rows}")

    # 2) Rows to be deleted
    keep_clause, params = build_keep_clause_and_params()

    # rows *not* matching any ALPB opponent (plus NULL/empty opponent)
    count_sql = f"""
        SELECT COUNT(*) FROM {table}
        WHERE
            opponent IS NULL
            OR opponent = ''
            OR NOT {keep_clause};
    """
    rows_to_delete = conn.execute(count_sql, params).fetchone()[0]
    print(f"Rows that do NOT match ALPB opponents (will be deleted): {rows_to_delete}")

    if rows_to_delete == 0:
        print(f"No rows to delete in {table}.")
        return

    # 3) Actually delete them
    delete_sql = f"""
        DELETE FROM {table}
        WHERE
            opponent IS NULL
            OR opponent = ''
            OR NOT {keep_clause};
    """
    print("Deleting rows...")
    conn.execute("BEGIN;")
    conn.execute(delete_sql, params)
    conn.commit()

    # 4) Rows after cleanup
    remaining = conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
    print(f"Rows remaining in {table} after cleanup: {remaining}")
    print(f"Deleted {total_rows - remaining} rows from {table}.")


def main():
    print(f"[+] Connecting to SQLite DB at: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    try:
        for table in TABLES:
            cleanup_table(conn, table)
    finally:
        conn.close()
        print("\n[+] Done cleanup. Connection closed.")


if __name__ == "__main__":
    main()
