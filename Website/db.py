import sqlite3
import csv
from pathlib import Path
import re

# Folder that holds your CSV files
DATA_DIR = Path("data")

# Name of your SQLite database file
DB_PATH = Path("data.db")


def sanitize_name(name: str) -> str:
    """
    Turn arbitrary CSV header or filename into a safe SQL identifier:
    - lowercase
    - replace spaces with underscores
    - remove bad characters
    - ensure it starts with a letter or underscore
    """
    name = name.strip().lower()
    name = name.replace(" ", "_")
    name = re.sub(r"[^a-z0-9_]", "", name)
    if not name or not re.match(r"[a-z_]", name[0]):
        name = f"col_{name}"
    return name


def import_csv_to_table(conn: sqlite3.Connection, csv_path: Path, table_name: str):
    print(f"\n[+] Importing {csv_path} -> table '{table_name}'")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader, None)

        if not headers:
            print(f"    ! Skipping {csv_path}, empty or no header row")
            return

        # Sanitize column names
        columns = [sanitize_name(h) for h in headers]

        # Ensure unique column names
        seen = set()
        unique_cols = []
        for c in columns:
            base = c
            i = 1
            while c in seen:
                c = f"{base}_{i}"
                i += 1
            seen.add(c)
            unique_cols.append(c)
        columns = unique_cols

        # Build CREATE TABLE statement (all TEXT by default)
        col_defs = ", ".join(f'"{c}" TEXT' for c in columns)
        create_sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({col_defs});'
        conn.execute(create_sql)
        print(f"    Created table with columns: {', '.join(columns)}")

        # Prepare INSERT statement
        placeholders = ", ".join("?" for _ in columns)
        insert_sql = f'INSERT INTO "{table_name}" ({", ".join(columns)}) VALUES ({placeholders});'

        rows = list(reader)
        total_rows = len(rows)
        print(f"    Inserting {total_rows} rows...")

        # Use executemany in chunks to avoid giant single transaction
        chunk_size = 10_000
        for i in range(0, total_rows, chunk_size):
            chunk = rows[i : i + chunk_size]
            conn.executemany(insert_sql, chunk)
            print(f"      Inserted {min(i + chunk_size, total_rows)}/{total_rows}")

        conn.commit()
        print(f"    Done importing {csv_path.name}")


def main():
    # Connect to SQLite database (it will be created if it doesn't exist)
    print(f"[+] Connecting to database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    # Some PRAGMA tweaks (optional but nice for read-heavy workloads)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    # Loop over CSV files in data directory
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        print(f"! No CSV files found in {DATA_DIR.resolve()}")
        return

    print(f"[+] Found {len(csv_files)} CSV files:")
    for p in csv_files:
        print(f"    - {p.name}")

    for csv_path in csv_files:
        table_name = sanitize_name(csv_path.stem)
        import_csv_to_table(conn, csv_path, table_name)

    conn.close()
    print("\n[+] All done. Database created at:", DB_PATH.resolve())


if __name__ == "__main__":
    main()
