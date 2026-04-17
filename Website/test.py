import sqlite3

DB_PATH = r"C:\Users\idkco\documents\turinglytics\alpb\website\data.db"

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row
cur = conn.cursor()

# 1. Show all column names from bb table
print("=== Columns in bb table ===")
cur.execute("PRAGMA table_info(bb);")
cols = cur.fetchall()
for c in cols:
    print(c[1])

# 2. Show 1 example row
print("\n=== One sample row from bb table ===")
cur.execute("SELECT * FROM bb LIMIT 1;")
row = cur.fetchone()
if row:
    for key in row.keys():
        print(f"{key}: {row[key]}")
else:
    print("No rows in bb table.")

# 3. (optional) Show 5 rows where pitcher IS NOT NULL
print("\n=== 5 sample rows where pitcher is NOT NULL ===")
cur.execute("SELECT * FROM bb WHERE pitcher IS NOT NULL LIMIT 5;")
rows = cur.fetchall()
for i, r in enumerate(rows, start=1):
    print(f"\n--- Row {i} ---")
    for key in r.keys():
        print(f"{key}: {r[key]}")

conn.close()
