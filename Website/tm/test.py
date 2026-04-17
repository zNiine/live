import os
import sqlite3
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # /website/tm
ROOT_DIR = os.path.dirname(BASE_DIR)                  # /website

DB_PATH = os.path.join(ROOT_DIR, "data.db")
CSV_PATH = os.path.join(BASE_DIR, "alpb_batted_balls_with_trackman_normalized.csv")
TABLE_NAME = "BB"

df = pd.read_csv(CSV_PATH, low_memory=False)

def make_unique_columns(cols):
    seen = {}
    new_cols = []
    for col in cols:
        c = col.lower()
        if c not in seen:
            seen[c] = 0
            new_cols.append(col)
        else:
            seen[c] += 1
            new_cols.append(f"{col}_{seen[c]}")
    return new_cols

df.columns = make_unique_columns(df.columns)

print("Inserting into:", DB_PATH)

conn = sqlite3.connect(DB_PATH)
df.to_sql(TABLE_NAME, conn, index=False, if_exists="replace")
conn.close()

print(f"Table '{TABLE_NAME}' created with {len(df)} rows.")
