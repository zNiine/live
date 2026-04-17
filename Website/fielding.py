import csv
import sqlite3
from pathlib import Path
from typing import Optional


def ip_to_outs(ip_raw: str) -> Optional[int]:
    """
    Convert Pointstreak innings string to outs.
    Examples:
      "42.2" -> 42 innings + 2 outs = 128 outs
      "0.1"  -> 1 out
      ".2"   -> 2 outs
      "249"  -> 747 outs
      ""     -> None
    """
    if ip_raw is None:
        return None
    s = str(ip_raw).strip()
    if not s:
        return None

    # Handle ".2" format
    if s.startswith("."):
        whole = 0
        frac = s[1:]
    else:
        parts = s.split(".", 1)
        whole = int(parts[0]) if parts[0] else 0
        frac = parts[1] if len(parts) > 1 else ""

    if frac == "":
        frac_outs = 0
    else:
        # Pointstreak uses baseball tenths: .1 = 1 out, .2 = 2 outs
        # Sometimes you might see "0" or weird values; guard it.
        if frac not in ("0", "1", "2"):
            return None
        frac_outs = int(frac)

    return whole * 3 + frac_outs


def to_int(v) -> Optional[int]:
    s = ("" if v is None else str(v)).strip()
    if not s:
        return None
    try:
        return int(s)
    except Exception:
        return None


def to_float(v) -> Optional[float]:
    s = ("" if v is None else str(v)).strip().replace(" ", "")
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def main(
    db_path: str = "data.db",
    csv_path: str = "pointstreak_fielding.csv",
    table_name: str = "pointstreak_fielding",
):
    db_path = str(Path(db_path))
    csv_path = str(Path(csv_path))

    if not Path(db_path).exists():
        raise FileNotFoundError(f"DB not found: {db_path}")
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")

    # 1) Create table (WAR-lite defensive box-score table)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
          leagueid TEXT NOT NULL,
          seasonid TEXT NOT NULL,
          position TEXT NOT NULL,

          playerid INTEGER,
          player_name TEXT,

          teamid INTEGER,
          team_abbr TEXT,

          gp INTEGER,
          ip_raw TEXT,
          outs_in_field INTEGER,

          po INTEGER,
          a INTEGER,
          err INTEGER,
          fpct REAL,

          source TEXT DEFAULT 'pointstreak',
          scraped_at TEXT DEFAULT (datetime('now')),

          -- This uniqueness is conservative. Some players appear multiple times
          -- in the same season/pos because they changed teams (you showed this).
          -- So we include teamid in the key.
          UNIQUE(leagueid, seasonid, position, playerid, teamid)
        );
        """
    )

    # Helpful indexes for queries
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_player ON {table_name}(playerid);")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_season_pos ON {table_name}(seasonid, position);")

    # 2) Upsert
    upsert_sql = f"""
      INSERT INTO {table_name} (
        leagueid, seasonid, position,
        playerid, player_name,
        teamid, team_abbr,
        gp, ip_raw, outs_in_field,
        po, a, err, fpct,
        scraped_at
      )
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
      ON CONFLICT(leagueid, seasonid, position, playerid, teamid)
      DO UPDATE SET
        player_name   = excluded.player_name,
        team_abbr     = excluded.team_abbr,
        gp            = excluded.gp,
        ip_raw        = excluded.ip_raw,
        outs_in_field = excluded.outs_in_field,
        po            = excluded.po,
        a             = excluded.a,
        err           = excluded.err,
        fpct          = excluded.fpct,
        scraped_at    = excluded.scraped_at;
    """

    inserted = 0
    skipped = 0

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        with conn:  # transaction
            for row in reader:
                leagueid = (row.get("leagueid") or "").strip()
                seasonid = (row.get("seasonid") or "").strip()
                position = (row.get("position") or "").strip()

                # Basic sanity check
                if not leagueid or not seasonid or not position:
                    skipped += 1
                    continue

                playerid = to_int(row.get("playerid"))
                player_name = (row.get("player_name") or "").strip() or None

                teamid = to_int(row.get("teamid"))
                team_abbr = (row.get("team_abbr") or "").strip() or None

                gp = to_int(row.get("gp"))
                ip_raw = (row.get("ip") or "").strip() or None
                outs = ip_to_outs(ip_raw) if ip_raw else None

                po = to_int(row.get("po"))
                a = to_int(row.get("a"))
                err = to_int(row.get("err"))
                fpct = to_float(row.get("fpct"))

                conn.execute(
                    upsert_sql,
                    (
                        leagueid, seasonid, position,
                        playerid, player_name,
                        teamid, team_abbr,
                        gp, ip_raw, outs,
                        po, a, err, fpct,
                    ),
                )
                inserted += 1

    conn.close()
    print(f"Done. Upserted {inserted} rows into {db_path} table '{table_name}'. Skipped {skipped} bad rows.")


if __name__ == "__main__":
    # Edit these defaults or run with the same filenames in your folder.
    main(db_path="data.db", csv_path="pointstreak_fielding.csv", table_name="pointstreak_fielding")