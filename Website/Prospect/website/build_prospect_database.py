#!/usr/bin/env python3
"""
Build Prospect League SQLite (data.db) from:
  1) Point Streak CSV exports in ../ (batters, pitchers, players, teams, schedule)
  2) PrestoSports boxscore XML files anywhere under ../ (recursive)

Re-run anytime; replaces data.db (Point Streak CSV + all Presto boxscores under Prospect/).
"""
from __future__ import annotations

import csv
import hashlib
import re
import sqlite3
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

WEBSITE_DIR = Path(__file__).resolve().parent
PROSPECT_DIR = WEBSITE_DIR.parent
DB_PATH = WEBSITE_DIR / "data.db"

MONTH_ABBR = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def stable_num_id(s: str) -> str:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return str(int(h[:12], 16) % 900_000_000 + 100_000_000)


def season_from_folder(folder_name: str) -> tuple[str, str]:
    """
    Map folder like PLSummer2025_Box -> ('Summer 2025', 'presto_summer_2025').
    """
    m = re.match(r"PL(?P<kind>Spring|Summer|Fall|Winter)(?P<yr>\d{4})", folder_name, re.I)
    if m:
        return f"{m.group('kind').title()} {m.group('yr')}", f"presto_{m.group('kind').lower()}_{m.group('yr')}"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", folder_name).strip("_").lower()
    return folder_name.replace("_", " ").title(), f"presto_{slug}"


def parse_venue_date(date_str: str) -> tuple[str, str]:
    """Presto date='8/1/2025' -> ('Aug', '1') for display."""
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        try:
            dt = datetime.strptime(date_str.strip(), fmt)
            return MONTH_ABBR[dt.month - 1], str(dt.day)
        except ValueError:
            continue
    return "", ""


def format_game_date(venue) -> str:
    """Match Point Streak style: 'Aug  1 7:05 PM' (double space before single-digit day)."""
    d = venue.get("date") or ""
    start = (venue.get("start") or "").strip()
    mon, day = parse_venue_date(d)
    if not mon:
        return (d + " " + start).strip()
    # Two spaces before day if single digit (matches prospect_schedule_all_seasons.csv)
    day_part = f"  {int(day):d}" if len(day) == 1 or (day.isdigit() and int(day) < 10) else f" {int(day):d}" if day.isdigit() else f" {day}"
    base = f"{mon}{day_part}"
    return f"{base} {start}".strip() if start else base


def to_last_first(shortname: str) -> str:
    s = (shortname or "").strip()
    if not s:
        return s
    if ", " in s:
        return s
    m = re.match(r"^([A-Z])\. (.+)$", s)
    if m:
        return f"{m.group(2)}, {m.group(1)}"
    m2 = re.match(r"^([A-Z]\.\s*)+(.+)$", s)
    if m2:
        initials = ".".join(ch for ch in s if ch.isupper() and len(s) > 2)[:1]
        last = m2.group(2)
        if initials:
            return f"{last}, {initials}"
    parts = s.split()
    if len(parts) == 1:
        return parts[0]
    return f"{parts[-1]}, {parts[0][0]}" if parts[0] else s


def safe_get(elem, attr, default="0"):
    if elem is None:
        return default
    v = elem.get(attr)
    return default if v is None or v == "" else v


def hitting_rates(h) -> tuple[str, str, str, str]:
    if h is None:
        return ".000", ".000", ".000", ".000"
    return (
        safe_get(h, "avg", ".000") if h.get("avg") else safe_get(h, "ba", ".000"),
        safe_get(h, "obp", ".000"),
        safe_get(h, "slg", ".000"),
        safe_get(h, "ops", ".000"),
    )


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS batters (
            season     TEXT,
            season_id  TEXT,
            team       TEXT,
            team_id    TEXT,
            player_id  TEXT,
            player     TEXT,
            log_type   TEXT,
            gamelog_url TEXT,
            col_2b     TEXT,
            col_3b     TEXT,
            ab         TEXT,
            avg        TEXT,
            bb         TEXT,
            cs         TEXT,
            date       TEXT,
            h          TEXT,
            hp         TEXT,
            hr         TEXT,
            obp        TEXT,
            opponent   TEXT,
            ops        TEXT,
            r          TEXT,
            rbi        TEXT,
            res        TEXT,
            sb         TEXT,
            sf         TEXT,
            slg        TEXT,
            so         TEXT,
            home INTEGER
        );

        CREATE TABLE IF NOT EXISTS pitchers (
            season TEXT, season_id TEXT, team TEXT, team_id TEXT, player_id TEXT,
            player TEXT, log_type TEXT, gamelog_url TEXT, bb TEXT, bf TEXT, date TEXT,
            dec TEXT, er TEXT, era TEXT, h TEXT, ip TEXT, oavg TEXT, oobp TEXT,
            opponent TEXT, oslg TEXT, r TEXT, res TEXT, so TEXT, sv TEXT, whp TEXT,
            home INTEGER
        );

        CREATE TABLE IF NOT EXISTS games (
            seasonlabel TEXT, date TEXT, away TEXT, home TEXT, result TEXT,
            wpitcher TEXT, lpitcher TEXT, gameid TEXT, gamepk TEXT
        );

        CREATE TABLE IF NOT EXISTS players (
            season TEXT, season_id TEXT, division TEXT, team TEXT, team_id TEXT, team_url TEXT,
            roster_category TEXT, roster_jersey TEXT, roster_player_name TEXT, roster_position TEXT,
            roster_bats_throws TEXT, roster_height TEXT, roster_weight TEXT, player_url TEXT,
            profile_jersey TEXT, profile_name TEXT, profile_team TEXT, profile_league TEXT,
            profile_position TEXT, profile_birthday TEXT, profile_hometown TEXT, profile_country TEXT,
            profile_bats_throws TEXT, profile_height TEXT, profile_weight TEXT,
            profile_photo_url TEXT, profile_photo_path TEXT
        );

        CREATE TABLE IF NOT EXISTS pointstreak_fielding (
          leagueid TEXT NOT NULL, seasonid TEXT NOT NULL, position TEXT NOT NULL,
          playerid INTEGER, player_name TEXT, teamid INTEGER, team_abbr TEXT,
          gp INTEGER, ip_raw TEXT, outs_in_field INTEGER, po INTEGER, a INTEGER, err INTEGER,
          fpct REAL, source TEXT DEFAULT 'pointstreak', scraped_at TEXT DEFAULT (datetime('now')),
          UNIQUE(leagueid, seasonid, position, playerid, teamid)
        );

        CREATE TABLE IF NOT EXISTS warf_lite (
          season_id TEXT NOT NULL, season_label TEXT NOT NULL, player_id TEXT NOT NULL,
          player_name TEXT, pa INTEGER, bat_runs_above_avg REAL, br_runs_above_avg REAL,
          field_runs REAL, pos_runs REAL, rep_runs REAL, runs_per_win REAL, rar REAL,
          warf_lite REAL, def_outs INTEGER, computed_at TEXT DEFAULT (datetime('now')),
          PRIMARY KEY (season_id, player_id)
        );

        CREATE TABLE IF NOT EXISTS season_id_to_label (
            seasonid TEXT PRIMARY KEY, season_label TEXT
        );

        CREATE TABLE IF NOT EXISTS parkfactors (
            season INTEGER, month INTEGER, team TEXT, batter_side TEXT, pitcher_side TEXT,
            pa_park INTEGER, pa_other INTEGER, hr_park INTEGER, hr_other INTEGER,
            triple_park INTEGER, triple_other INTEGER, double_park INTEGER, double_other INTEGER,
            single_park INTEGER, single_other INTEGER, so_park INTEGER, so_other INTEGER,
            bb_park INTEGER, bb_other INTEGER, hits_park INTEGER,
            PRIMARY KEY (season, month, team, batter_side, pitcher_side)
        );

        /* Empty shell so /api/dong/hits and park-factor code can query without error */
        CREATE TABLE IF NOT EXISTS BB (
            gamepk REAL, Date TEXT, game_date TEXT, batter_name TEXT, Batter TEXT,
            team TEXT, BatterTeam TEXT, HomeTeam TEXT, Distance REAL, hit_distance REAL,
            Direction REAL, ExitSpeed REAL, exit_velocity REAL, Angle REAL, launch_angle REAL,
            PlayResult TEXT, result TEXT, GameUID TEXT, PitchUID TEXT, pa_number INTEGER,
            inning REAL, Inning_1 REAL
        );
        """
    )
    conn.commit()


def load_csv_batters(conn: sqlite3.Connection, path: Path) -> None:
    if not path.is_file():
        print(f"  (skip) no file {path.name}")
        return
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        rows = list(r)
    cols = [
        "season",
        "season_id",
        "team",
        "team_id",
        "player_id",
        "player",
        "log_type",
        "gamelog_url",
        "col_2b",
        "col_3b",
        "ab",
        "avg",
        "bb",
        "cs",
        "date",
        "h",
        "hp",
        "hr",
        "obp",
        "opponent",
        "ops",
        "r",
        "rbi",
        "res",
        "sb",
        "sf",
        "slg",
        "so",
        "home",
    ]
    sql = f"INSERT INTO batters ({','.join(cols)}) VALUES ({','.join('?'*len(cols))})"
    for row in rows:
        def g(*keys, default=""):
            for k in keys:
                if k in row and row[k] is not None and str(row[k]).strip() != "":
                    return str(row[k]).strip()
            return default

        conn.execute(
            sql,
            (
                g("Season", "season"),
                g("season_id"),
                g("Team", "team"),
                g("team_id"),
                g("player_id"),
                g("Player", "player"),
                g("log_type", default="batting"),
                g("gamelog_url"),
                g("2B", "col_2b"),
                g("3B", "col_3b"),
                g("AB", "ab"),
                g("AVG", "avg"),
                g("BB", "bb"),
                g("CS", "cs"),
                g("DATE", "date"),
                g("H", "h"),
                g("HP", "hp"),
                g("HR", "hr"),
                g("OBP", "obp"),
                g("OPPONENT", "opponent"),
                g("OPS", "ops"),
                g("R", "r"),
                g("RBI", "rbi"),
                g("RES", "res"),
                g("SB", "sb"),
                g("SF", "sf"),
                g("SLG", "slg"),
                g("SO", "so"),
                g("home") or None,
            ),
        )
    print(f"  batters.csv: {len(rows)} rows")
    conn.commit()


def load_csv_pitchers(conn: sqlite3.Connection, path: Path) -> None:
    if not path.is_file():
        print(f"  (skip) no file {path.name}")
        return
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        rows = list(r)
    cols = [
        "season",
        "season_id",
        "team",
        "team_id",
        "player_id",
        "player",
        "log_type",
        "gamelog_url",
        "bb",
        "bf",
        "date",
        "dec",
        "er",
        "era",
        "h",
        "ip",
        "oavg",
        "oobp",
        "opponent",
        "oslg",
        "r",
        "res",
        "so",
        "sv",
        "whp",
        "home",
    ]
    sql = f"INSERT INTO pitchers ({','.join(cols)}) VALUES ({','.join('?'*len(cols))})"
    for row in rows:
        def g(*keys, default=""):
            for k in keys:
                if k in row and row[k] is not None and str(row[k]).strip() != "":
                    return str(row[k]).strip()
            return default

        conn.execute(
            sql,
            (
                g("Season", "season"),
                g("season_id"),
                g("Team", "team"),
                g("team_id"),
                g("player_id"),
                g("Player", "player"),
                g("log_type", default="pitching"),
                g("gamelog_url"),
                g("BB", "bb"),
                g("BF", "bf"),
                g("DATE", "date"),
                g("DEC", "dec"),
                g("ER", "er"),
                g("ERA", "era"),
                g("H", "h"),
                g("IP", "ip"),
                g("OAVG", "oavg"),
                g("OOBP", "oobp"),
                g("OPPONENT", "opponent"),
                g("OSLG", "oslg"),
                g("R", "r"),
                g("RES", "res"),
                g("SO", "so"),
                g("SV", "sv"),
                g("WHP", "whp"),
                g("home") or None,
            ),
        )
    print(f"  pitchers.csv: {len(rows)} rows")
    conn.commit()


def load_csv_players(conn: sqlite3.Connection, path: Path) -> None:
    if not path.is_file():
        print(f"  (skip) no file {path.name}")
        return
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [tuple(row.get(c, "") for c in fieldnames) for row in reader]
    ph = ",".join(fieldnames)
    qmarks = ",".join("?" * len(fieldnames))
    conn.executemany(f"INSERT INTO players ({ph}) VALUES ({qmarks})", rows)
    print(f"  players.csv: {len(rows)} rows")
    conn.commit()


def load_csv_games(conn: sqlite3.Connection, path: Path) -> None:
    if not path.is_file():
        print(f"  (skip) no file {path.name}")
        return
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        rows = list(r)
    for row in rows:
        conn.execute(
            """
            INSERT INTO games (seasonlabel, date, away, home, result, wpitcher, lpitcher, gameid, gamepk)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                (row.get("SeasonLabel") or row.get("seasonlabel") or "").strip(),
                (row.get("Date") or row.get("date") or "").strip(),
                (row.get("Away") or row.get("away") or "").strip(),
                (row.get("Home") or row.get("home") or "").strip(),
                (row.get("Result") or row.get("result") or "").strip(),
                (row.get("W.Pitcher") or row.get("wpitcher") or "").strip(),
                (row.get("L.Pitcher") or row.get("lpitcher") or "").strip(),
                (row.get("gameid") or "").strip(),
                (row.get("gamepk") or "").strip() or None,
            ),
        )
    print(f"  schedule csv: {len(rows)} rows")
    conn.commit()


def parse_presto_boxscore(
    path: Path,
    conn: sqlite3.Connection,
) -> None:
    try:
        tree = ET.parse(path)
    except ET.ParseError as e:
        print(f"  XML parse error {path.name}: {e}")
        return
    root = tree.getroot()
    if root.tag != "bsgame":
        return
    venue = root.find("venue")
    if venue is None:
        return

    folder = path.parent.name
    season_label, season_id = season_from_folder(folder)

    visname = (venue.get("visname") or "").strip()
    homename = (venue.get("homename") or "").strip()
    game_date = format_game_date(venue)
    stem = path.stem
    game_key = f"presto_{stem}"
    gamelog_base = f"https://prospect.turinglytics.com/presto/{stem}"

    teams_xml: list[tuple[str, str, str, str, ET.Element]] = []
    # vh, id, name, team code, element
    for team_el in root.findall("team"):
        vh = team_el.get("vh") or ""
        tid = (team_el.get("id") or "").strip()
        name = (team_el.get("name") or "").strip()
        code = (team_el.get("code") or tid or name).strip()
        teams_xml.append((vh, tid, name, code, team_el))

    scores = {}
    for vh, tid, name, code, team_el in teams_xml:
        ls = team_el.find("linescore")
        if ls is not None and ls.get("runs") is not None:
            try:
                scores[vh] = int(ls.get("runs"))
            except (TypeError, ValueError):
                scores[vh] = None

    v_runs, h_runs = scores.get("V"), scores.get("H")
    if v_runs is not None and h_runs is not None:
        result = f"{v_runs}-{h_runs}"
    else:
        result = ""

    wp, lp = "", ""
    if v_runs is not None and h_runs is not None:
        win_vh = "V" if v_runs > h_runs else "H"
        lose_vh = "H" if win_vh == "V" else "V"
        for vh, tid, name, code, team_el in teams_xml:
            if vh != win_vh:
                continue
            for player in team_el.findall("player"):
                pit = player.find("pitching")
                if pit is None:
                    continue
                if pit.get("win"):
                    wp = to_last_first(player.get("name") or player.get("shortname") or "")
                    break
        for vh, tid, name, code, team_el in teams_xml:
            if vh != lose_vh:
                continue
            for player in team_el.findall("player"):
                pit = player.find("pitching")
                if pit is None:
                    continue
                if pit.get("loss"):
                    lp = to_last_first(player.get("name") or player.get("shortname") or "")
                    break

    conn.execute(
        """
        INSERT INTO games (seasonlabel, date, away, home, result, wpitcher, lpitcher, gameid, gamepk)
        VALUES (?,?,?,?,?,?,?,?,?)
        """,
        (season_label, game_date, visname, homename, result, wp, lp, game_key, None),
    )

    for vh, tid, name, code, team_el in teams_xml:
        is_home = 1 if vh == "H" else 0
        if vh == "V":
            opp = homename
        else:
            opp = visname
        team_id = stable_num_id(f"presto_{tid or code}")

        if v_runs is not None and h_runs is not None:
            if vh == "V":
                res = f"{'W' if v_runs > h_runs else 'L'} {v_runs}-{h_runs}"
            else:
                res = f"{'W' if h_runs > v_runs else 'L'} {v_runs}-{h_runs}"
        else:
            res = ""

        for player in team_el.findall("player"):
            pid = (player.get("playerId") or "").strip() or stable_num_id(
                f"{name}|{player.get('name')}|{stem}"
            )
            pname_raw = player.get("shortname") or player.get("name") or ""
            pname = to_last_first(pname_raw)
            pos = (player.get("pos") or player.get("atpos") or "").lower()
            gp = player.get("gp") or "0"

            h = player.find("hitting")
            ab_s = safe_get(h, "ab", "0") if h is not None else "0"
            try:
                ab_n = int(ab_s)
            except ValueError:
                ab_n = 0

            # Batting line: skip pure pitchers with no PA
            if h is not None and (ab_n > 0 or (pos != "p" and gp == "1" and pos)):
                if ab_n == 0 and pos == "p":
                    pass
                else:
                    avg, obp, slg, ops = hitting_rates(h)
                    date_only = game_date.split(" PM")[0].split(" AM")[0].strip()
                    conn.execute(
                        """
                        INSERT INTO batters (
                          season, season_id, team, team_id, player_id, player, log_type, gamelog_url,
                          col_2b, col_3b, ab, avg, bb, cs, date, h, hp, hr, obp, opponent, ops,
                          r, rbi, res, sb, sf, slg, so, home
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            season_label,
                            season_id,
                            name,
                            team_id,
                            pid,
                            pname,
                            "batting",
                            gamelog_base,
                            safe_get(h, "double"),
                            safe_get(h, "triple"),
                            ab_s,
                            avg,
                            safe_get(h, "bb"),
                            safe_get(h, "cs"),
                            date_only,
                            safe_get(h, "h"),
                            safe_get(h, "hbp") or safe_get(h, "hp"),
                            safe_get(h, "hr"),
                            obp,
                            opp,
                            ops,
                            safe_get(h, "r"),
                            safe_get(h, "rbi"),
                            res,
                            safe_get(h, "sb"),
                            safe_get(h, "sf"),
                            slg,
                            safe_get(h, "so"),
                            is_home,
                        ),
                    )

            pit = player.find("pitching")
            if pit is not None:
                ip = safe_get(pit, "ip", "0")
                try:
                    ip_f = float(ip)
                except ValueError:
                    ip_f = 0.0
                if ip_f <= 0 and not pit.get("appear"):
                    continue

                dec = "-"
                if pit.get("win"):
                    dec = "W"
                elif pit.get("loss"):
                    dec = "L"
                elif pit.get("save"):
                    dec = "SV"

                pseason = player.find("pseason")
                era = safe_get(pseason, "era", "-") if pseason is not None else "-"
                whp = pit.get("whip") or pit.get("WHP") or "-"

                date_only = game_date.split(" PM")[0].split(" AM")[0].strip()
                conn.execute(
                    """
                    INSERT INTO pitchers (
                      season, season_id, team, team_id, player_id, player, log_type, gamelog_url,
                      bb, bf, date, dec, er, era, h, ip, oavg, oobp, opponent, oslg, r, res, so, sv, whp, home
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        season_label,
                        season_id,
                        name,
                        team_id,
                        pid,
                        pname,
                        "pitching",
                        gamelog_base,
                        safe_get(pit, "bb"),
                        safe_get(pit, "bf"),
                        date_only,
                        dec,
                        safe_get(pit, "er"),
                        era,
                        safe_get(pit, "h"),
                        ip,
                        ".000",
                        ".000",
                        opp,
                        ".000",
                        safe_get(pit, "r"),
                        res,
                        safe_get(pit, "so"),
                        "1" if pit.get("save") else "0",
                        whp,
                        is_home,
                    ),
                )


def populate_season_id_to_label(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO season_id_to_label (seasonid, season_label)
        SELECT DISTINCT CAST(season_id AS TEXT), season
        FROM batters
        WHERE season_id IS NOT NULL AND season IS NOT NULL AND TRIM(season) != ''
        """
    )
    conn.commit()


def main() -> None:
    print(f"Prospect dir: {PROSPECT_DIR}")
    print(f"Database:     {DB_PATH}")
    if DB_PATH.is_file():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    create_schema(conn)

    print("[+] Loading Point Streak CSV exports...")
    load_csv_batters(conn, PROSPECT_DIR / "batters.csv")
    load_csv_pitchers(conn, PROSPECT_DIR / "pitchers.csv")
    load_csv_players(conn, PROSPECT_DIR / "players.csv")
    sched = PROSPECT_DIR / "prospect_schedule_all_seasons.csv"
    load_csv_games(conn, sched)

    print("[+] Parsing Presto boxscore XML...")
    xml_files = sorted(PROSPECT_DIR.rglob("boxscore_*.xml"))
    print(f"    {len(xml_files)} files")
    for i, xf in enumerate(xml_files):
        if i and i % 500 == 0:
            conn.commit()
            print(f"    ... {i}")
        parse_presto_boxscore(xf, conn)
    conn.commit()

    print("[+] season_id_to_label...")
    populate_season_id_to_label(conn)
    conn.close()
    print("[+] Done.")


if __name__ == "__main__":
    main()
