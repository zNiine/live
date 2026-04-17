import os
import time
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import requests
from bs4 import BeautifulSoup

# ---------- CONFIG ----------

LEAGUE_ID = "174"

# Any scoreboard URL that contains the season dropdown for this league.
SCOREBOARD_URL = (
    f"https://baseball.pointstreak.com/scoreboard.html?"
    f"leagueid={LEAGUE_ID}&seasonid=34182"
)

TEXTSTATS_MENU_URL = "https://baseball.pointstreak.com/textstats/menu_teams.html"

# Where your existing .txt downloads live
OUTPUT_ROOT = Path("pointstreak_txt_downloads")

# Politeness delay between HTTP requests
REQUEST_DELAY = 0.3


# ---------- HTTP SESSION ----------

session = requests.Session()
session.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    )
})


def get_soup(url, params=None):
    time.sleep(REQUEST_DELAY)
    resp = session.get(url, params=params)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


# ---------- SCRAPING HELPERS ----------

def extract_season_ids():
    """
    From the scoreboard page, extract all season IDs.
    Returns: list of dicts: [{seasonid, label, raw_value}, ...]
    """
    print(f"[+] Fetching seasons from {SCOREBOARD_URL}")
    soup = get_soup(SCOREBOARD_URL)

    select = soup.find("select", id="redirectLeagueSeason")
    if not select:
        raise RuntimeError("Could not find select#redirectLeagueSeason")

    seasons = []
    for opt in select.find_all("option"):
        raw_value = opt.get("value", "")
        label = opt.get_text(strip=True)

        # value looks like: "leagueid=174" or "leagueid=174&seasonid=33927"
        qs = parse_qs(raw_value.replace("?", ""))
        seasonid_list = qs.get("seasonid")
        if not seasonid_list:
            # likely "- All Seasons -"
            continue

        seasonid = seasonid_list[0]
        seasons.append({
            "seasonid": seasonid,
            "label": label,
            "raw_value": raw_value,
        })

    print(f"[+] Found {len(seasons)} seasons in dropdown.")
    return seasons


def extract_team_ids_for_season(seasonid):
    """
    For a given seasonid, hit menu_teams.html?seasonid=<id>,
    and extract all team IDs and names.
    Returns: list[ {teamid, name}, ... ]
    """
    params = {"seasonid": seasonid}
    soup = get_soup(TEXTSTATS_MENU_URL, params=params)

    teams = []
    # <div class="menu_item_list">
    #   <ul>
    #     <a href="?seasonid=33927&teamid=163527"><li>Charleston Dirty Birds</li></a>
    #   ...
    for a in soup.select("div.menu_item_list a[href]"):
        href = a.get("href", "")
        qs = parse_qs(urlparse(href).query)
        teamid_list = qs.get("teamid")
        if not teamid_list:
            continue
        teamid = teamid_list[0]
        name = a.get_text(strip=True)
        teams.append({"teamid": teamid, "name": name})

    return teams


def get_season_header_from_team_page(seasonid, teamid, fallback_label=None):
    """
    For a given (seasonid, teamid), open the team reports page and read:
      <div class="header">
        <h1>Text Stats - Team Reports</h1>
        <h2>ALPB Playoffs 2021</h2>
      </div>
    Returns the text inside that <h2>, or fallback_label if not found.
    """
    params = {"seasonid": seasonid, "teamid": teamid}
    soup = get_soup(TEXTSTATS_MENU_URL, params=params)

    h2 = soup.select_one("div.header h2")
    if h2:
        return h2.get_text(strip=True)
    return fallback_label


# ---------- SANITIZATION & RENAMING ----------

def sanitize_name(name: str) -> str:
    """
    Turn a season/team name into a safe folder name (Windows-safe).
    """
    if not name:
        return "Unknown"

    # Remove/replace characters that are problematic on Windows
    forbidden = '<>:"/\\|?*'
    sanitized = "".join("_" if c in forbidden else c for c in name)
    # Also strip leading/trailing spaces and dots
    sanitized = sanitized.strip().strip(".")
    return sanitized or "Unknown"


def build_mappings():
    """
    Build:
      - seasonid -> season_header_name (from <h2>)
      - teamid   -> team_name (from team list)
    Only used for renaming folders; NO txt downloads.
    """
    seasonid_to_name = {}
    teamid_to_name = {}

    seasons = extract_season_ids()

    for s in seasons:
        seasonid = s["seasonid"]
        fallback_label = s["label"]

        print(f"\n[+] Processing season {seasonid} ({fallback_label})")

        teams = extract_team_ids_for_season(seasonid)
        if not teams:
            print("    No teams found for this season.")
            continue

        # Save team names (global by teamid; OK if reused across seasons)
        for t in teams:
            tid = t["teamid"]
            name = t["name"]
            teamid_to_name[tid] = name

        # Get header once per season (use first team)
        first_team = teams[0]
        header_name = get_season_header_from_team_page(
            seasonid,
            first_team["teamid"],
            fallback_label=fallback_label,
        )
        print(f"    Season header name: {header_name}")
        seasonid_to_name[seasonid] = header_name

    return seasonid_to_name, teamid_to_name


def rename_folders(seasonid_to_name, teamid_to_name):
    """
    Rename folder structure under OUTPUT_ROOT:
      OUTPUT_ROOT/seasonid/teamid  ->  OUTPUT_ROOT/Season Name/Team Name
    using the mappings.
    """
    if not OUTPUT_ROOT.exists():
        print(f"[!] OUTPUT_ROOT '{OUTPUT_ROOT}' does not exist. Nothing to rename.")
        return

    print(f"\n[+] Renaming folders under {OUTPUT_ROOT.resolve()}")

    # Iterate over season directories (currently named by seasonid)
    for season_dir in sorted(OUTPUT_ROOT.iterdir()):
        if not season_dir.is_dir():
            continue

        seasonid = season_dir.name
        if seasonid not in seasonid_to_name:
            print(f"  [skip] Season directory '{season_dir}' has no mapping (seasonid={seasonid})")
            continue

        desired_season_name = sanitize_name(seasonid_to_name[seasonid])
        desired_season_path = OUTPUT_ROOT / desired_season_name

        # Handle possible conflicts: if there's already a folder with that name
        if desired_season_path.exists() and desired_season_path != season_dir:
            desired_season_path = OUTPUT_ROOT / f"{desired_season_name}_{seasonid}"

        # Rename season folder if needed
        if desired_season_path != season_dir:
            print(f"  [season] {season_dir.name} -> {desired_season_path.name}")
            season_dir.rename(desired_season_path)
            season_dir = desired_season_path  # update reference
        else:
            print(f"  [season] Keeping '{season_dir.name}'")

        # Now rename team subfolders inside the (possibly renamed) season folder
        for team_dir in sorted(season_dir.iterdir()):
            if not team_dir.is_dir():
                continue

            teamid = team_dir.name
            if teamid not in teamid_to_name:
                print(f"    [skip] Team directory '{team_dir}' has no mapping (teamid={teamid})")
                continue

            desired_team_name = sanitize_name(teamid_to_name[teamid])
            desired_team_path = season_dir / desired_team_name

            if desired_team_path.exists() and desired_team_path != team_dir:
                desired_team_path = season_dir / f"{desired_team_name}_{teamid}"

            if desired_team_path != team_dir:
                print(f"    [team] {team_dir.name} -> {desired_team_path.name}")
                team_dir.rename(desired_team_path)
            else:
                print(f"    [team] Keeping '{team_dir.name}'")


def main():
    print("[*] Building season/team mappings from Pointstreak (no txt downloads)...")
    seasonid_to_name, teamid_to_name = build_mappings()

    print("\n[*] Season mappings (sample):")
    for sid, name in list(seasonid_to_name.items())[:10]:
        print(f"    seasonid {sid} -> {name}")

    print("\n[*] Team mappings (sample):")
    for tid, name in list(teamid_to_name.items())[:10]:
        print(f"    teamid {tid} -> {name}")

    # *** IMPORTANT ***
    # This will rename directories on disk. Consider backing up first.
    rename_folders(seasonid_to_name, teamid_to_name)


if __name__ == "__main__":
    main()
