import os
import time
from pathlib import Path
from urllib.parse import urlparse, parse_qs, urljoin

import requests
from bs4 import BeautifulSoup

# ----- CONFIG -----

LEAGUE_ID = "174"

# Any valid scoreboard page for that league that contains the season dropdown.
# You can change the seasonid here if needed; the dropdown itself lists ALL seasons.
SCOREBOARD_URL = f"https://baseball.pointstreak.com/scoreboard.html?leagueid={LEAGUE_ID}&seasonid=34182"

TEXTSTATS_MENU_URL = "https://baseball.pointstreak.com/textstats/menu_teams.html"

# Where to save all txt files
OUTPUT_ROOT = Path("pointstreak_txt_downloads")

# Optional: politeness delay (seconds) between HTTP requests
REQUEST_DELAY = 0.5


# ----- HTTP SESSION -----

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0 Safari/537.36"
})


# ----- HELPERS -----

def get_soup(url, params=None):
    """GET a URL and return a BeautifulSoup object."""
    time.sleep(REQUEST_DELAY)
    resp = session.get(url, params=params)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def extract_season_ids():
    """
    From the scoreboard page, extract all season IDs and their labels
    from the #redirectLeagueSeason <select>.
    Returns a list of dicts: [{seasonid, label, raw_value}, ...]
    """
    print(f"[+] Fetching seasons from {SCOREBOARD_URL}")
    soup = get_soup(SCOREBOARD_URL)

    select = soup.find("select", id="redirectLeagueSeason")
    if not select:
        raise RuntimeError("Could not find <select id='redirectLeagueSeason'> on scoreboard page.")

    seasons = []
    for opt in select.find_all("option"):
        raw_value = opt.get("value", "")
        label = opt.get_text(strip=True)

        # value looks like: "leagueid=174" or "leagueid=174&seasonid=33927"
        qs = parse_qs(raw_value.replace("?", ""))  # just in case
        seasonid_list = qs.get("seasonid")

        if not seasonid_list:
            # This is likely the "- All Seasons -" entry, skip if it has no seasonid
            continue

        seasonid = seasonid_list[0]
        seasons.append({
            "seasonid": seasonid,
            "label": label,
            "raw_value": raw_value,
        })

    print(f"[+] Found {len(seasons)} seasons.")
    for s in seasons:
        print(f"    - {s['label']} (seasonid={s['seasonid']})")
    return seasons


def extract_team_ids_for_season(seasonid):
    """
    For a given seasonid, hit menu_teams.html?seasonid=<id>,
    and extract all team IDs and names.
    Returns list of dicts: [{teamid, name}, ...]
    """
    params = {"seasonid": seasonid}
    print(f"[+] Fetching teams for season {seasonid}")
    soup = get_soup(TEXTSTATS_MENU_URL, params=params)

    teams = []
    # Structure:
    # <div class="menu_item_list">
    #   <ul>
    #     <a href="?seasonid=33927&teamid=163527"><li>Charleston Dirty Birds</li></a>
    #     ...
    #   </ul>
    # </div>
    for a in soup.select("div.menu_item_list a[href]"):
        href = a.get("href", "")
        qs = parse_qs(urlparse(href).query)
        teamid_list = qs.get("teamid")
        if not teamid_list:
            continue
        teamid = teamid_list[0]
        name = a.get_text(strip=True)
        teams.append({"teamid": teamid, "name": name})

    print(f"    Found {len(teams)} teams for season {seasonid}.")
    for t in teams:
        print(f"      - {t['name']} (teamid={t['teamid']})")

    return teams


def extract_download_links_for_team(seasonid, teamid):
    """
    For a given seasonid and teamid, hit menu_teams.html?seasonid=...&teamid=...
    and extract all .txt download links in <td class="downloads">.
    Returns a list of absolute URLs.
    """
    params = {"seasonid": seasonid, "teamid": teamid}
    print(f"[+] Fetching downloads for season {seasonid}, team {teamid}")
    soup = get_soup(TEXTSTATS_MENU_URL, params=params)

    links = []
    for td in soup.select("td.downloads"):
        a = td.find("a", href=True)
        if not a:
            continue
        href = a["href"]
        # Make absolute URL
        file_url = urljoin(TEXTSTATS_MENU_URL, href)
        links.append(file_url)

    print(f"    Found {len(links)} .txt files.")
    for u in links:
        print(f"      - {u}")
    return links


def download_file(url, target_path: Path):
    """Download a single file to target_path."""
    if target_path.exists():
        print(f"      [skip] {target_path} already exists")
        return

    time.sleep(REQUEST_DELAY)
    resp = session.get(url, stream=True)
    resp.raise_for_status()

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    print(f"      [ok] Saved {target_path}")


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    seasons = extract_season_ids()
    if not seasons:
        print("No seasons found; exiting.")
        return

    for season in seasons:
        seasonid = season["seasonid"]
        season_label = season["label"]

        print(f"\n=== Season {season_label} (ID {seasonid}) ===")
        teams = extract_team_ids_for_season(seasonid)

        if not teams:
            print(f"  No teams for season {seasonid}, skipping.")
            continue

        for team in teams:
            teamid = team["teamid"]
            team_name = team["name"]

            print(f"\n  -- Team {team_name} (ID {teamid}) --")
            txt_urls = extract_download_links_for_team(seasonid, teamid)

            if not txt_urls:
                print("    No downloads for this team.")
                continue

            # Folder structure: root/seasonid/teamid/
            team_folder = OUTPUT_ROOT / seasonid / teamid

            for file_url in txt_urls:
                parsed = urlparse(file_url)

                # 1) Try to use the "filename" query parameter if present
                qs = parse_qs(parsed.query)
                filename = qs.get("filename", [None])[0]

                # 2) Fallback: use the last part of the path (e.g. generate_dynamic.html)
                if not filename:
                    filename = os.path.basename(parsed.path) or "download.txt"

                target_path = team_folder / filename
                download_file(file_url, target_path)


if __name__ == "__main__":
    main()
