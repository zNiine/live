import sqlite3
from pathlib import Path

DB_PATH = Path("data.db")

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# For classifying player + fetching identity/logs
cur.execute("CREATE INDEX IF NOT EXISTS idx_batters_player ON batters(player_id);")
cur.execute("CREATE INDEX IF NOT EXISTS idx_pitchers_player ON pitchers(player_id);")

cur.execute("""
CREATE INDEX IF NOT EXISTS idx_batters_player_season_date
ON batters(player_id, season, date);
""")
cur.execute("""
CREATE INDEX IF NOT EXISTS idx_pitchers_player_season_date
ON pitchers(player_id, season, date);
""")

# For season-based stats
cur.execute("""
CREATE INDEX IF NOT EXISTS idx_batters_season_player
ON batters(season, player_id);
""")
cur.execute("""
CREATE INDEX IF NOT EXISTS idx_pitchers_season_player
ON pitchers(season, player_id);
""")

# For team-scoped rankings
cur.execute("""
CREATE INDEX IF NOT EXISTS idx_batters_team_season_player
ON batters(team_id, season, player_id);
""")
cur.execute("""
CREATE INDEX IF NOT EXISTS idx_pitchers_team_season_player
ON pitchers(team_id, season, player_id);
""")

conn.commit()
conn.close()

print("Indexes created.")
