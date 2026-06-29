import pandas as pd
from datetime import datetime, timezone

ranks = pd.read_csv("fifaRank.csv", sep="\t", usecols=["Rank", "Country", "Points"]).dropna(subset=["Rank", "Country"])
pts = dict(zip(ranks["Country"], ranks["Points"]))

# Map team names in fixtures to their names in fifaRank.csv
TEAM_MAPPING = {
    "Cape Verde": "Cabo Verde",
    "Czech Republic": "Czechia",
    "DR Congo": "Congo DR",
    "Ivory Coast": "Côte d'Ivoire",
    "South Korea": "Korea Republic",
    "Turkey": "Türkiye",
    "United States": "USA",
    "Iran": "IR Iran"
}

def lookup(name):
    mapped_name = TEAM_MAPPING.get(name, name)
    if mapped_name in pts:
        return pts[mapped_name]
    close = [c for c in pts if mapped_name.lower() in c.lower() or c.lower() in mapped_name.lower()]
    raise KeyError(f"'{name}' (mapped to '{mapped_name}') not in ranking file. Close matches: {close}")

def predict(home, away, neutral=False, home_adv=60):
    ph, pa = lookup(home), lookup(away)
    delta = (ph - pa) + (0 if neutral else home_adv)
    We = 1 / (1 + 10 ** (-delta / 400))      # home expected score (Elo)
    skew = abs(2 * We - 1)                    # 0 = even, 1 = total mismatch
    p_draw = 0.26 * (1 - skew) + 0.07   # floor so draws stay realistic
    p_draw = min(p_draw, 0.30)
    p_home = (1 - p_draw) * We
    p_away = (1 - p_draw) * (1 - We)
    return p_home, p_draw, p_away

fixtures = [  # home, away, neutral
    ("France", "Ivory Coast", False),
    ("Spain",  "Iraq",        False),
]

now = datetime.now(timezone.utc).isoformat(timespec="seconds")
rows = []
for home, away, neutral in fixtures:
    ph, pd_, pa = predict(home, away, neutral)
    pick = max([(ph, "home"), (pd_, "draw"), (pa, "away")])[1]
    print(f"{home} vs {away}:  H {ph:.0%} | D {pd_:.0%} | A {pa:.0%}  -> pick: {pick}")
    rows.append({"timestamp_utc": now, "date": "2026-06-04", "home_team": home,
                 "away_team": away, "neutral": neutral, "p_home": round(ph, 3),
                 "p_draw": round(pd_, 3), "p_away": round(pa, 3), "pick": pick,
                 "model": "v0_fifa_points", "home_score": "", "away_score": "", "result": ""})

pd.DataFrame(rows).to_csv("predictions_log.csv", index=False)
print("\nsaved predictions_log.csv")