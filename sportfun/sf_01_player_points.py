"""
sf_01_player_points.py — v0 expected-Skill-Rating engine for the Sport.fun
World Cup 2026 contest.

WHAT THIS IS
------------
A first, transparent baseline that turns the FROZEN v1_poisson team model into
per-player and per-team expected Sport.fun points, using ONLY local data:

    goalscorers.csv   -> who takes a team's goals (recency-weighted goal share)
    v1_poisson        -> expected goals for/against each WC fixture (lambda)
    sim_results.csv   -> how deep a team is likely to run (survival weighting)

It deliberately mirrors the main project's philosophy: a v0 that is honest about
what it does and does not yet know. v0 covers the BIG scoring terms:
    * Goals          (50 pts)  -> lambda_for x goal_share
    * Clean sheets   (GK40/DEF30/MID10) -> exp(-lambda_against)
    * Win/draw bonus            -> from match W/D probabilities
What v0 does NOT yet have (needs the Sport.fun pool + a player-stats feed, v1):
    * player POSITIONS and PRICES  -> so clean-sheet/appearance points can't be
      assigned to individuals yet, and we can't optimise points-per-Gold.
    * appearances/minutes, assists, shots, defensive volume, cards.

So v0 outputs two boards:
    sf_player_board.csv  -> attacking value (the part goalscorers.csv can fuel)
    sf_team_board.csv    -> defensive (clean-sheet) + win-bonus value per team

The frozen model is only USED here, never refit/retuned (respects the 06-08 freeze).
"""
import os
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

# ---- paths: data lives in the project root, outputs stay in this folder ------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
def rp(name): return os.path.join(ROOT, name)
def op(name): return os.path.join(HERE, name)

# ---- FROZEN v1_poisson config (locked 2026-06-08, do NOT retune) -------------
TRAIN_SINCE, HALF_LIFE, FRIENDLY_W, MIN_MATCHES, MAX_GOALS, RHO = \
    "2010-01-01", 2.0, 0.5, 30, 10, -0.08

# ---- Sport.fun scoring constants (from the FDF scoring matrix) ----------------
PTS_GOAL = 50
CS_PTS = {"GK": 40, "DEF": 30, "MID": 10, "FWD": 0}   # clean sheet, 45+ mins
# WC win/draw bonus tier is NOT published in the club matrix we have. Default to
# the top tier (30/15) but flag it -- VERIFY against docs.sport.fun/football.
WC_WIN_PTS, WC_DRAW_PTS = 30, 15   # TODO: confirm WC competition tier

# half-life (years) for weighting historical goals toward the current squad
GOAL_HALF_LIFE = 2.0
TODAY = pd.Timestamp("2026-06-12")

# =============================================================================
# 1. Fit the frozen v1_poisson model (same math as 07_predict_wc.py)
# =============================================================================
df = pd.read_csv(rp("matches_played.csv"), parse_dates=["date"])
df = df[df["date"] >= TRAIN_SINCE].dropna(subset=["home_score", "away_score"]).copy()
apps = pd.concat([df["home_team"], df["away_team"]]).value_counts()
keep = sorted(apps[apps >= MIN_MATCHES].index)
keepset = set(keep)
df = df[df["home_team"].isin(keepset) & df["away_team"].isin(keepset)].copy()

ref = df["date"].max()
age = (ref - df["date"]).dt.days / 365.25
w = (0.5 ** (age / HALF_LIFE)) * np.where(df["tournament"].eq("Friendly"), FRIENDLY_W, 1.0)

home = pd.DataFrame({"goals": df["home_score"].values, "attack": df["home_team"].values,
                     "defense": df["away_team"].values,
                     "is_home": np.where(df["neutral"].values, 0, 1.0), "weight": w})
away = pd.DataFrame({"goals": df["away_score"].values, "attack": df["away_team"].values,
                     "defense": df["home_team"].values, "is_home": 0.0, "weight": w})
long = pd.concat([home, away], ignore_index=True)

idx = {t: i for i, t in enumerate(keep)}
k, n = len(keep), len(long)
ai, di = long["attack"].map(idx).values, long["defense"].map(idx).values
r = np.arange(n)
atk = sparse.csr_matrix((np.ones(n), (r, ai)), shape=(n, k))
dfn = sparse.csr_matrix((np.ones(n), (r, di)), shape=(n, k))
ish = sparse.csr_matrix(long["is_home"].values.reshape(-1, 1))
X = sparse.hstack([ish, atk, dfn]).tocsr()
m = PoissonRegressor(alpha=1e-8, fit_intercept=True, solver="newton-cholesky",
                     max_iter=300, tol=1e-8)
m.fit(X, long["goals"].values, sample_weight=long["weight"].values)
b, c = float(m.intercept_), m.coef_
print(f"[model] fitted v1_poisson: {k} teams, ref {ref.date()}, "
      f"home edge x{np.exp(c[0]):.2f}")

def xg(h, a, neutral):
    """Expected goals (lambda) for home and away, frozen model."""
    lh = float(np.exp(b + (0 if neutral else 1) * c[0] + c[1 + idx[h]] + c[1 + k + idx[a]]))
    la = float(np.exp(b + c[1 + idx[a]] + c[1 + k + idx[h]]))
    return lh, la

def wdl(lh, la):
    """W/D/L probabilities from the Dixon-Coles corrected scoreline grid."""
    hp = poisson.pmf(np.arange(MAX_GOALS + 1), lh)
    ap = poisson.pmf(np.arange(MAX_GOALS + 1), la)
    grid = np.outer(hp, ap)
    grid[0, 0] *= max(1.0 - lh * la * RHO, 1e-10)
    grid[0, 1] *= 1.0 + lh * RHO
    grid[1, 0] *= 1.0 + la * RHO
    grid[1, 1] *= max(1.0 - RHO, 1e-10)
    grid /= grid.sum()
    return float(np.tril(grid, -1).sum()), float(np.trace(grid)), float(np.triu(grid, 1).sum())

# =============================================================================
# 2. Per-team group-stage expectations from the 72 fixtures
# =============================================================================
fx = pd.read_csv(rp("fixtures_upcoming.csv"))
wc_teams = sorted(set(fx["home_team"]) | set(fx["away_team"]))
missing_model = [t for t in wc_teams if t not in idx]
if missing_model:
    print(f"[warn] WC teams missing from model (skipped): {missing_model}")

# accumulate per team: expected goals for, expected clean sheets, win/draw bonus
team = {t: {"gf": 0.0, "cs": 0.0, "bonus": 0.0, "games": 0} for t in wc_teams}
for _, row in fx.iterrows():
    h, a, neu = row["home_team"], row["away_team"], bool(row["neutral"])
    if h not in idx or a not in idx:
        continue
    lh, la = xg(h, a, neu)
    ph, pd_, pa = wdl(lh, la)
    # home team
    team[h]["gf"] += lh
    team[h]["cs"] += np.exp(-la)                      # P(opponent scores 0)
    team[h]["bonus"] += ph * WC_WIN_PTS + pd_ * WC_DRAW_PTS
    team[h]["games"] += 1
    # away team
    team[a]["gf"] += la
    team[a]["cs"] += np.exp(-lh)
    team[a]["bonus"] += pa * WC_WIN_PTS + pd_ * WC_DRAW_PTS
    team[a]["games"] += 1

# =============================================================================
# 3. Survival weighting: expected total matches a team plays
# =============================================================================
sim = pd.read_csv(rp("sim_results.csv")).set_index("team")
# 48-team format: 3 group games guaranteed, then KO rounds R32->Final.
ko_cols = ["p_r32", "p_r16", "p_qf", "p_sf", "p_final"]
def exp_total_matches(t):
    if t not in sim.index:
        return 3.0
    return 3.0 + float(sim.loc[t, ko_cols].sum())

# =============================================================================
# 4. Goal share per team from goalscorers.csv (recency-weighted)
# =============================================================================
gs = pd.read_csv(rp("goalscorers.csv"), parse_dates=["date"])
gs = gs[gs["team"].isin(wc_teams)].copy()
gs = gs[~gs["own_goal"].astype(str).str.upper().eq("TRUE")]      # drop own goals
gs["w"] = 0.5 ** (((TODAY - gs["date"]).dt.days / 365.25) / GOAL_HALF_LIFE)
gs["is_pen"] = gs["penalty"].astype(str).str.upper().eq("TRUE")

# weighted goals per (team, scorer) and per team total
team_tot = gs.groupby("team")["w"].sum()
ps = gs.groupby(["team", "scorer"]).agg(
    w_goals=("w", "sum"),
    w_pens=("is_pen", lambda s: (gs.loc[s.index, "w"] * s.values).sum()),
    last_goal=("date", "max"),
    n_goals=("w", "size"),
).reset_index()
ps["goal_share"] = ps.apply(lambda x: x["w_goals"] / team_tot[x["team"]], axis=1)
ps["pen_share_of_self"] = (ps["w_pens"] / ps["w_goals"]).fillna(0)

# keep players with a meaningful recent share (drops one-off historic scorers)
ps = ps[(ps["goal_share"] >= 0.01) & (ps["last_goal"] >= "2023-01-01")].copy()

# =============================================================================
# 5. Player attacking board
# =============================================================================
rows = []
for _, p in ps.iterrows():
    t = p["team"]
    if team[t]["games"] == 0:
        continue
    avg_lf = team[t]["gf"] / team[t]["games"]          # avg expected goals / game
    etm = exp_total_matches(t)
    exp_group_goals = p["goal_share"] * team[t]["gf"]   # over the 3 group games
    exp_tourn_goals = p["goal_share"] * avg_lf * etm    # whole tournament (approx)
    rows.append({
        "scorer": p["scorer"], "team": t,
        "goal_share": round(p["goal_share"], 3),
        "pen_taker": bool(p["pen_share_of_self"] >= 0.5),
        "exp_total_matches": round(etm, 2),
        "exp_group_goals": round(exp_group_goals, 3),
        "group_goal_pts": round(exp_group_goals * PTS_GOAL, 1),
        "tourn_goal_pts": round(exp_tourn_goals * PTS_GOAL, 1),
        "last_goal": p["last_goal"].date().isoformat(),
    })
pb = pd.DataFrame(rows).sort_values("tourn_goal_pts", ascending=False)
pb.to_csv(op("sf_player_board.csv"), index=False)

# =============================================================================
# 6. Team defensive + bonus board
# =============================================================================
trows = []
for t in wc_teams:
    if team[t]["games"] == 0:
        continue
    etm = exp_total_matches(t)
    scale = etm / team[t]["games"]                      # group->tournament scaler
    cs = team[t]["cs"]
    trows.append({
        "team": t, "exp_total_matches": round(etm, 2),
        "exp_group_gf": round(team[t]["gf"], 2),
        "exp_group_cleansheets": round(cs, 2),
        "cs_pts_GK": round(cs * CS_PTS["GK"] * scale, 1),
        "cs_pts_DEF": round(cs * CS_PTS["DEF"] * scale, 1),
        "cs_pts_MID": round(cs * CS_PTS["MID"] * scale, 1),
        "winbonus_pts": round(team[t]["bonus"] * scale, 1),
    })
tb = pd.DataFrame(trows).sort_values("cs_pts_DEF", ascending=False)
tb.to_csv(op("sf_team_board.csv"), index=False)

# =============================================================================
# 7. Report
# =============================================================================
pd.set_option("display.width", 140, "display.max_columns", 20)
print(f"\n[player board] {len(pb)} scorers  ->  sf_player_board.csv")
print("Top 20 attackers by tournament goal points (goal_share x lambda x survival):")
print(pb.head(20).to_string(index=False))
print(f"\n[team board] {len(tb)} teams  ->  sf_team_board.csv")
print("Top 15 defensive sides by tournament clean-sheet value (DEF):")
print(tb.head(15)[["team", "exp_total_matches", "exp_group_cleansheets",
                   "cs_pts_DEF", "winbonus_pts"]].to_string(index=False))
print("\n[note] v0 = attacking (goals) + clean-sheet + win-bonus only. "
      "Positions/prices/minutes/assists/defensive-volume come in v1.")
