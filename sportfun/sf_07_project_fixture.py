"""
sf_07_project_fixture.py — first LIVE WC2026 per-player Sport.fun SR projection.

StatsBomb has no 2026 data, so this assembles projections from what we DO have:
  * frozen v1_poisson team model  -> per-fixture lambda_for / lambda_against (+ W/D/L)
  * goalscorers.csv               -> recency-weighted goal share (attacking points)
  * sr_player_match.csv (WC2022)  -> player POSITION + a per-90 "volume" baseline
                                     (passes/defending/dribbles/assists) + minutes
  * sf_06.project_minutes()       -> validated expected-minutes estimator (ses11)

Per player, per upcoming fixture, expected SR =
    appearance (start=10, minute-gated)
  + position volume per-90 x minutes/90          (the "just playing" points)
  + expected goals x ATTACK_PER_XG               (goal 50 + its shot-on-target 10, +extra SoT)
  + clean sheet  = exp(-lambda_against) x CS[pos] (only if >=45 expected mins)
  + conceded     = CONCEDED[pos] x lambda_against
  + result bonus = (P(win)*WIN + P(draw)*DRAW), halved if <45 expected mins

SCORING verified vs docs.sport.fun (ses12). WC win/draw tier is NOT published; the
only intl comp (Nations League) is 10/5, with a big-match modifier -> 30 when both
teams are elite (OPTA Power Ranking >= 88). We use 10/5 base + 30/15 for both-elite,
proxying "elite" by frozen-model team strength (top ELITE_N). Config below; change
WIN_BASE/DRAW_BASE if the app shows a different WC tier.

HONESTY / assumptions (flagged in output columns):
  * nailed-starter minutes for players with no WC2022 history (min_src='assumed').
  * position from WC2022 where matched, else 'FWD?' for scorers (pos_src).
  * 22 of 48 teams have no WC2022 data -> their defenders/keepers are INVISIBLE until
    the Sport.fun pool (positions for all) is ingested. Reported at the end.
  * goal-share attacking only; assists/defensive volume are positional averages, not
    player-specific. Real positions/salaries arrive with the pool (sf_08 optimizer).
"""
import os, sys, unicodedata
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sf_06_minutes import project_minutes

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
rp = lambda n: os.path.join(ROOT, n)
op = lambda n: os.path.join(HERE, "data", n)

# ---- frozen v1_poisson config (locked 2026-06-08, do NOT retune) -------------
TRAIN_SINCE, HALF_LIFE, FRIENDLY_W, MIN_MATCHES, MAX_GOALS, RHO = \
    "2010-01-01", 2.0, 0.5, 30, 10, -0.08
GOAL_HALF_LIFE = 2.0
TODAY = pd.Timestamp("2026-06-13")

# ---- Sport.fun scoring (verified vs docs.sport.fun, ses12) -------------------
CS_PTS   = {"GK": 40, "DEF": 30, "MID": 10, "FWD": 0}
CONCEDED = {"GK": -5, "DEF": -5, "MID": -3, "FWD": 0}
PTS_GOAL, PTS_SOT = 50, 10
# WC result bonus: best-evidence default (see header). big-match -> 30/15.
WIN_BASE, DRAW_BASE = 10, 5
WIN_BIG,  DRAW_BIG  = 30, 15
ELITE_N = 12                       # top-N model-strength teams treated as OPTA>=88
NAILED_STARTER_MIN = 85.0          # assumed minutes when no WC2022 history

# =============================================================================
# 1. Fit frozen v1_poisson (same math as sf_01 / 07_predict_wc)
# =============================================================================
df = pd.read_csv(rp("matches_played.csv"), parse_dates=["date"])
df = df[df["date"] >= TRAIN_SINCE].dropna(subset=["home_score", "away_score"]).copy()
apps = pd.concat([df["home_team"], df["away_team"]]).value_counts()
keep = sorted(apps[apps >= MIN_MATCHES].index); keepset = set(keep)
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
idx = {t: i for i, t in enumerate(keep)}; k, n = len(keep), len(long)
ai, di = long["attack"].map(idx).values, long["defense"].map(idx).values; r = np.arange(n)
X = sparse.hstack([sparse.csr_matrix(long["is_home"].values.reshape(-1, 1)),
                   sparse.csr_matrix((np.ones(n), (r, ai)), shape=(n, k)),
                   sparse.csr_matrix((np.ones(n), (r, di)), shape=(n, k))]).tocsr()
m = PoissonRegressor(alpha=1e-8, fit_intercept=True, solver="newton-cholesky",
                     max_iter=300, tol=1e-8)
m.fit(X, long["goals"].values, sample_weight=long["weight"].values)
b, c = float(m.intercept_), m.coef_
print(f"[model] {k} teams, ref {ref.date()}, home edge x{np.exp(c[0]):.2f}")

def xg(h, a, neutral):
    lh = float(np.exp(b + (0 if neutral else 1)*c[0] + c[1+idx[h]] + c[1+k+idx[a]]))
    la = float(np.exp(b + c[1+idx[a]] + c[1+k+idx[h]]))
    return lh, la

def wdl(lh, la):
    hp = poisson.pmf(np.arange(MAX_GOALS+1), lh); ap = poisson.pmf(np.arange(MAX_GOALS+1), la)
    g = np.outer(hp, ap)
    g[0,0] *= max(1.0 - lh*la*RHO, 1e-10); g[0,1] *= 1.0 + lh*RHO
    g[1,0] *= 1.0 + la*RHO; g[1,1] *= max(1.0 - RHO, 1e-10); g /= g.sum()
    return float(np.tril(g,-1).sum()), float(np.trace(g)), float(np.triu(g,1).sum())

# team strength (attack - defense coef) -> elite proxy for the big-match modifier
strength = {t: c[1+idx[t]] - c[1+k+idx[t]] for t in keep}
elite = set(sorted(strength, key=strength.get, reverse=True)[:ELITE_N])
print(f"[elite proxy] OPTA>=88 ~ top {ELITE_N} by model strength: {sorted(elite)}")

# =============================================================================
# 2. Name bridge + positions/minutes/volume from WC2022 (sr_player_match)
# =============================================================================
def norm_tokens(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = "".join(ch if (ch.isalnum() or ch == " ") else " " for ch in s)
    return set(t for t in s.split() if len(t) > 1)   # drop 1-char initials

def match_sr(name, team, sr_tok_by_team):
    """Bridge a goalscorers name to a WC2022 lineup name on the same team.
    Iberian/Korean names carry extra/reordered surnames, so match on token-set
    overlap: accept subset either way, or >=2 shared tokens. Returns canon or None."""
    gt = norm_tokens(name)
    if not gt:
        return None
    best, best_n = None, 0
    for canon, st in sr_tok_by_team.get(team, []):
        inter = len(gt & st)
        subset = gt <= st or st <= gt
        score = inter + (1 if subset else 0)
        if (inter >= 2 or (subset and inter >= 1)) and score > best_n:
            best, best_n = canon, score
    return best

sr = pd.read_csv(op("sr_player_match.csv"))
# per-position volume per-90 = residual SR excluding what we model explicitly
model_cols = ["appearance", "goals", "sot", "clean_sheet", "result_bonus", "conceded"]
for cc in model_cols:
    if cc not in sr: sr[cc] = 0.0
sr["vol"] = sr["sr_total"] - sr[model_cols].fillna(0).sum(axis=1)
vol_per90_pos = (sr.groupby("pos").apply(lambda d: 90*d["vol"].sum()/d["minutes"].sum())).to_dict()
# per-player WC2022 position (modal) + expected minutes (validated estimator)
sr_pos = sr.groupby("player")["pos"].agg(lambda s: s.value_counts().index[0])
emins = project_minutes(sr, sr.drop_duplicates("player")[["player", "pos"]]).values
emin_by_player = dict(zip(sr.drop_duplicates("player")["player"], emins))
sr_tok_by_team = {}
for p, t in sr.drop_duplicates(["player","team"])[["player","team"]].values:
    sr_tok_by_team.setdefault(t, []).append((p, norm_tokens(p)))
print(f"[volume per90 by pos] {{ {', '.join(f'{p}:{v:.1f}' for p,v in vol_per90_pos.items())} }}")

# =============================================================================
# 3. Goal share per team from goalscorers.csv (recency-weighted, like sf_01)
# =============================================================================
fx = pd.read_csv(rp("fixtures_upcoming.csv"), parse_dates=["date"])
wc_teams = sorted(set(fx["home_team"]) | set(fx["away_team"]))
gs = pd.read_csv(rp("goalscorers.csv"), parse_dates=["date"])
gs = gs[gs["team"].isin(wc_teams) & ~gs["own_goal"].astype(str).str.upper().eq("TRUE")].copy()
gs["w"] = 0.5 ** (((TODAY - gs["date"]).dt.days/365.25)/GOAL_HALF_LIFE)
team_tot = gs.groupby("team")["w"].sum()
ps = gs.groupby(["team","scorer"]).agg(w_goals=("w","sum"), last=("date","max")).reset_index()
ps["goal_share"] = ps.apply(lambda x: x["w_goals"]/team_tot[x["team"]], axis=1)
ps = ps[(ps["goal_share"] >= 0.01) & (ps["last"] >= "2023-01-01")].copy()

# SoT-per-goal multiplier from WC2022 (each goal = goal+its SoT; plus extra on-target)
sot_per_goal = float(sr["sot"].sum()/PTS_SOT) / max(sr["goals"].sum()/PTS_GOAL, 1)
ATTACK_PER_XG = PTS_GOAL + PTS_SOT * sot_per_goal
print(f"[attack] SoT per goal ~{sot_per_goal:.2f} -> {ATTACK_PER_XG:.1f} pts per expected goal")

# =============================================================================
# 4. Build player universe (union: WC2022 players + recent scorers) per team
# =============================================================================
players = {}   # (team, canon_name) -> dict
def ensure(team, name, pos, min_, pos_src, min_src):
    kk = (team, name)
    if kk not in players:
        players[kk] = dict(team=team, player=name, pos=pos, emin=min_,
                           goal_share=0.0, pos_src=pos_src, min_src=min_src)
    return players[kk]

# 4a. WC2022 players (positions + minutes) for teams in both sr and the WC
for p, t in sr.drop_duplicates(["player","team"])[["player","team"]].values:
    if t in wc_teams:
        ensure(t, p, sr_pos[p], emin_by_player.get(p, NAILED_STARTER_MIN), "wc2022", "wc2022")

# 4b. recent scorers -> attach goal_share; match into WC2022 player if possible
unmatched = []
for _, row in ps.iterrows():
    t, name, share = row["team"], row["scorer"], row["goal_share"]
    canon = match_sr(name, t, sr_tok_by_team)  # name bridge (token-set overlap)
    if canon is not None:
        players[(t, canon)]["goal_share"] += share
    else:
        # new player / team without WC2022 data -> assume attacker, nailed starter
        ensure(t, name, "FWD?", NAILED_STARTER_MIN, "scorer_assumed", "assumed")["goal_share"] += share
        if t in set(sr["team"]):                 # team HAD WC2022 data but name didn't match
            unmatched.append((t, name, round(share, 3)))

pl = pd.DataFrame(players.values())
print(f"[universe] {len(pl)} players across {pl['team'].nunique()} teams "
      f"({(pl['pos_src']=='wc2022').sum()} with WC2022 pos, "
      f"{(pl['pos_src']=='scorer_assumed').sum()} assumed-FWD scorers)")

# =============================================================================
# 5. Project every upcoming (un-played) fixture
# =============================================================================
fx_up = fx[fx["home_score"].isna() & (fx["date"] >= TODAY)].copy()   # genuinely upcoming
rows = []
skipped_teams = set()
for _, g in fx_up.iterrows():
    h, a, neu = g["home_team"], g["away_team"], bool(g["neutral"])
    if h not in idx or a not in idx:
        skipped_teams.update([t for t in (h, a) if t not in idx]); continue
    lh, la = xg(h, a, neu); ph, pdraw, pa = wdl(lh, la)
    big = (h in elite and a in elite)
    win_pts, draw_pts = (WIN_BIG, DRAW_BIG) if big else (WIN_BASE, DRAW_BASE)
    for team, lf, lag, pwin in [(h, lh, la, ph), (a, la, lh, pa)]:
        sub = pl[pl["team"] == team]
        for _, p in sub.iterrows():
            mf = min(p["emin"]/90.0, 1.0); pos = p["pos"].rstrip("?")
            pos = pos if pos in CS_PTS else "FWD"
            appearance = 10.0 * (p["emin"] > 0)                       # nailed-starter
            vol = vol_per90_pos.get(pos, 0.0) * mf
            attack = p["goal_share"] * lf * ATTACK_PER_XG
            cs = np.exp(-lag) * CS_PTS[pos] if p["emin"] >= 45 else 0.0
            conceded = CONCEDED[pos] * lag
            gate = 1.0 if p["emin"] >= 45 else 0.5
            bonus = (pwin*win_pts + pdraw*draw_pts) * gate
            sr_proj = appearance + vol + attack + cs + conceded + bonus
            rows.append(dict(date=g["date"].date().isoformat(), team=team,
                             opponent=a if team == h else h, player=p["player"],
                             pos=pos, exp_min=round(p["emin"],0), goal_share=round(p["goal_share"],3),
                             lam_for=round(lf,2), lam_against=round(lag,2),
                             p_win=round(pwin,2), big_match=big,
                             attack_pts=round(attack,1), cs_pts=round(cs,1),
                             bonus_pts=round(bonus,1), vol_pts=round(vol,1),
                             sr_proj=round(sr_proj,1),
                             pos_src=p["pos_src"], min_src=p["min_src"]))
proj = pd.DataFrame(rows).sort_values(["date","sr_proj"], ascending=[True, False])
out = op("sf_projection_groupstage.csv")
proj.to_csv(out, index=False)

# =============================================================================
# 6. Report + honesty flags
# =============================================================================
print(f"\n[projection] {len(proj)} player-fixture rows across {proj['date'].nunique()} dates -> {out}")
print("\nTop 20 single-fixture SR projections:")
print(proj.head(20)[["date","player","team","pos","exp_min","sr_proj",
                     "attack_pts","cs_pts","bonus_pts","vol_pts","pos_src"]].to_string(index=False))
no_wc = sorted(set(wc_teams) - set(sr["team"]))
print(f"\n[GAP] {len(no_wc)} WC teams have NO WC2022 data (only their scorers are projected, "
      f"as assumed-FWD; defenders/keepers INVISIBLE until the pool lands):\n  {no_wc}")
if skipped_teams:
    print(f"[GAP] teams missing from frozen model (no fixtures projected): {sorted(skipped_teams)}")
if unmatched:
    print(f"\n[name-bridge] {len(unmatched)} recent scorers on WC2022 teams did NOT match a "
          f"WC2022 lineup name (likely new caps; verify a few):")
    for t, nm, sh in sorted(unmatched, key=lambda x:-x[2])[:15]:
        print(f"    {t:16s} {nm:28s} goal_share={sh}")
print("\n[assumptions] nailed-starter minutes for min_src='assumed'; result bonus = "
      f"{WIN_BASE}/{DRAW_BASE} base, {WIN_BIG}/{DRAW_BIG} both-elite. Verify WC tier in-app.")
