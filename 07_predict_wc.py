"""
07_predict_wc.py — official pre-kickoff predictions for all 72 World Cup group
fixtures, using the FROZEN v1_poisson model.

Frozen config (locked 2026-06-08, do not retune before the tournament):
    half_life=2.0, friendly_weight=0.5, min_matches=30, rho=-0.08 (Dixon-Coles)

What it does
------------
1. Fits v1 once on all played history (fast sparse engine, same math as 03_model.py).
2. Predicts every fixture in fixtures_upcoming.csv, honouring its `neutral` column
   (host nations USA/Canada/Mexico get the home edge; everyone else is neutral).
3. Appends W/D/L probs + most-likely scoreline to predictions_log.csv with a
   pre-kickoff UTC timestamp. Existing rows are preserved (we APPEND, never
   overwrite — the log is our honesty record).

All 48 WC teams are already in the training data with matching spellings, so no
name mapping is needed (verified 2026-06-08). If that ever changes, unknown teams
are skipped and reported rather than silently dropped.
"""
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

# ---- FROZEN model config ----------------------------------------------------
TRAIN_SINCE, HALF_LIFE, FRIENDLY_W, MIN_MATCHES, MAX_GOALS, RHO = \
    "2010-01-01", 2.0, 0.5, 30, 10, -0.08
MODEL_NAME = "v1_poisson"

# ---- 1. fit the frozen model on all played history --------------------------
df = pd.read_csv("matches_played.csv", parse_dates=["date"])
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
t0 = time.time()
m = PoissonRegressor(alpha=1e-8, fit_intercept=True, solver="newton-cholesky", max_iter=300, tol=1e-8)
m.fit(X, long["goals"].values, sample_weight=long["weight"].values)
b, c = float(m.intercept_), m.coef_
print(f"fitted v1_poisson: {k} teams, ref {ref.date()}, home edge x{np.exp(c[0]):.2f}, "
      f"rho={RHO}  ({time.time()-t0:.1f}s)")


def predict(h, a, neutral):
    if h not in idx or a not in idx:
        return None
    lh = float(np.exp(b + (0 if neutral else 1) * c[0] + c[1 + idx[h]] + c[1 + k + idx[a]]))
    la = float(np.exp(b + c[1 + idx[a]] + c[1 + k + idx[h]]))
    hp = poisson.pmf(np.arange(MAX_GOALS + 1), lh)
    ap = poisson.pmf(np.arange(MAX_GOALS + 1), la)
    grid = np.outer(hp, ap)
    if RHO != 0.0:                                    # Dixon-Coles low-score correction
        grid[0, 0] *= max(1.0 - lh * la * RHO, 1e-10)
        grid[0, 1] *= 1.0 + lh * RHO
        grid[1, 0] *= 1.0 + la * RHO
        grid[1, 1] *= max(1.0 - RHO, 1e-10)
    grid /= grid.sum()
    ph = float(np.tril(grid, -1).sum()); pa = float(np.triu(grid, 1).sum()); pdr = float(np.trace(grid))
    i, j = np.unravel_index(grid.argmax(), grid.shape)
    return ph, pdr, pa, f"{int(i)}-{int(j)}"


# ---- 2. predict every fixture ----------------------------------------------
fx = pd.read_csv("fixtures_upcoming.csv")
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
new_rows, skipped = [], []
print(f"\n{'date':<11}{'match':<34}{'H/D/A':>18}{'pick':>6}{'ML':>6}")
for _, row in fx.iterrows():
    h, a, neu = row["home_team"], row["away_team"], bool(row["neutral"])
    res = predict(h, a, neu)
    if res is None:
        skipped.append(f"{h} v {a}")
        continue
    ph, pdr, pa, ml = res
    pick = ["home", "draw", "away"][int(np.argmax([ph, pdr, pa]))]
    new_rows.append({"timestamp_utc": now, "date": row["date"], "home_team": h, "away_team": a,
                     "neutral": neu, "p_home": round(ph, 3), "p_draw": round(pdr, 3),
                     "p_away": round(pa, 3), "pick": pick, "model": MODEL_NAME,
                     "ml_score": ml, "home_score": "", "away_score": "", "result": ""})
    print(f"{row['date']:<11}{h+' v '+a:<34}{f'{ph:.0%}/{pdr:.0%}/{pa:.0%}':>18}{pick:>6}{ml:>6}")

# ---- 3. APPEND to predictions_log.csv (preserve existing rows) ---------------
log = pd.read_csv("predictions_log.csv")
combined = pd.concat([log, pd.DataFrame(new_rows)], ignore_index=True)
combined.to_csv("predictions_log.csv", index=False)
print(f"\nappended {len(new_rows)} WC predictions to predictions_log.csv "
      f"(log now {len(combined)} rows)")
if skipped:
    print(f"SKIPPED (team not in model): {skipped}")
