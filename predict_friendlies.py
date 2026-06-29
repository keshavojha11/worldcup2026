"""
predict_friendlies.py — run the v1 Poisson model over the Jun 5-7 warm-up
friendlies. Uses the SAME fast sparse engine as 05_backtest.py.

Integrity note: matches_played.csv ends 2026-06-02, so none of these fixtures
are in the training data -> no leakage. The Jun 5-6 + Jun 7-morning games have
already kicked off, so their predictions here are RETROSPECTIVE (illustration
only, NOT written to predictions_log.csv). Only still-upcoming games may be
logged for real, before kickoff.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

TRAIN_SINCE, HALF_LIFE, FRIENDLY_W, MIN_MATCHES, MAX_GOALS = "2010-01-01", 2.0, 0.5, 30, 10

# fixture-name -> training-data name (matches_played.csv spellings)
NAME = {
    "Czechia": "Czech Republic",
    "USA": "United States",
    "Bosnia": "Bosnia and Herzegovina",
    "Curacao": "Curaçao",
    "Congo DR": "DR Congo",
}
def tr(name): return NAME.get(name, name)

# ---- fit the model once on all played history (fast sparse engine) -----------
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
ai = long["attack"].map(idx).values
di = long["defense"].map(idx).values
r = np.arange(n)
atk = sparse.csr_matrix((np.ones(n), (r, ai)), shape=(n, k))
dfn = sparse.csr_matrix((np.ones(n), (r, di)), shape=(n, k))
ish = sparse.csr_matrix(long["is_home"].values.reshape(-1, 1))
X = sparse.hstack([ish, atk, dfn]).tocsr()
m = PoissonRegressor(alpha=1e-8, fit_intercept=True, solver="newton-cholesky", max_iter=300, tol=1e-8)
m.fit(X, long["goals"].values, sample_weight=long["weight"].values)
b, c = float(m.intercept_), m.coef_


def predict(h, a, neutral):
    H, A = tr(h), tr(a)
    if H not in idx or A not in idx:
        missing = [t for t, T in ((h, H), (a, A)) if T not in idx]
        return None, missing
    lh = np.exp(b + (0 if neutral else 1) * c[0] + c[1 + idx[H]] + c[1 + k + idx[A]])
    la = np.exp(b + c[1 + idx[A]] + c[1 + k + idx[H]])
    hp = poisson.pmf(np.arange(MAX_GOALS + 1), lh)
    ap = poisson.pmf(np.arange(MAX_GOALS + 1), la)
    grid = np.outer(hp, ap); grid /= grid.sum()
    ph = float(np.tril(grid, -1).sum()); pa = float(np.triu(grid, 1).sum()); pdr = float(np.trace(grid))
    i, j = np.unravel_index(grid.argmax(), grid.shape)
    return {"p_home": ph, "p_draw": pdr, "p_away": pa, "xg_home": float(lh),
            "xg_away": float(la), "ml": (int(i), int(j))}, None


fx = pd.read_csv("friendlies_upcoming.csv")
fx = fx[fx["date"].isin(["2026-06-08", "2026-06-09", "2026-06-10"])]
print(f"model: {len(keep)} teams, ref {ref.date()}, home edge x{np.exp(c[0]):.2f}\n")
print(f"{'date':<11}{'match':<34}{'H/D/A':>20}{'xG':>12}  ML")
for _, row in fx.iterrows():
    res, missing = predict(row["home_team"], row["away_team"], neutral=False)
    label = f"{row['home_team']} v {row['away_team']}"
    if res is None:
        print(f"{row['date']:<11}{label:<34}{'(no rating: ' + ', '.join(missing) + ')':>20}")
        continue
    hda = f"{res['p_home']:.0%}/{res['p_draw']:.0%}/{res['p_away']:.0%}"
    xg = f"{res['xg_home']:.1f}-{res['xg_away']:.1f}"
    print(f"{row['date']:<11}{label:<34}{hda:>20}{xg:>12}  {res['ml'][0]}-{res['ml'][1]}")
