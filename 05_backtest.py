"""
05_backtest.py — walk-forward back-test for the v1 Poisson model.

Why this exists
---------------
The project is judged on CALIBRATION ("when I say 80%, it happens ~80% of the
time"). You cannot measure that on a handful of warm-up friendlies — the sample
is far too small. So we replay HISTORY: for every match in a test window we
predict it using ONLY matches that happened before it, then score the prediction
against the real result. Thousands of out-of-sample predictions -> a real Brier
score and a real calibration curve.

No-leakage rule
---------------
To predict a match we may only train on matches strictly BEFORE it. Refitting the
GLM once per match (thousands of fits) is too slow, so we refit periodically
(monthly by default): at the start of each test month we train on everything
before that month, then predict every match in the month. Training data is always
strictly in the past, so there is no leakage.

This file also makes the model's knobs (half-life, friendly weight, min matches)
into FUNCTION ARGUMENTS, so the next step — learning them by minimising Brier —
is just a loop over this back-test. Kills the "magic number" smell.

The fit logic mirrors 03_model.py exactly; only the train/predict split changes.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

# ---- back-test configuration ------------------------------------------------
TEST_START   = "2023-01-01"   # start replaying history here (out-of-sample window)
TEST_END     = "2026-06-02"   # last played date in the data
REFIT_FREQ   = "M"            # refit cadence: "M"=monthly, "Q"=quarterly (period alias)
TRAIN_SINCE  = "2010-01-01"   # ignore very old matches (they decay to ~0 weight)

# ---- model knobs (the very things we want to LEARN later) -------------------
HALF_LIFE_YEARS = 2.0
FRIENDLY_WEIGHT = 0.5
MIN_MATCHES     = 30
MAX_GOALS       = 10
RHO             = -0.08   # Dixon-Coles low-score correction, LEARNED via tune_rho.py


# ---------------------------------------------------------------------------
# Core model: identical math to 03_model.py, just parameterised
# ---------------------------------------------------------------------------
def fit_model(train, ref_date, half_life, friendly_weight, min_matches):
    """Fit the weighted Poisson GLM on `train` (matches strictly before ref_date).

    Same math as 03_model.py, but solved on a SPARSE design with sklearn's
    PoissonRegressor instead of statsmodels' dense GLM -> ~400x faster per fit
    (~0.2s vs ~68s) with identical coefficients. That speed is what makes
    learning the knobs (a loop over this back-test) actually feasible.

    Returns (fitted, set_of_teams), where `fitted` is a dict carrying the
    intercept, coefficient vector, the team->index map and team count `k`.
    Weights are computed relative to ref_date, exactly as production would.
    """
    train = train.dropna(subset=["home_score", "away_score"]).copy()

    # Drop minnow teams: too few games -> unidentifiable rate + quasi-complete
    # separation (one 0-scoring team can blow up the whole intercept; see Day 2).
    apps = pd.concat([train["home_team"], train["away_team"]]).value_counts()
    keep = sorted(apps[apps >= min_matches].index)
    keepset = set(keep)
    train = train[train["home_team"].isin(keepset) & train["away_team"].isin(keepset)]
    if train.empty:
        return None, set()

    age_yrs = (ref_date - train["date"]).dt.days / 365.25
    w_time  = 0.5 ** (age_yrs / half_life)
    w_comp  = np.where(train["tournament"].eq("Friendly"), friendly_weight, 1.0)
    weight  = (w_time * w_comp).values

    # Reshape each match into two scoring-perspective rows (the Day 2 trick).
    home_rows = pd.DataFrame({
        "goals":   train["home_score"].values,
        "attack":  train["home_team"].values,
        "defense": train["away_team"].values,
        "is_home": np.where(train["neutral"].values, 0, 1.0),
        "weight":  weight,
    })
    away_rows = pd.DataFrame({
        "goals":   train["away_score"].values,
        "attack":  train["away_team"].values,
        "defense": train["home_team"].values,
        "is_home": 0.0,
        "weight":  weight,
    })
    long = pd.concat([home_rows, away_rows], ignore_index=True)

    # Sparse design: [is_home | attack one-hot (k) | defense one-hot (k)].
    # The intercept is fit separately, so no column is dropped here.
    idx = {t: i for i, t in enumerate(keep)}
    k   = len(keep)
    n   = len(long)
    ai  = long["attack"].map(idx).values
    di  = long["defense"].map(idx).values
    r   = np.arange(n)
    atk = sparse.csr_matrix((np.ones(n), (r, ai)), shape=(n, k))
    dfn = sparse.csr_matrix((np.ones(n), (r, di)), shape=(n, k))
    ish = sparse.csr_matrix(long["is_home"].values.reshape(-1, 1))
    X   = sparse.hstack([ish, atk, dfn]).tocsr()

    m = PoissonRegressor(alpha=1e-8, fit_intercept=True,
                         solver="newton-cholesky", max_iter=300, tol=1e-8)
    m.fit(X, long["goals"].values, sample_weight=long["weight"].values)

    fitted = {"intercept": float(m.intercept_), "coef": m.coef_, "idx": idx, "k": k}
    return fitted, keepset


def predict_probs(model, teams, home, away, neutral, rho=0.0):
    """Return (p_home, p_draw, p_away) or None if a team is unknown to the model.

    `rho` is the Dixon-Coles low-score correction. The independent-Poisson grid
    slightly UNDER-predicts 0-0 and 1-1 (real tight games are "sticky"); DC fixes
    this by reweighting only the four lowest scorelines, then renormalising.
    rho=0.0 leaves the grid untouched -> identical to the plain Poisson model.
    """
    if home not in teams or away not in teams:
        return None
    b, c, idx, k = model["intercept"], model["coef"], model["idx"], model["k"]
    # log(lambda) = intercept + is_home*coef[0] + attack[scorer] + defense[conceder]
    lh = float(np.exp(b + (0 if neutral else 1) * c[0] + c[1 + idx[home]] + c[1 + k + idx[away]]))
    la = float(np.exp(b + 0 * c[0]                      + c[1 + idx[away]] + c[1 + k + idx[home]]))
    hp = poisson.pmf(np.arange(MAX_GOALS + 1), lh)
    ap = poisson.pmf(np.arange(MAX_GOALS + 1), la)
    grid = np.outer(hp, ap)                   # grid[i, j] = P(home i, away j)
    if rho != 0.0:
        # Dixon-Coles tau: nudge the 4 corners (rho<0 -> more draws). Clip so no
        # cell goes negative for extreme lambdas (keeps it a valid distribution).
        grid[0, 0] *= max(1.0 - lh * la * rho, 1e-10)
        grid[0, 1] *= 1.0 + lh * rho
        grid[1, 0] *= 1.0 + la * rho
        grid[1, 1] *= max(1.0 - rho, 1e-10)
    grid /= grid.sum()                        # renormalise the truncated tail
    p_home = float(np.tril(grid, -1).sum())   # home_goals > away_goals
    p_away = float(np.triu(grid,  1).sum())   # away_goals > home_goals
    p_draw = float(np.trace(grid))
    return p_home, p_draw, p_away


# ---------------------------------------------------------------------------
# Scoring helpers (outcome order is fixed as Home, Draw, Away)
# ---------------------------------------------------------------------------
def outcome_vec(hs, as_):
    """One-hot actual result in [Home, Draw, Away] order."""
    if hs > as_:  return np.array([1.0, 0.0, 0.0])
    if hs == as_: return np.array([0.0, 1.0, 0.0])
    return np.array([0.0, 0.0, 1.0])


def brier(p, o):
    return float(np.sum((p - o) ** 2))            # multiclass Brier, range 0..2


def rps(p, o):
    cp, co = np.cumsum(p), np.cumsum(o)           # ordered (H<D<A) ranked prob score
    return float(np.sum((cp[:-1] - co[:-1]) ** 2) / (len(p) - 1))


def logloss(p, o):
    return float(-np.sum(o * np.log(np.clip(p, 1e-12, 1.0))))


# ---------------------------------------------------------------------------
# The walk-forward back-test
# ---------------------------------------------------------------------------
def run_backtest(matches, half_life=HALF_LIFE_YEARS, friendly_weight=FRIENDLY_WEIGHT,
                 min_matches=MIN_MATCHES, rho=RHO, verbose=True):
    test = matches[(matches["date"] >= TEST_START) & (matches["date"] <= TEST_END)].copy()
    periods = pd.period_range(TEST_START, TEST_END, freq=REFIT_FREQ)

    rows = []
    for period in periods:
        start = period.to_timestamp()
        end   = (period + 1).to_timestamp()
        month_matches = test[(test["date"] >= start) & (test["date"] < end)]
        if month_matches.empty:
            continue

        # Train strictly on the past: [TRAIN_SINCE, start).
        train = matches[(matches["date"] >= TRAIN_SINCE) & (matches["date"] < start)]
        model, teams = fit_model(train, start, half_life, friendly_weight, min_matches)
        if model is None:
            continue

        # Climatology baseline = training-window outcome base rates (no leakage).
        base = np.vstack([outcome_vec(h, a) for h, a in
                          zip(train["home_score"].dropna(), train["away_score"].dropna())]).mean(0)

        for _, m in month_matches.iterrows():
            probs = predict_probs(model, teams, m["home_team"], m["away_team"], bool(m["neutral"]), rho)
            if probs is None:
                continue
            p = np.array(probs)
            o = outcome_vec(m["home_score"], m["away_score"])
            rows.append({
                "date": m["date"], "home": m["home_team"], "away": m["away_team"],
                "tournament": m["tournament"],
                "p_home": p[0], "p_draw": p[1], "p_away": p[2],
                "actual": "HDA"[int(np.argmax(o))],
                "brier": brier(p, o), "rps": rps(p, o), "logloss": logloss(p, o),
                "hit": int(np.argmax(p) == np.argmax(o)),
                "brier_base": brier(base, o), "rps_base": rps(base, o),
                "logloss_base": logloss(base, o), "hit_base": int(np.argmax(base) == np.argmax(o)),
            })

        if verbose:
            print(f"  {period}  trained on {len(train):>5} matches, "
                  f"predicted {len(month_matches):>3}")

    return pd.DataFrame(rows)


def calibration_table(res, n_bins=10):
    """Pool every (predicted prob, did-it-happen) pair across all 3 classes and
    bin into deciles. A well-calibrated model has predicted ~= observed in each."""
    preds, obs = [], []
    for col, cls in [("p_home", "H"), ("p_draw", "D"), ("p_away", "A")]:
        preds.append(res[col].values)
        obs.append((res["actual"] == cls).astype(float).values)
    preds = np.concatenate(preds)
    obs   = np.concatenate(obs)

    edges = np.linspace(0, 1, n_bins + 1)
    idx   = np.clip(np.digitize(preds, edges) - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        out.append({"bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}",
                    "n": int(mask.sum()),
                    "predicted": float(preds[mask].mean()),
                    "observed": float(obs[mask].mean())})
    return pd.DataFrame(out)


def summarise(res):
    n = len(res)
    print(f"\n=== Back-test summary ({n} out-of-sample predictions, "
          f"{res['date'].min().date()} -> {res['date'].max().date()}) ===")
    print(f"{'metric':<10}{'v1 model':>12}{'climatology':>14}{'improvement':>14}")
    for label, col, base in [("Brier", "brier", "brier_base"),
                             ("RPS", "rps", "rps_base"),
                             ("LogLoss", "logloss", "logloss_base")]:
        m, b = res[col].mean(), res[base].mean()
        print(f"{label:<10}{m:>12.4f}{b:>14.4f}{(b - m) / b * 100:>13.1f}%")
    print(f"{'Accuracy':<10}{res['hit'].mean():>12.1%}{res['hit_base'].mean():>14.1%}")

    print("\n=== Calibration (pooled over H/D/A, by predicted-probability decile) ===")
    print(f"{'bin':<12}{'n':>7}{'predicted':>12}{'observed':>12}")
    for _, r in calibration_table(res).iterrows():
        print(f"{r['bin']:<12}{int(r['n']):>7}{r['predicted']:>12.3f}{r['observed']:>12.3f}")


if __name__ == "__main__":
    matches = pd.read_csv("matches_played.csv", parse_dates=["date"])
    print(f"loaded {len(matches)} matches | "
          f"back-test window {TEST_START} -> {TEST_END}, refit {REFIT_FREQ}\n")
    res = run_backtest(matches)
    res.to_csv("backtest_predictions.csv", index=False)
    summarise(res)
    print(f"\nper-match predictions written to backtest_predictions.csv ({len(res)} rows)")
