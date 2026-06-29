"""
09_model_v2.py — v2 model: incremental improvements over v1 Poisson.

IMPROVEMENT #1 (this file): Draw probability correction.
---------------------------------------------------------
Problem diagnosed in Session 6:
  - 110 friendlies in 2026: 29 draws happened, we caught ONLY 1.
  - The independent Poisson model structurally under-predicts draws because
    it assumes home goals and away goals are statistically independent.
  - Dixon-Coles rho=-0.08 only patches the 4 lowest scorelines (0-0, 1-0, 0-1, 1-1).
  - Result: draw probability is systematically too low, especially for evenly-matched
    teams on neutral ground.

The fix (draw calibration layer):
  Step 1 — Fit a logistic regression on PRE-2023 historical data:
             P(draw) = sigmoid(α + β₁·λh + β₂·λa)
           where λh, λa are the Poisson model's expected goals for each team.
           We do NOT use the test window (2023+) to fit this — zero leakage.

  Step 2 — In prediction, replace raw p_draw with the calibrated value:
             p_draw_new  = logistic(α + β₁·λh + β₂·λa)
             p_home_new  = p_home * (1 - p_draw_new) / (p_home + p_away)
             p_away_new  = p_away * (1 - p_draw_new) / (p_home + p_away)

Why logistic on λh and λa?
  - When λh ≈ λa ≈ 1.2 (defensive, balanced): draw probability is high
  - When λh = 2.5, λa = 0.8 (strong favourite): draw probability is low
  - The logistic naturally captures this without hard-coding thresholds

This is ADDITIVE over v1 — v1 code is unchanged, v2 adds a correction layer.
Compare the back-test results: if Brier drops, the fix is real. If not, we revert.
"""

import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import poisson
from scipy.special import expit          # sigmoid = 1/(1+exp(-x))
from sklearn.linear_model import PoissonRegressor, LogisticRegression

# ── shared constants (mirror 05_backtest.py exactly) ─────────────────────────
TRAIN_SINCE      = "2010-01-01"
TEST_START       = "2023-01-01"
TEST_END         = "2026-06-02"
REFIT_FREQ       = "M"
HALF_LIFE_YEARS  = 2.0
FRIENDLY_WEIGHT  = 0.5
MIN_MATCHES      = 30
MAX_GOALS        = 10
RHO              = -0.08    # v1 Dixon-Coles rho (kept as-is in v1 path)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Core model (identical to 05_backtest.py, extended to return λs)
# ─────────────────────────────────────────────────────────────────────────────

def fit_model(train, ref_date, half_life=HALF_LIFE_YEARS,
              friendly_weight=FRIENDLY_WEIGHT, min_matches=MIN_MATCHES):
    """Fit sparse Poisson GLM. Returns (fitted_dict, team_set) or (None, set())."""
    train = train.dropna(subset=["home_score", "away_score"]).copy()
    apps  = pd.concat([train["home_team"], train["away_team"]]).value_counts()
    keep  = sorted(apps[apps >= min_matches].index)
    keepset = set(keep)
    train = train[train["home_team"].isin(keepset) & train["away_team"].isin(keepset)]
    if train.empty:
        return None, set()

    age_yrs = (ref_date - train["date"]).dt.days / 365.25
    weight  = (0.5 ** (age_yrs / half_life) *
               np.where(train["tournament"].eq("Friendly"), friendly_weight, 1.0))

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

    idx = {t: i for i, t in enumerate(keep)}
    k, n = len(keep), len(long)
    r   = np.arange(n)
    atk = sparse.csr_matrix((np.ones(n), (r, long["attack"].map(idx).values)),  shape=(n, k))
    dfn = sparse.csr_matrix((np.ones(n), (r, long["defense"].map(idx).values)), shape=(n, k))
    ish = sparse.csr_matrix(long["is_home"].values.reshape(-1, 1))
    X   = sparse.hstack([ish, atk, dfn]).tocsr()

    m = PoissonRegressor(alpha=1e-8, fit_intercept=True,
                         solver="newton-cholesky", max_iter=300, tol=1e-8)
    m.fit(X, long["goals"].values, sample_weight=long["weight"].values)
    return {"intercept": float(m.intercept_), "coef": m.coef_, "idx": idx, "k": k}, keepset


def lambdas(model, teams, home, away, neutral):
    """Return (λh, λa) — expected goals for each side — or None if unknown teams."""
    if home not in teams or away not in teams:
        return None
    b, c, idx, k = model["intercept"], model["coef"], model["idx"], model["k"]
    lh = float(np.exp(b + (0 if neutral else 1)*c[0] + c[1+idx[home]]   + c[1+k+idx[away]]))
    la = float(np.exp(b                            + c[1+idx[away]]   + c[1+k+idx[home]]))
    return lh, la


def predict_probs(lh, la, rho=RHO):
    """From expected goals → (p_home, p_draw, p_away) via Dixon-Coles Poisson grid."""
    hp = poisson.pmf(np.arange(MAX_GOALS + 1), lh)
    ap = poisson.pmf(np.arange(MAX_GOALS + 1), la)
    grid = np.outer(hp, ap)
    if rho != 0.0:
        grid[0, 0] *= max(1.0 - lh * la * rho, 1e-10)
        grid[0, 1] *= 1.0 + lh * rho
        grid[1, 0] *= 1.0 + la * rho
        grid[1, 1] *= max(1.0 - rho, 1e-10)
    grid /= grid.sum()
    p_home = float(np.tril(grid, -1).sum())
    p_away = float(np.triu(grid,  1).sum())
    p_draw = float(np.trace(grid))
    return p_home, p_draw, p_away


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Draw calibration layer (the new piece in v2)
# ─────────────────────────────────────────────────────────────────────────────

def fit_draw_correction(matches):
    """
    Fit a logistic regression: P(draw) = sigmoid(α + β₁·λh + β₂·λa)

    Trained on PRE-2023 competitive + friendly matches where we can compute
    expected goals from a snapshot model. We use a single model snapshot
    (trained up to 2022-12-31) to get λh/λa for all 2019-2022 matches,
    giving us ~4,000 (λh, λa, draw_happened) samples.

    Why logistic on (λh, λa)?
      - λh small + λa small → low-scoring, even → draw likely
      - λh >> λa → dominant home team → draw unlikely
      - The logistic surfaces this without hand-crafted thresholds.

    Returns fitted LogisticRegression object (or None if data insufficient).
    """
    CALIB_TRAIN_END  = "2018-12-31"   # train Poisson model up to here
    CALIB_SAMPLE_END = "2022-12-31"   # get draw labels from this window

    calib_train  = matches[matches["date"] <= CALIB_TRAIN_END]
    calib_sample = matches[(matches["date"] > CALIB_TRAIN_END) &
                           (matches["date"] <= CALIB_SAMPLE_END)].copy()
    calib_sample = calib_sample.dropna(subset=["home_score", "away_score"])

    ref = pd.Timestamp(CALIB_TRAIN_END)
    snap_model, snap_teams = fit_model(calib_train, ref)
    if snap_model is None:
        return None

    rows = []
    for _, m in calib_sample.iterrows():
        res = lambdas(snap_model, snap_teams, m["home_team"], m["away_team"], bool(m["neutral"]))
        if res is None:
            continue
        lh, la = res
        draw_happened = 1 if m["home_score"] == m["away_score"] else 0
        rows.append({"lh": lh, "la": la, "draw": draw_happened})

    if len(rows) < 200:
        print(f"  [draw-calib] only {len(rows)} samples — skipping correction")
        return None

    df = pd.DataFrame(rows)
    X  = df[["lh", "la"]].values
    y  = df["draw"].values

    clf = LogisticRegression(C=1.0, fit_intercept=True, max_iter=1000, solver="lbfgs")
    clf.fit(X, y)

    # Sanity check: what does the correction predict for typical values?
    test_cases = [(1.2, 1.2), (1.5, 1.0), (2.5, 0.8), (3.0, 0.5)]
    print("  [draw-calib] correction sanity check (λh, λa → P(draw)):")
    for lh_t, la_t in test_cases:
        p = clf.predict_proba([[lh_t, la_t]])[0][1]
        print(f"    λh={lh_t:.1f}, λa={la_t:.1f} → P(draw) = {p:.3f}")

    raw_draw_rate = y.mean()
    predicted_avg = clf.predict_proba(X)[:, 1].mean()
    print(f"  [draw-calib] trained on {len(df)} matches "
          f"| raw draw rate: {raw_draw_rate:.3f} "
          f"| avg corrected draw: {predicted_avg:.3f}")
    return clf


def apply_draw_correction(clf, lh, la, p_home, p_draw, p_away):
    """
    Replace raw p_draw with logistic-corrected value.
    Redistribute the delta proportionally between p_home and p_away.
    """
    if clf is None:
        return p_home, p_draw, p_away

    p_draw_new = float(clf.predict_proba([[lh, la]])[0][1])

    # If correction barely changes anything, skip (avoids divide-by-zero edge cases)
    remainder = p_home + p_away
    if remainder < 1e-9:
        return p_home, p_draw_new, p_away

    # Scale p_home and p_away so they sum to (1 - p_draw_new)
    scale      = (1.0 - p_draw_new) / remainder
    p_home_new = p_home * scale
    p_away_new = p_away * scale

    return p_home_new, p_draw_new, p_away_new


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Scoring helpers (same as 05_backtest.py)
# ─────────────────────────────────────────────────────────────────────────────

def outcome_vec(hs, as_):
    if hs > as_:  return np.array([1., 0., 0.])
    if hs == as_: return np.array([0., 1., 0.])
    return np.array([0., 0., 1.])

def brier(p, o):   return float(np.sum((p - o) ** 2))
def rps(p, o):
    cp, co = np.cumsum(p), np.cumsum(o)
    return float(np.sum((cp[:-1] - co[:-1]) ** 2) / (len(p) - 1))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Walk-forward back-test (runs v1 AND v2 side-by-side)
# ─────────────────────────────────────────────────────────────────────────────

def run_comparison_backtest(matches, draw_clf, verbose=True):
    """
    Walk-forward back-test producing side-by-side v1 vs v2 predictions.

    v1: standard Poisson + fixed rho=-0.08 Dixon-Coles
    v2: same base model + draw calibration layer on top

    Both use the same underlying model fits — the ONLY difference is whether
    the draw correction is applied. This means any Brier improvement is
    attributable entirely to the draw fix, nothing else.
    """
    test    = matches[(matches["date"] >= TEST_START) &
                      (matches["date"] <= TEST_END)].copy()
    periods = pd.period_range(TEST_START, TEST_END, freq=REFIT_FREQ)

    rows = []
    for period in periods:
        start = period.to_timestamp()
        end   = (period + 1).to_timestamp()
        month_matches = test[(test["date"] >= start) & (test["date"] < end)]
        if month_matches.empty:
            continue

        train = matches[(matches["date"] >= TRAIN_SINCE) & (matches["date"] < start)]
        snap_model, snap_teams = fit_model(train, start)
        if snap_model is None:
            continue

        base_rates = np.vstack([outcome_vec(h, a) for h, a in
                                zip(train["home_score"].dropna(),
                                    train["away_score"].dropna())]).mean(0)

        for _, m in month_matches.iterrows():
            res = lambdas(snap_model, snap_teams,
                          m["home_team"], m["away_team"], bool(m["neutral"]))
            if res is None:
                continue
            lh, la = res

            # v1 probabilities (Dixon-Coles, fixed rho)
            ph1, pd1, pa1 = predict_probs(lh, la, rho=RHO)

            # v2 probabilities (draw correction layer on top of v1)
            ph2, pd2, pa2 = apply_draw_correction(draw_clf, lh, la, ph1, pd1, pa1)

            o = outcome_vec(m["home_score"], m["away_score"])

            rows.append({
                "date":       m["date"],
                "home":       m["home_team"],
                "away":       m["away_team"],
                "tournament": m["tournament"],
                "lh": lh, "la": la,
                # v1
                "v1_ph": ph1, "v1_pd": pd1, "v1_pa": pa1,
                "v1_brier": brier(np.array([ph1, pd1, pa1]), o),
                "v1_hit":   int(np.argmax([ph1, pd1, pa1]) == np.argmax(o)),
                # v2
                "v2_ph": ph2, "v2_pd": pd2, "v2_pa": pa2,
                "v2_brier": brier(np.array([ph2, pd2, pa2]), o),
                "v2_hit":   int(np.argmax([ph2, pd2, pa2]) == np.argmax(o)),
                # shared
                "actual":       "HDA"[int(np.argmax(o))],
                "brier_base":   brier(base_rates, o),
            })

        if verbose:
            print(f"  {period}  trained on {len(train):>5} | predicted {len(month_matches):>3}")

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Summarise and compare
# ─────────────────────────────────────────────────────────────────────────────

def summarise_comparison(res):
    n = len(res)
    print(f"\n{'='*65}")
    print(f"BACK-TEST COMPARISON: v1 vs v2 ({n} OOS predictions)")
    print(f"{'='*65}")
    print(f"{'Metric':<20} {'v1 (current)':>14} {'v2 (draw fix)':>14} {'Δ':>10}")
    print(f"{'-'*65}")

    v1_b  = res["v1_brier"].mean()
    v2_b  = res["v2_brier"].mean()
    base  = res["brier_base"].mean()
    v1_h  = res["v1_hit"].mean()
    v2_h  = res["v2_hit"].mean()

    def delta(a, b, lower_better=True):
        diff = b - a
        pct  = diff / a * 100
        sign = "↓" if (diff < 0 and lower_better) or (diff > 0 and not lower_better) else "↑"
        return f"{sign}{abs(pct):.2f}%"

    print(f"{'Brier (lower=better)':<20} {v1_b:>14.4f} {v2_b:>14.4f} {delta(v1_b, v2_b):>10}")
    print(f"{'Accuracy (higher=better)':<20} {v1_h:>14.1%} {v2_h:>14.1%} {delta(v1_h, v2_h, False):>10}")
    print(f"{'Baseline Brier':<20} {base:>14.4f} {'':>14} {'':>10}")

    # Draw-specific stats
    print(f"\n--- Draw prediction breakdown ---")
    draws_actual  = (res["actual"] == "D").sum()
    v1_draw_picks = (res[["v1_ph","v1_pd","v1_pa"]].idxmax(axis=1) == "v1_pd").sum()
    v2_draw_picks = (res[["v2_ph","v2_pd","v2_pa"]].idxmax(axis=1) == "v2_pd").sum()
    v1_draw_hits  = ((res[["v1_ph","v1_pd","v1_pa"]].idxmax(axis=1) == "v1_pd") &
                     (res["actual"] == "D")).sum()
    v2_draw_hits  = ((res[["v2_ph","v2_pd","v2_pa"]].idxmax(axis=1) == "v2_pd") &
                     (res["actual"] == "D")).sum()

    print(f"  Draws in actual results : {draws_actual}  ({draws_actual/n:.1%})")
    print(f"  v1 drew picks / hits    : {v1_draw_picks} picks → {v1_draw_hits} hits")
    print(f"  v2 draw picks / hits    : {v2_draw_picks} picks → {v2_draw_hits} hits")
    print(f"  avg v1 p_draw           : {res['v1_pd'].mean():.3f}")
    print(f"  avg v2 p_draw           : {res['v2_pd'].mean():.3f}")
    print(f"  actual draw rate        : {draws_actual/n:.3f}")

    # By tournament type
    print(f"\n--- By tournament type ---")
    for t in ["FIFA World Cup qualification", "Friendly", "UEFA Nations League",
              "CONCACAF Nations League", "Copa América", "AFC Asian Cup"]:
        sub = res[res["tournament"] == t]
        if len(sub) < 10:
            continue
        print(f"  {t:<40}  n={len(sub):4d}  "
              f"v1={sub['v1_brier'].mean():.4f}  "
              f"v2={sub['v2_brier'].mean():.4f}  "
              f"Δ={sub['v1_brier'].mean()-sub['v2_brier'].mean():+.4f}")

    # Where did v2 GAIN vs v1?
    gained   = res[res["v2_brier"] < res["v1_brier"]]
    lost     = res[res["v2_brier"] > res["v1_brier"]]
    same     = res[res["v2_brier"] == res["v1_brier"]]
    print(f"\n--- Match-level impact ---")
    print(f"  v2 better  : {len(gained)} matches  avg gain  = {(res.loc[gained.index,'v1_brier']-res.loc[gained.index,'v2_brier']).mean():.4f} Brier")
    print(f"  v2 worse   : {len(lost)}  matches  avg loss  = {(res.loc[lost.index,'v2_brier']-res.loc[lost.index,'v1_brier']).mean():.4f} Brier")
    print(f"  unchanged  : {len(same)}  matches")

    verdict = "✓ IMPROVEMENT" if v2_b < v1_b else "✗ NO IMPROVEMENT — keep v1"
    print(f"\n{'='*65}")
    print(f"  VERDICT: {verdict}")
    if v2_b < v1_b:
        print(f"  Brier improved by {(v1_b - v2_b):.4f} points "
              f"({(v1_b - v2_b)/v1_b*100:.2f}% relative)")
    print(f"{'='*65}\n")

    return res


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading matches...")
    matches = pd.read_csv("matches_played.csv", parse_dates=["date"])
    print(f"  {len(matches)} matches loaded | "
          f"range: {matches['date'].min().date()} → {matches['date'].max().date()}")

    # ── Step 1: Fit draw correction on pre-2023 data ─────────────────────────
    print("\n[Step 1] Fitting draw correction on pre-2023 data...")
    pre2023 = matches[matches["date"] < TEST_START]
    draw_clf = fit_draw_correction(pre2023)

    if draw_clf is None:
        print("  Draw correction could not be fit — running v1 only for comparison.")

    # ── Step 2: Walk-forward back-test (v1 and v2 side by side) ─────────────
    print(f"\n[Step 2] Running walk-forward back-test "
          f"({TEST_START} → {TEST_END}, monthly refits)...")
    res = run_comparison_backtest(matches, draw_clf, verbose=True)

    # ── Step 3: Save & summarise ─────────────────────────────────────────────
    out_path = "backtest_v2_comparison.csv"
    res.to_csv(out_path, index=False)
    print(f"\nPer-match comparison saved → {out_path} ({len(res)} rows)")

    summarise_comparison(res)

    # ── Step 4: Print correction coefficients (for baking into production) ───
    if draw_clf is not None:
        print("Draw correction coefficients (for 03_model.py integration):")
        print(f"  intercept : {draw_clf.intercept_[0]:+.4f}")
        print(f"  coef[lh]  : {draw_clf.coef_[0][0]:+.4f}")
        print(f"  coef[la]  : {draw_clf.coef_[0][1]:+.4f}")
        print(f"  formula   : P(draw) = sigmoid("
              f"{draw_clf.intercept_[0]:+.4f} "
              f"{draw_clf.coef_[0][0]:+.4f}·λh "
              f"{draw_clf.coef_[0][1]:+.4f}·λa)")
