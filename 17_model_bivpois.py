"""
17_model_bivpois.py — bivariate-Poisson candidate, back-tested against frozen v1.

The draw problem, restated
--------------------------
v1 treats home goals and away goals as INDEPENDENT Poissons, then applies the
Dixon-Coles tau (rho=-0.08) to nudge the four lowest scorelines. Independence is
the thing that starves the diagonal: real matches have correlated scorelines
(tight, low-scoring games cluster on the draw line). DC patches 4 cells; it can't
add correlation across the whole grid.

The bivariate Poisson does exactly that, with ONE extra parameter:
    X = X1 + X3   (home goals)
    Y = X2 + X3   (away goals),   X1~Pois(l1), X2~Pois(l2), X3~Pois(l3)
The shared component X3 induces Cov(X,Y)=l3 >= 0 -> mass moves onto the diagonal
(more draws). We keep E[X]=l1+l3=lambda_home and E[Y]=l2+l3=lambda_away, so the
MARGINALS are untouched — we reuse v1's exact GLM fit and change ONLY the joint
coupling. l3=0 collapses back to independent Poisson, so this strictly nests v1.

We parameterise l3 = phi * min(lambda_home, lambda_away), phi in [0,1). That keeps
l1,l2 >= 0 automatically and ties the coupling to the match's scoring level.

The bar
-------
Frozen v1 (independent + DC rho=-0.08) scores Brier 0.4980 on the 3,343-match
walk-forward. A candidate EARNS adoption only if it beats that AND measurably
improves the draw bins — otherwise it gets parked, same as the v2 draw layer did.

READ-ONLY. Touches no logs, changes nothing official. Just prints numbers.
"""
import importlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, ".")
bt = importlib.import_module("05_backtest")   # reuse the trusted harness

MAXG = bt.MAX_GOALS
G = MAXG + 1


# ---------------------------------------------------------------------------
# Bivariate-Poisson scoring (marginals come straight from v1's GLM)
# ---------------------------------------------------------------------------
def get_lambdas(model, home, away, neutral):
    b, c, idx, k = model["intercept"], model["coef"], model["idx"], model["k"]
    lh = np.exp(b + (0 if neutral else 1) * c[0] + c[1 + idx[home]] + c[1 + k + idx[away]])
    la = np.exp(b + c[1 + idx[away]] + c[1 + k + idx[home]])
    return float(lh), float(la)


def bivpois_grid(lh, la, phi):
    """Joint P(home=i, away=j) under the bivariate Poisson with l3=phi*min(lh,la)."""
    l3 = phi * min(lh, la)
    l1, l2 = lh - l3, la - l3
    p1 = poisson.pmf(np.arange(G), l1)
    p2 = poisson.pmf(np.arange(G), l2)
    if l3 <= 1e-12:
        return np.outer(p1, p2)
    p3 = poisson.pmf(np.arange(G), l3)
    grid = np.zeros((G, G))
    for s in range(G):              # marginalise the shared count s
        if p3[s] < 1e-15:
            continue
        grid[s:, s:] += p3[s] * np.outer(p1[:G - s], p2[:G - s])
    return grid


def dc_adjust(grid, lh, la, rho):
    """Optionally layer the Dixon-Coles corner correction on top of any grid."""
    if rho == 0.0:
        return grid
    g = grid.copy()
    g[0, 0] *= max(1.0 - lh * la * rho, 1e-10)
    g[0, 1] *= 1.0 + lh * rho
    g[1, 0] *= 1.0 + la * rho
    g[1, 1] *= max(1.0 - rho, 1e-10)
    return g


def probs_bivpois(model, teams, home, away, neutral, phi, rho=0.0):
    if home not in teams or away not in teams:
        return None
    lh, la = get_lambdas(model, home, away, neutral)
    grid = dc_adjust(bivpois_grid(lh, la, phi), lh, la, rho)
    grid = grid / grid.sum()
    return (float(np.tril(grid, -1).sum()),
            float(np.trace(grid)),
            float(np.triu(grid, 1).sum()))


# ---------------------------------------------------------------------------
# Walk-forward with CACHED monthly fits (fits don't depend on phi/rho, so we
# pay the expensive sparse GLM once and sweep the cheap scoring knobs for free)
# ---------------------------------------------------------------------------
def build_cache(matches):
    test = matches[(matches["date"] >= bt.TEST_START) & (matches["date"] <= bt.TEST_END)].copy()
    periods = pd.period_range(bt.TEST_START, bt.TEST_END, freq=bt.REFIT_FREQ)
    cache = []
    for period in periods:
        start = period.to_timestamp()
        end = (period + 1).to_timestamp()
        month = test[(test["date"] >= start) & (test["date"] < end)]
        if month.empty:
            continue
        train = matches[(matches["date"] >= bt.TRAIN_SINCE) & (matches["date"] < start)]
        model, teams = bt.fit_model(train, start, bt.HALF_LIFE_YEARS,
                                    bt.FRIENDLY_WEIGHT, bt.MIN_MATCHES)
        if model is None:
            continue
        cache.append((model, teams, month))
    return cache


def evaluate(cache, predict_fn):
    """Run one scoring config across the cached fits; return a metrics dict."""
    briers, draw_briers, hits = [], [], []
    draw_recall_hits = draw_total = 0   # of actual draws, how many argmax==Draw
    pred_draw_total = pred_draw_correct = 0
    p_draw_sum = n = 0
    for model, teams, month in cache:
        for _, m in month.iterrows():
            probs = predict_fn(model, teams, m["home_team"], m["away_team"], bool(m["neutral"]))
            if probs is None:
                continue
            p = np.array(probs)
            o = bt.outcome_vec(m["home_score"], m["away_score"])
            is_draw = (m["home_score"] == m["away_score"])
            b = bt.brier(p, o)
            briers.append(b)
            hits.append(int(np.argmax(p) == np.argmax(o)))
            p_draw_sum += p[1]
            n += 1
            if is_draw:
                draw_total += 1
                draw_briers.append(b)
                if np.argmax(p) == 1:
                    draw_recall_hits += 1
            if np.argmax(p) == 1:
                pred_draw_total += 1
                if is_draw:
                    pred_draw_correct += 1
    return {
        "n": n,
        "brier": float(np.mean(briers)),
        "draw_brier": float(np.mean(draw_briers)) if draw_briers else float("nan"),
        "acc": float(np.mean(hits)),
        "mean_p_draw": p_draw_sum / n,
        "actual_draw_rate": draw_total / n,
        "draw_recall": draw_recall_hits / draw_total if draw_total else 0.0,
        "draw_precision": pred_draw_correct / pred_draw_total if pred_draw_total else 0.0,
        "n_pred_draw": pred_draw_total,
    }


def main():
    matches = pd.read_csv("matches_played.csv", parse_dates=["date"])
    print(f"loaded {len(matches)} matches | building cached walk-forward fits "
          f"({bt.TEST_START} -> {bt.TEST_END}, refit {bt.REFIT_FREQ}) ...")
    cache = build_cache(matches)
    print(f"cached {len(cache)} monthly fits.\n")

    # --- the bar: frozen v1 (independent Poisson + Dixon-Coles rho=-0.08) ---
    v1 = evaluate(cache, lambda mdl, tm, h, a, ntr:
                  bt.predict_probs(mdl, tm, h, a, ntr, rho=bt.RHO))

    # --- bivariate Poisson, sweep phi (no DC; l3 carries the correlation) ---
    PHIS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
    sweep = []
    for phi in PHIS:
        sweep.append((phi, evaluate(cache, lambda mdl, tm, h, a, ntr, _phi=phi:
                                    probs_bivpois(mdl, tm, h, a, ntr, _phi))))

    def line(tag, r):
        return (f"  {tag:<22}{r['brier']:>9.4f}{r['draw_brier']:>12.4f}"
                f"{r['acc']*100:>8.1f}%{r['mean_p_draw']:>11.3f}"
                f"{r['draw_recall']*100:>10.1f}%{r['draw_precision']*100:>11.1f}%")

    hdr = (f"  {'config':<22}{'Brier':>9}{'Brier|draw':>12}{'acc':>9}"
           f"{'mean pDraw':>11}{'draw rec':>10}{'draw prec':>11}")
    print("=== back-test: frozen v1 vs bivariate-Poisson phi sweep ===")
    print(f"  (n={v1['n']} out-of-sample preds · actual draw rate "
          f"{v1['actual_draw_rate']*100:.1f}%)\n")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    print(line("v1 (indep + DC)  ★bar", v1))
    print()
    best = min(sweep, key=lambda x: x[1]["brier"])
    for phi, r in sweep:
        tag = f"bivpois phi={phi:.2f}"
        star = "  <- best Brier" if (phi, r) == best else ""
        print(line(tag, r) + star)

    # --- best phi, optionally also layering DC on top ---
    bphi = best[0]
    bdc = evaluate(cache, lambda mdl, tm, h, a, ntr:
                   probs_bivpois(mdl, tm, h, a, ntr, bphi, rho=bt.RHO))
    print()
    print(line(f"bivpois phi={bphi:.2f}+DC", bdc))

    # --- verdict ---
    cand = best[1]
    d_brier = (v1["brier"] - cand["brier"]) / v1["brier"] * 100
    d_drawb = (v1["draw_brier"] - cand["draw_brier"]) / v1["draw_brier"] * 100
    print("\n=== verdict ===")
    print(f"  best bivpois (phi={bphi:.2f}):  overall Brier {d_brier:+.2f}% vs v1, "
          f"draw-only Brier {d_drawb:+.2f}% vs v1")
    print(f"  draw recall {v1['draw_recall']*100:.1f}% -> {cand['draw_recall']*100:.1f}%  "
          f"(of actual draws, how often draw was the pick)")
    if cand["brier"] < v1["brier"]:
        print("  ✓ beats the frozen-v1 bar on overall Brier — worth a SHADOW run.")
    else:
        print("  ✗ does NOT beat frozen v1 on overall Brier — park it (honest negative result).")
    print("\n  reminder: frozen v1 stays the official model regardless. Any winner")
    print("  is logged in SHADOW only until the WC ends.\n")


if __name__ == "__main__":
    main()
