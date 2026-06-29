"""
22_v2_research.py — Phase C: v2 model candidate evaluation (research branch).

Three candidates vs frozen v1_poisson on the 3,343-match walk-forward backtest
(same protocol as 05_backtest.py — train-before-test, monthly refit, no leakage).

  C1: Bivariate Poisson (phi sweep) — does modelling goal correlation beat DC?
  C2: Half-life sensitivity (HL sweep 0.5→3.0) — is HL=2.0 already optimal?
  C3: Hierarchical shrinkage (ridge L2 + min_matches=10) — better minnow coverage?

Pre-registration rule in PREREG_V2.md (written before running this script).
Promote threshold: ΔRPS ≥ 0.003 AND ΔECE ≤ 0 on the common match set.

Baseline (frozen v1, from backtest_predictions.csv):
  n=3343  RPS=0.16318  Brier=0.4980  ECE=0.0134

Outputs: V2_RESEARCH.md  v2_chart_c1.png  v2_chart_c2.png  v2_chart_c3.png
         v2_summary_chart.png

READ-ONLY: frozen model, predictions_log.csv, sportfun/ — untouched.
"""
import importlib
import os
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

# ── Metric functions from 18_evaluate.py — guarantees reconciliation ─────────
_ev  = importlib.import_module("18_evaluate")
_rps = _ev.rps
_bri = _ev.brier
_ll  = _ev.logloss

# ── Walk-forward harness from 05_backtest.py ─────────────────────────────────
bt = importlib.import_module("05_backtest")

# ── Bivariate-Poisson scoring from 17_model_bivpois.py ───────────────────────
_bvp = importlib.import_module("17_model_bivpois")

PREREG_PATH  = "PREREG_V2.md"
V2_REPORT    = "V2_RESEARCH.md"
PROMOTE_DRPS = 0.003     # pre-registered promote threshold (ΔRPS on common set)
PROMOTE_ECE  = 0.0       # ECE must not increase (ΔECE ≤ 0)
MINNOW_ECE_OK = 0.05     # acceptable minnow-specific ECE for C3 expanded set

# Frozen v1 stats from backtest_predictions.csv (used for comparison in report)
V1_RPS   = 0.16318
V1_BRIER = 0.4980
V1_ECE   = 0.0134
V1_N     = 3343


# ─────────────────────────────────────────────────────────────────────────────
# Helper: fit model with configurable alpha (L2 regularisation)
# Identical math to bt.fit_model; only `alpha` differs.
# ─────────────────────────────────────────────────────────────────────────────
def fit_model_custom(train, ref_date, half_life, friendly_weight, min_matches,
                     alpha=1e-8):
    train = train.dropna(subset=["home_score", "away_score"]).copy()
    apps  = pd.concat([train["home_team"], train["away_team"]]).value_counts()
    keep  = sorted(apps[apps >= min_matches].index)
    keepset = set(keep)
    train = train[train["home_team"].isin(keepset) & train["away_team"].isin(keepset)]
    if train.empty:
        return None, set()
    age_yrs = (ref_date - train["date"]).dt.days / 365.25
    w_time  = 0.5 ** (age_yrs / half_life)
    w_comp  = np.where(train["tournament"].eq("Friendly"), friendly_weight, 1.0)
    weight  = (w_time * w_comp).values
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
    ai, di, r = long["attack"].map(idx).values, long["defense"].map(idx).values, np.arange(n)
    atk = sparse.csr_matrix((np.ones(n), (r, ai)), shape=(n, k))
    dfn = sparse.csr_matrix((np.ones(n), (r, di)), shape=(n, k))
    ish = sparse.csr_matrix(long["is_home"].values.reshape(-1, 1))
    X   = sparse.hstack([ish, atk, dfn]).tocsr()
    reg = PoissonRegressor(alpha=alpha, fit_intercept=True,
                           solver="newton-cholesky", max_iter=400, tol=1e-8)
    reg.fit(X, long["goals"].values, sample_weight=long["weight"].values)
    return {"intercept": float(reg.intercept_), "coef": reg.coef_,
            "idx": idx, "k": k}, keepset


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward cache builder
# ─────────────────────────────────────────────────────────────────────────────
def build_cache(matches, half_life=bt.HALF_LIFE_YEARS, min_matches=bt.MIN_MATCHES,
                friendly_weight=bt.FRIENDLY_WEIGHT, alpha=1e-8, label=""):
    test    = matches[(matches["date"] >= bt.TEST_START) &
                      (matches["date"] <= bt.TEST_END)].copy()
    periods = pd.period_range(bt.TEST_START, bt.TEST_END, freq=bt.REFIT_FREQ)
    cache   = []
    for period in periods:
        start = period.to_timestamp()
        end   = (period + 1).to_timestamp()
        month = test[(test["date"] >= start) & (test["date"] < end)]
        if month.empty:
            continue
        train = matches[(matches["date"] >= bt.TRAIN_SINCE) &
                        (matches["date"] < start)]
        # Use custom fitter (identical to bt.fit_model when alpha=1e-8)
        model, teams = fit_model_custom(
            train, start, half_life, friendly_weight, min_matches, alpha)
        if model is None:
            continue
        cache.append((model, teams, month))
    n_m = sum(len(m) for _, _, m in cache)
    print(f"  [{label}] {len(cache)} fits, {n_m} test matches")
    return cache


# ─────────────────────────────────────────────────────────────────────────────
# Evaluate a predict_fn against a cache; return metrics dict + per-match DF
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_cache(cache, predict_fn):
    rows = []
    for model, teams, month_df in cache:
        for _, m in month_df.iterrows():
            probs = predict_fn(model, teams,
                               m["home_team"], m["away_team"], bool(m["neutral"]))
            if probs is None:
                continue
            p   = list(probs)
            act = ("H" if m["home_score"] > m["away_score"]
                   else "D" if m["home_score"] == m["away_score"] else "A")
            o   = [int(act == x) for x in "HDA"]
            rows.append({
                "home":    m["home_team"],
                "away":    m["away_team"],
                "p_home":  p[0], "p_draw": p[1], "p_away": p[2],
                "actual":  act,
                "rps":     _rps(p, o),
                "brier":   _bri(p, o),
                "logloss": _ll(p, o),
            })
    df = pd.DataFrame(rows)
    return build_metrics(df)


def build_metrics(df):
    return {
        "n":       len(df),
        "rps":     float(df["rps"].mean()),
        "brier":   float(df["brier"].mean()),
        "logloss": float(df["logloss"].mean()),
        "ece":     compute_ece(df),
        "df":      df,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────
def compute_ece(df):
    """ECE matching 18_evaluate.py — fixed 0.1-width bins, count-weighted |gap|."""
    bins = np.array([0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001])
    preds, obs = [], []
    for col, cls in [("p_home", "H"), ("p_draw", "D"), ("p_away", "A")]:
        preds.extend(df[col].tolist())
        obs.extend((df["actual"] == cls).astype(int).tolist())
    preds, obs = np.array(preds, float), np.array(obs, float)
    ece, total = 0.0, len(preds)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (preds >= lo) & (preds < hi)
        n = mask.sum()
        if n:
            ece += (n / total) * abs(float(preds[mask].mean()) - float(obs[mask].mean()))
    return ece


def calib_bins(df):
    """Reliability-diagram bins — returns DataFrame with pred/obs/n per decile."""
    bins = np.array([0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001])
    preds, obs = [], []
    for col, cls in [("p_home", "H"), ("p_draw", "D"), ("p_away", "A")]:
        preds.extend(df[col].tolist())
        obs.extend((df["actual"] == cls).astype(int).tolist())
    preds, obs = np.array(preds, float), np.array(obs, float)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (preds >= lo) & (preds < hi)
        n = int(mask.sum())
        if n:
            rows.append({"mid":  (lo + min(hi, 1.)) / 2,
                         "pred": float(preds[mask].mean()),
                         "obs":  float(obs[mask].mean()), "n": n})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Verdict (pre-registered rule from PREREG_V2.md)
# ─────────────────────────────────────────────────────────────────────────────
def verdict(drps, dece):
    if drps >= PROMOTE_DRPS and dece <= PROMOTE_ECE:
        return "PROMOTE"
    if drps >= 0.001:
        return "MARGINAL"
    return "PARK"


def delta_str(drps, dece):
    v = verdict(drps, dece)
    return f"ΔRPS={drps:+.4f}  ΔECE={dece:+.4f}  → {v}"


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────
def plot_calib(calib_v1, calib_cand, cand_label, ece_v1, ece_cand, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect", alpha=0.5)
    ax.plot(calib_v1["pred"], calib_v1["obs"], "o-", color="#1f77b4",
            label=f"v1_poisson (ECE {ece_v1:.4f})", lw=2, ms=5)
    ax.plot(calib_cand["pred"], calib_cand["obs"], "s-", color="#d62728",
            label=f"{cand_label} (ECE {ece_cand:.4f})", lw=2, ms=5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted probability (bin)"); ax.set_ylabel("observed frequency")
    ax.set_title(f"Calibration: v1 vs {cand_label}\n(pooled H/D/A, 0.1-width bins)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_sweep(xs, rpss, best_x, v1_rps, xlabel, title, path, logx=False):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(v1_rps, color="#1f77b4", lw=1.5, ls="--", label=f"v1 baseline RPS {v1_rps:.4f}")
    ax.plot(xs, rpss, "o-", color="#d62728", lw=2, ms=6, label="candidate RPS")
    ax.axvline(best_x, color="#2ca02c", lw=1, ls=":", label=f"best {xlabel}={best_x}")
    ax.set_xlabel(xlabel); ax.set_ylabel("mean RPS  (lower = better)")
    ax.set_title(title); ax.legend(fontsize=9)
    if logx:
        ax.set_xscale("log")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_summary(names, rpss, v1_rps, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#1f77b4"] + ["#2ca02c" if r < v1_rps else "#d62728" for r in rpss[1:]]
    bars = ax.bar(names, rpss, color=colors, alpha=0.85, edgecolor="k", linewidth=0.5)
    ax.axhline(v1_rps, color="#1f77b4", lw=1.5, ls="--", label=f"v1 baseline {v1_rps:.4f}")
    for bar, val in zip(bars, rpss):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.001,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("mean RPS  (lower = better)")
    ax.set_title("Phase C: v2 candidate comparison (walk-forward RPS, n≈3343)")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if not os.path.exists(PREREG_PATH):
        sys.exit(f"ERROR: {PREREG_PATH} not found — write the pre-registration first.")
    print(f"[OK] pre-registration found: {PREREG_PATH}")

    t0 = time.time()
    matches = pd.read_csv("matches_played.csv", parse_dates=["date"])
    print(f"\nLoaded {len(matches)} matches. "
          f"Test window {bt.TEST_START} → {bt.TEST_END}\n")

    report_lines = []
    def emit(s=""):
        print(s)
        report_lines.append(s)

    emit("=" * 72)
    emit("22_v2_research.py — Phase C: v2 model candidate evaluation")
    emit(f"generated {datetime.now().strftime('%Y-%m-%d %H:%M')} local")
    emit("=" * 72)
    emit()
    emit(f"Frozen v1 baseline:  n={V1_N}  RPS={V1_RPS:.5f}  "
         f"Brier={V1_BRIER:.4f}  ECE={V1_ECE:.4f}")
    emit(f"Promote threshold:   ΔRPS ≥ {PROMOTE_DRPS}  AND  ΔECE ≤ 0")
    emit()

    # ── Build the baseline cache (used for C1 and v1 re-evaluation) ──────────
    print("Building baseline cache (HL=2.0, min_matches=30, alpha=1e-8)...")
    cache_v1 = build_cache(matches, label="v1/C1-shared")
    v1_fn    = lambda mdl, tm, h, a, ntr: bt.predict_probs(mdl, tm, h, a, ntr, rho=bt.RHO)
    print("Evaluating v1 baseline on cache...")
    v1 = evaluate_cache(cache_v1, v1_fn)
    print(f"  v1 re-eval: n={v1['n']}  RPS={v1['rps']:.5f}  "
          f"Brier={v1['brier']:.4f}  ECE={v1['ece']:.4f}")
    # v1 pair set — for common-set filtering in C3
    v1_pairs = set(zip(v1["df"]["home"], v1["df"]["away"]))

    # =========================================================================
    # CANDIDATE 1 — Bivariate Poisson (phi sweep, rho=0)
    # =========================================================================
    emit("─" * 72)
    emit("CANDIDATE 1 — Bivariate Poisson  (phi sweep; rho=0 unless noted)")
    emit("─" * 72)
    PHIS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
    c1_sweep = []
    for phi in PHIS:
        fn  = lambda mdl, tm, h, a, ntr, _p=phi: _bvp.probs_bivpois(mdl, tm, h, a, ntr, _p, rho=0.0)
        res = evaluate_cache(cache_v1, fn)
        c1_sweep.append((phi, res))
        emit(f"  phi={phi:.2f}  RPS={res['rps']:.5f}  Brier={res['brier']:.4f}  ECE={res['ece']:.4f}")

    # Best by RPS
    c1_best_phi, c1_best = min(c1_sweep, key=lambda x: x[1]["rps"])

    # Also test best phi + DC on top
    fn_dc = lambda mdl, tm, h, a, ntr: _bvp.probs_bivpois(
        mdl, tm, h, a, ntr, c1_best_phi, rho=bt.RHO)
    c1_best_dc = evaluate_cache(cache_v1, fn_dc)
    emit()
    emit(f"  best phi={c1_best_phi:.2f}       RPS={c1_best['rps']:.5f}  ECE={c1_best['ece']:.4f}")
    emit(f"  best phi={c1_best_phi:.2f} + DC   RPS={c1_best_dc['rps']:.5f}  ECE={c1_best_dc['ece']:.4f}")

    # Pick whichever variant is better
    if c1_best_dc["rps"] < c1_best["rps"]:
        c1_final = c1_best_dc
        c1_tag   = f"BivPois φ={c1_best_phi:.2f}+DC"
    else:
        c1_final = c1_best
        c1_tag   = f"BivPois φ={c1_best_phi:.2f}"

    c1_drps = v1["rps"] - c1_final["rps"]
    c1_dece = c1_final["ece"] - v1["ece"]
    emit()
    emit(f"  CANDIDATE 1 ({c1_tag}): {delta_str(c1_drps, c1_dece)}")

    # Check phi stability: difference between best and ±1 step
    phi_idx = PHIS.index(c1_best_phi)
    neighbours = []
    if phi_idx > 0:
        neighbours.append(c1_sweep[phi_idx - 1][1]["rps"])
    if phi_idx < len(PHIS) - 1:
        neighbours.append(c1_sweep[phi_idx + 1][1]["rps"])
    plateau_range = max(abs(c1_best["rps"] - n) for n in neighbours) if neighbours else 0
    emit(f"  φ stability: best φ={c1_best_phi:.2f} vs neighbours Δ={plateau_range:.5f} "
         f"({'well-defined optimum' if plateau_range > 0.0005 else 'flat plateau — parameter poorly identified'})")
    emit()

    # C1 charts
    c1_phis = [x[0] for x in c1_sweep]
    c1_rpss = [x[1]["rps"] for x in c1_sweep]
    plot_sweep(c1_phis, c1_rpss, c1_best_phi, v1["rps"],
               "φ", "C1: Bivariate Poisson — RPS vs phi sweep",
               "v2_chart_c1_sweep.png")
    plot_calib(calib_bins(v1["df"]), calib_bins(c1_final["df"]),
               c1_tag, v1["ece"], c1_final["ece"], "v2_chart_c1.png")
    emit("  saved v2_chart_c1_sweep.png  v2_chart_c1.png")

    # =========================================================================
    # CANDIDATE 2 — Half-life sensitivity
    # =========================================================================
    emit("─" * 72)
    emit("CANDIDATE 2 — Half-life sensitivity (HL sweep, same predict_fn as v1)")
    emit("─" * 72)
    HLS = [0.5, 1.0, 1.5, 2.0, 3.0]
    c2_sweep = []
    for hl in HLS:
        print(f"  Building C2 cache HL={hl}...")
        cache_hl = build_cache(matches, half_life=hl, label=f"HL={hl}")
        fn  = lambda mdl, tm, h, a, ntr: bt.predict_probs(mdl, tm, h, a, ntr, rho=bt.RHO)
        res = evaluate_cache(cache_hl, fn)
        c2_sweep.append((hl, res))
        emit(f"  HL={hl:.1f}  n={res['n']}  RPS={res['rps']:.5f}  Brier={res['brier']:.4f}  ECE={res['ece']:.4f}")

    c2_best_hl, c2_best = min(c2_sweep, key=lambda x: x[1]["rps"])
    c2_drps = v1["rps"] - c2_best["rps"]
    c2_dece = c2_best["ece"] - v1["ece"]

    # For fair comparison use the re-eval v1 (not the CSV v1 stats)
    emit()
    emit(f"  CANDIDATE 2 (HL={c2_best_hl}): {delta_str(c2_drps, c2_dece)}")
    emit(f"  (v1 uses HL=2.0; HL=2.0 in this sweep: "
         f"RPS={next(r['rps'] for h,r in c2_sweep if h==2.0):.5f})")

    c2_hls  = [x[0] for x in c2_sweep]
    c2_rpss = [x[1]["rps"] for x in c2_sweep]
    plot_sweep(c2_hls, c2_rpss, c2_best_hl, v1["rps"],
               "half-life (years)", "C2: Half-life sensitivity — RPS vs HL sweep",
               "v2_chart_c2.png")
    emit("  saved v2_chart_c2.png")
    emit()

    # =========================================================================
    # CANDIDATE 3 — Hierarchical shrinkage (ridge + min_matches=10)
    # =========================================================================
    emit("─" * 72)
    emit("CANDIDATE 3 — Hierarchical shrinkage (ridge L2, min_matches=10)")
    emit("─" * 72)
    ALPHAS = [0.1, 1.0, 10.0]
    c3_sweep = []
    for alpha in ALPHAS:
        print(f"  Building C3 cache alpha={alpha}, min_matches=10...")
        cache_c3 = build_cache(matches, min_matches=10, alpha=alpha, label=f"α={alpha}")
        fn  = lambda mdl, tm, h, a, ntr: bt.predict_probs(mdl, tm, h, a, ntr, rho=bt.RHO)
        res_all = evaluate_cache(cache_c3, fn)

        # Common set: only matches where v1 also makes a prediction
        mask_common = res_all["df"].apply(
            lambda r: (r["home"], r["away"]) in v1_pairs, axis=1)
        df_common = res_all["df"][mask_common].reset_index(drop=True)
        res_common = build_metrics(df_common)

        # Expanded set: matches C3 covers but v1 doesn't (minnow-team matches)
        df_expanded = res_all["df"][~mask_common].reset_index(drop=True)
        ece_expanded = compute_ece(df_expanded) if len(df_expanded) else float("nan")

        c3_sweep.append({
            "alpha": alpha, "all": res_all, "common": res_common,
            "n_expanded": len(df_expanded), "ece_expanded": ece_expanded,
        })
        emit(f"  α={alpha}  all-n={res_all['n']}  common-n={res_common['n']}")
        emit(f"     common: RPS={res_common['rps']:.5f}  Brier={res_common['brier']:.4f}  ECE={res_common['ece']:.4f}")
        emit(f"     expanded (minnows): n={len(df_expanded)}  ECE={ece_expanded:.4f}")

    # Best by common-set RPS
    c3_best = min(c3_sweep, key=lambda x: x["common"]["rps"])
    c3_best_alpha = c3_best["alpha"]
    c3_drps = v1["rps"] - c3_best["common"]["rps"]
    c3_dece = c3_best["common"]["ece"] - v1["ece"]
    emit()
    emit(f"  CANDIDATE 3 (α={c3_best_alpha}, common set): {delta_str(c3_drps, c3_dece)}")
    emit(f"  Minnow expanded ECE={c3_best['ece_expanded']:.4f}  "
         f"(target < {MINNOW_ECE_OK}:  "
         f"{'OK' if c3_best['ece_expanded'] < MINNOW_ECE_OK else 'FAIL'})")
    emit()

    # C3 calibration chart
    plot_calib(calib_bins(v1["df"]), calib_bins(c3_best["common"]["df"]),
               f"C3 ridge α={c3_best_alpha} (common set)",
               v1["ece"], c3_best["common"]["ece"], "v2_chart_c3.png")
    emit("  saved v2_chart_c3.png")

    # =========================================================================
    # SUMMARY TABLE
    # =========================================================================
    emit()
    emit("=" * 72)
    emit("SUMMARY TABLE  (all vs re-evaluated v1 baseline on common match set)")
    emit("=" * 72)
    emit(f"  {'candidate':<32}{'n':>6}{'RPS':>8}{'ΔRPS':>8}{'Brier':>8}"
         f"{'ECE':>8}{'ΔECE':>8}  verdict")
    emit("  " + "-" * 80)

    def sum_line(label, n, rps, brier, ece):
        drps = v1["rps"] - rps
        dece = ece - v1["ece"]
        v    = verdict(drps, dece)
        return (f"  {label:<32}{n:>6}{rps:>8.5f}{drps:>+8.5f}{brier:>8.4f}"
                f"{ece:>8.4f}{dece:>+8.4f}  {v}")

    emit(sum_line("v1_poisson (baseline ★)",
                  v1["n"], v1["rps"], v1["brier"], v1["ece"]))
    emit(sum_line(c1_tag,
                  c1_final["n"], c1_final["rps"], c1_final["brier"], c1_final["ece"]))
    emit(sum_line(f"C2 HL={c2_best_hl}",
                  c2_best["n"], c2_best["rps"], c2_best["brier"], c2_best["ece"]))
    emit(sum_line(f"C3 ridge α={c3_best_alpha} (common)",
                  c3_best["common"]["n"], c3_best["common"]["rps"],
                  c3_best["common"]["brier"], c3_best["common"]["ece"]))
    emit()

    # Summary bar chart
    names = ["v1 (baseline)", c1_tag[:20], f"C2 HL={c2_best_hl}", f"C3 α={c3_best_alpha}"]
    rpss  = [v1["rps"], c1_final["rps"], c2_best["rps"], c3_best["common"]["rps"]]
    plot_summary(names, rpss, v1["rps"], "v2_summary_chart.png")
    emit("  saved v2_summary_chart.png")

    # =========================================================================
    # PLAIN-ENGLISH VERDICTS
    # =========================================================================
    emit()
    emit("─" * 72)
    emit("VERDICTS (pre-registered rule: ΔRPS ≥ 0.003 AND ΔECE ≤ 0 on common set)")
    emit("─" * 72)
    for tag, drps, dece in [
        (c1_tag, c1_drps, c1_dece),
        (f"C2 HL={c2_best_hl}", c2_drps, c2_dece),
        (f"C3 ridge α={c3_best_alpha}", c3_drps, c3_dece),
    ]:
        v = verdict(drps, dece)
        emit(f"  {tag:<32}  {v}  (ΔRPS={drps:+.5f}, ΔECE={dece:+.5f})")
    emit()
    emit("Nothing goes live until after the WC ends (2026-07-19).")
    emit("Any 'PROMOTE' here = flagged as CANDIDATE-ONLY pending post-WC validation.")

    elapsed = time.time() - t0
    emit()
    emit(f"Elapsed: {elapsed:.0f}s")

    # =========================================================================
    # Write V2_RESEARCH.md
    # =========================================================================
    write_report(report_lines, v1, c1_tag, c1_drps, c1_dece, c1_sweep, c1_best_phi,
                 c2_best_hl, c2_drps, c2_dece, c2_sweep,
                 c3_best_alpha, c3_drps, c3_dece, c3_best)
    print(f"\nWrote {V2_REPORT}")


def write_report(lines, v1, c1_tag, c1_drps, c1_dece, c1_sweep, c1_best_phi,
                 c2_best_hl, c2_drps, c2_dece, c2_sweep,
                 c3_alpha, c3_drps, c3_dece, c3_best):
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M")
    md  = []
    md += [f"# V2_RESEARCH.md — Phase C: v2 candidate evaluation\n",
           f"_Generated by `22_v2_research.py` on {ts}._\n",
           "_READ-ONLY research branch. Frozen v1_poisson and predictions_log.csv "
           "untouched._\n"]

    md += ["\n## Evaluation protocol\n",
           "- Walk-forward, monthly refit, 2023-01-01 → 2026-06-02 (3,343 out-of-sample matches)",
           "- Metrics: `rps()`, `brier()`, `logloss()` imported from `18_evaluate.py`",
           "- Promote threshold (PREREG_V2.md, 2026-06-26): ΔRPS ≥ 0.003 AND ΔECE ≤ 0\n"]

    md += ["\n## Comparison table\n",
           "| candidate | n | RPS | ΔRPS | Brier | ECE | ΔECE | verdict |",
           "|---|---|---|---|---|---|---|---|"]

    def row(name, n, rps, brier, ece, drps=None, dece=None, v="—"):
        dr = f"{drps:+.5f}" if drps is not None else "—"
        de = f"{dece:+.5f}" if dece is not None else "—"
        return f"| {name} | {n} | {rps:.5f} | {dr} | {brier:.4f} | {ece:.4f} | {de} | **{v}** |"

    md += [row("v1_poisson (★ baseline)", v1['n'], v1['rps'], v1['brier'], v1['ece'])]
    md += [row(c1_tag, v1['n'], v1['rps'] - c1_drps, 0,
               v1['ece'] + c1_dece, c1_drps, c1_dece, verdict(c1_drps, c1_dece))]
    md += [row(f"C2 HL={c2_best_hl}", v1['n'],
               v1['rps'] - c2_drps, 0, v1['ece'] + c2_dece,
               c2_drps, c2_dece, verdict(c2_drps, c2_dece))]
    md += [row(f"C3 ridge α={c3_alpha} (common set)",
               c3_best['common']['n'],
               c3_best['common']['rps'], c3_best['common']['brier'],
               c3_best['common']['ece'], c3_drps, c3_dece,
               verdict(c3_drps, c3_dece))]
    md += [""]

    # Phi stability note
    phi_rpss = [r["rps"] for _, r in c1_sweep]
    phi_range = max(phi_rpss) - min(phi_rpss)
    md += ["\n## C1: Bivariate Poisson findings\n",
           f"- Best φ = {c1_best_phi:.2f} (sweep range 0.00–0.30)",
           f"- RPS range across sweep: {phi_range:.5f} "
           f"({'flat plateau — φ poorly identified out-of-sample' if phi_range < 0.001 else 'clear optimum'})",
           "- Charts: `v2_chart_c1_sweep.png` (RPS vs φ), `v2_chart_c1.png` (calibration)\n"]

    hl_rpss = [r["rps"] for _, r in c2_sweep]
    md += ["\n## C2: Half-life sensitivity findings\n",
           f"- Best HL = {c2_best_hl:.1f} years",
           f"- RPS across sweep: {min(hl_rpss):.5f} (best) to {max(hl_rpss):.5f} (worst)",
           f"- v1 uses HL=2.0; RPS at HL=2.0 in this run = "
           f"{next(r['rps'] for h,r in c2_sweep if h==2.0):.5f}",
           "- Chart: `v2_chart_c2.png`\n"]

    md += ["\n## C3: Hierarchical shrinkage findings\n",
           f"- Best α = {c3_alpha}, min_matches=10",
           f"- Common-set n: {c3_best['common']['n']} (same matches as v1)",
           f"- Expanded (minnow-only) n: {c3_best['n_expanded']} new predictions",
           f"- Minnow ECE: {c3_best['ece_expanded']:.4f} "
           f"(target < {MINNOW_ECE_OK}: "
           f"{'OK' if c3_best['ece_expanded'] < MINNOW_ECE_OK else 'FAIL'})",
           "- Chart: `v2_chart_c3.png`\n"]

    md += ["\n## Full terminal output\n", "```"]
    md += lines
    md += ["```\n"]

    open(V2_REPORT, "w").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
