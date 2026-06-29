"""
16_calibration.py — live calibration (reliability) check from the logged picks.

THE question of this project: when the model says X%, does it happen ~X% of the
time? This reads every graded v1_poisson prediction, pools the forecasts, and
draws the reliability curve — both as a terminal table (screenshot-ready) and a
PNG (calibration_live.png).

READ-ONLY: never writes to predictions_log.csv. Safe to re-run any time.

Method (why pooling)
--------------------
Each match gives THREE forecast→outcome pairs, not one: p_home paired with
"did home happen? 1/0", and likewise for draw and away. So 13 matches = 39 data
points. At small samples this 3x'ing is what makes a curve readable at all.
We bin those pairs by predicted probability, then compare the bin's MEAN
predicted prob to the ACTUAL frequency it occurred. Perfect calibration = every
point on the 45° diagonal.

Metrics
-------
  Brier  — mean squared error of the probabilities (lower = better; 0 = perfect)
  ECE    — Expected Calibration Error: count-weighted avg |predicted − observed|
           across bins. 0 = perfectly calibrated. This is the headline number.

Usage
-----
    python3 16_calibration.py
"""
import sys

import numpy as np
import pandas as pd

MODEL = "v1_poisson"
FRIENDLY_DATES = {"2026-06-04"}  # noisy warm-ups — excluded from the WC curve
BINS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])


def load_pairs(include_friendlies=False):
    p = pd.read_csv("predictions_log.csv")
    p = p[(p["model"] == MODEL) & p["result"].notna()].copy()
    if not include_friendlies:
        p = p[~p["date"].isin(FRIENDLY_DATES)]
    preds, occ = [], []
    for r in p.itertuples():
        outcomes = {"home": r.p_home, "draw": r.p_draw, "away": r.p_away}
        for name, prob in outcomes.items():
            preds.append(prob)
            occ.append(1 if r.result == name else 0)
    return p, np.array(preds), np.array(occ)


def reliability(preds, occ):
    """Return per-bin (lo, hi, n, mean_pred, observed_freq)."""
    idx = np.clip(np.digitize(preds, BINS) - 1, 0, len(BINS) - 2)
    rows = []
    for b in range(len(BINS) - 1):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        rows.append((BINS[b], BINS[b + 1], n, preds[mask].mean(), occ[mask].mean()))
    return rows


def ece(rows, total):
    return sum(n * abs(mp - of) for _, _, n, mp, of in rows) / total


def ascii_curve(rows):
    """Tiny terminal reliability plot: predicted (x) vs observed (y), 0..100%."""
    H, Wd = 11, 21
    grid = [[" "] * Wd for _ in range(H)]
    for y in range(H):  # diagonal (perfect calibration)
        grid[H - 1 - y][round(y / (H - 1) * (Wd - 1))] = "·"
    for _, _, n, mp, of in rows:
        x = round(mp * (Wd - 1))
        y = round(of * (H - 1))
        grid[H - 1 - y][x] = "●"
    out = []
    for i, row in enumerate(grid):
        label = "100%" if i == 0 else ("  0%" if i == H - 1 else "    ")
        out.append(f"  {label} │" + "".join(row))
    out.append("       └" + "─" * Wd)
    out.append("        0%    predicted    100%   (· = perfect, ● = model)")
    return "\n".join(out)


def save_png(rows, brier, e, n_matches, n_pairs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  (PNG skipped: {exc})")
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="#888", label="perfect calibration")
    mp = [r[3] for r in rows]
    of = [r[4] for r in rows]
    sz = [30 + r[2] * 30 for r in rows]
    ax.scatter(mp, of, s=sz, color="#1f6feb", zorder=3, label="model (size = # picks)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"WC2026 model calibration — v1_poisson\n"
                 f"{n_matches} matches · Brier {brier:.3f} · ECE {e:.3f}  @11_ojha")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("calibration_live.png", dpi=140)
    print("  saved → calibration_live.png")


def main():
    df, preds, occ = load_pairs()
    n_matches = len(df)
    n_pairs = len(preds)

    if n_matches == 0:
        print("\n  No graded WC matches yet — nothing to calibrate.\n")
        return

    rows = reliability(preds, occ)
    brier = float(np.mean((preds - occ) ** 2))
    e = ece(rows, n_pairs)

    print(f"\n  WC2026 CALIBRATION — v1_poisson   @11_ojha")
    print(f"  {n_matches} graded matches · {n_pairs} forecast points")
    print(f"  Brier {brier:.3f}   ECE {e:.3f}   (0 = perfect; lower = better)\n")

    print("   predicted band │  n  │ avg said │ actually │ gap")
    print("  ────────────────┼─────┼──────────┼──────────┼──────")
    for lo, hi, n, mp, of in rows:
        gap = of - mp
        flag = "✓" if abs(gap) <= 0.10 else ("↑" if gap > 0 else "↓")
        print(f"   {lo*100:3.0f}–{hi*100:3.0f}%        │ {n:3d} │  {mp*100:5.1f}%  │"
              f"  {of*100:5.1f}%  │ {flag}{gap*100:+5.1f}")

    print("\n" + ascii_curve(rows))
    print("\n  reading it: ● above the line = model was UNDER-confident there;")
    print("              ● below the line = OVER-confident (said more than happened).")
    if n_matches < 30:
        print(f"\n  ⚠ small sample (n={n_matches}). Treat as directional, not final —")
        print("    the curve firms up as the group stage fills out.")
    print()
    save_png(rows, brier, e, n_matches, n_pairs)
    print()


if __name__ == "__main__":
    main()
