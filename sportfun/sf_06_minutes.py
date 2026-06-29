"""
sf_06_minutes.py — v1 player layer, step 1: EXPECTED-MINUTES projection.

The back-test (sf_05) showed availability/minutes is the single biggest lever for
SR points — bigger than any scoring-form signal. This module builds the minutes
estimator and validates it beats naive minute baselines, walk-forward, no leakage.

History-first design (user decision, ses11): no external XI feed. Expected minutes
come from a player's own observed start pattern, shrunk toward a position base for
small samples. A predicted-XI input can override `p_start` later (live 2026).

Estimator (for player p, conditional on appearing):
    p_start* = (starts + A*pos_start_rate) / (apps + A)        # shrunk start prob
    E[min]   = p_start* * mean_min_when_started
             + (1 - p_start*) * mean_min_when_subbed           # conditional minutes
Cold start (no prior apps): position-group means.

Baselines: B_last (most recent prior minutes), B_cum (cumulative mean minutes).
Metric: MAE of predicted vs actual minutes (players with >=1 prior appearance).

Run:  python3 sportfun/sf_06_minutes.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "sr_player_match.csv")
A = 4.0   # shrinkage pseudo-count for start-rate (≈ 4 phantom matches at pos base)


def project_minutes(hist, players):
    """VALIDATED v1 estimator (ses11): E[minutes] = player's cumulative-mean prior
    minutes; cold-start -> position-group mean. Beat the structured start-rate ×
    conditional-minutes decomposition (MAE 18.31 vs 19.43) and a shrink-to-position
    variant (no real gain). Kept deliberately simple. A predicted-XI feed can later
    override the WHO-plays-at-all gap, which is where the residual error lives.
    Returns a Series indexed like `players` of expected minutes."""
    cum = hist.groupby("player")["minutes"].mean()
    posm = hist.groupby("pos")["minutes"].mean()
    gm = hist["minutes"].mean()
    return players.apply(
        lambda r: cum.get(r["player"], posm.get(r["pos"], gm)), axis=1)


def expected_minutes(hist, players):
    """Project E[minutes] for each appearing player from history only."""
    # position bases
    pos = hist.groupby("pos")
    pos_start = pos["started"].mean()
    started_h = hist[hist["started"]]
    subbed_h = hist[~hist["started"]]
    pos_min_start = started_h.groupby("pos")["minutes"].mean()
    pos_min_sub = subbed_h.groupby("pos")["minutes"].mean()
    g_min_start = started_h["minutes"].mean()
    g_min_sub = subbed_h["minutes"].mean() if len(subbed_h) else 20.0

    # per-player history
    pg = hist.groupby("player")
    apps = pg.size()
    starts = pg["started"].sum()
    p_min_start = started_h.groupby("player")["minutes"].mean()
    p_min_sub = subbed_h.groupby("player")["minutes"].mean()
    last_min = hist.sort_values("date").groupby("player")["minutes"].last()
    cum_min = pg["minutes"].mean()

    out = []
    for _, r in players.iterrows():
        pl, po = r["player"], r["pos"]
        ps_base = pos_start.get(po, 0.5)
        ms = pos_min_start.get(po, g_min_start)
        msub = pos_min_sub.get(po, g_min_sub)
        n = int(apps.get(pl, 0))
        if n == 0:                          # cold start -> position bases
            est = ps_base * ms + (1 - ps_base) * msub
            out.append((pl, est, np.nan, np.nan, r["minutes"]))
            continue
        p_start = (starts.get(pl, 0) + A * ps_base) / (n + A)
        mstart = p_min_start.get(pl, ms) if not np.isnan(p_min_start.get(pl, np.nan)) else ms
        msb = p_min_sub.get(pl, msub) if not np.isnan(p_min_sub.get(pl, np.nan)) else msub
        est = p_start * mstart + (1 - p_start) * msb
        out.append((pl, est, last_min.get(pl, np.nan), cum_min.get(pl, np.nan), r["minutes"]))
    return pd.DataFrame(out, columns=["player", "model", "B_last", "B_cum", "actual"])


def main():
    df = pd.read_csv(DATA).sort_values("date").reset_index(drop=True)
    dates = sorted(df["date"].unique())
    rows = []
    for d in dates[1:]:
        hist = df[df["date"] < d]
        today = df[df["date"] == d]
        if hist.empty:
            continue
        proj = expected_minutes(hist, today)
        proj = proj.dropna(subset=["B_cum"])      # players with >=1 prior appearance
        rows.append(proj)
    allp = pd.concat(rows, ignore_index=True)

    mae = {c: (allp[c] - allp["actual"]).abs().mean() for c in ["model", "B_last", "B_cum"]}
    bias = {c: (allp[c] - allp["actual"]).mean() for c in ["model", "B_last", "B_cum"]}
    print("=" * 60)
    print("EXPECTED-MINUTES validation — walk-forward, %d player-matches" % len(allp))
    print("(players with >=1 prior appearance; conditional on appearing)")
    print("=" * 60)
    for c, name in [("B_last", "last-match minutes "), ("B_cum", "cumulative mean min"),
                    ("model", "MODEL start-rate×cond")]:
        print(f"  {name}:  MAE={mae[c]:5.2f}   bias={bias[c]:+5.2f}")
    best_base = min(["B_last", "B_cum"], key=lambda c: mae[c])
    impr = (mae[best_base] - mae["model"]) / mae[best_base] * 100
    print(f"\n  model vs best baseline ({best_base}): MAE {mae['model']:.2f} vs "
          f"{mae[best_base]:.2f}  ({impr:+.1f}%)")
    print("  VERDICT:", "model wins -> use for E[min]" if mae["model"] < mae[best_base]
          else "model does NOT beat baseline -> PARK, use " + best_base)
    allp.to_csv(os.path.join(HERE, "data", "minutes_backtest.csv"), index=False)
    print("\nwrote data/minutes_backtest.csv")


if __name__ == "__main__":
    main()
