"""
sf_05_player_backtest.py — walk-forward back-test of player SR-points projections.

Implements the design pre-registered in sf_05_backtest_PREREG.md. Strict
walk-forward (date d uses only rows with date < d), no leakage. Compares three
dumb baselines (M0 position mean, M1 player cumulative mean, M2 last-3 form)
against the model (M3 shrunk per-90 rate x expected minutes).

PRIMARY metric: mean per-slate (per match-date) Spearman rank-correlation.
SECONDARY: MAE. Plus a decile calibration table for the winner.

Run:  python3 sportfun/sf_05_player_backtest.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "sr_player_match.csv")
K_GRID = [0, 90, 180, 360, 720]      # shrinkage pooling weight (minutes), prereg
K_DEFAULT = 180                       # no-tuning reference value


def projections_for_date(hist, todays_players):
    """Build all model projections for the players appearing on one match-date,
    using ONLY the history (rows strictly before that date)."""
    # position priors from history
    pos_mean = hist.groupby("pos")["sr_total"].mean()
    pos_min_mean = hist.groupby("pos")["minutes"].mean()
    glob_mean = hist["sr_total"].mean()
    glob_min = hist["minutes"].mean()
    # position per-90 rate (sum pts / sum minutes), for shrinkage target
    pos_rate90 = (hist.groupby("pos")["sr_total"].sum()
                  / hist.groupby("pos")["minutes"].sum() * 90.0)

    # per-player history aggregates
    g = hist.groupby("player")
    p_sum_sr = g["sr_total"].sum()
    p_sum_min = g["minutes"].sum()
    p_mean_min = g["minutes"].mean()
    p_cum_mean = g["sr_total"].mean()
    # last-3 form: mean of last <=3 by date
    last3 = (hist.sort_values("date").groupby("player")["sr_total"]
             .apply(lambda s: s.tail(3).mean()))

    rows = []
    for _, r in todays_players.iterrows():
        pl, pos = r["player"], r["pos"]
        posm = pos_mean.get(pos, glob_mean)
        posm_min = pos_min_mean.get(pos, glob_min)
        prate = pos_rate90.get(pos, glob_mean / max(glob_min, 1) * 90.0)

        m0 = posm
        m1 = p_cum_mean.get(pl, posm)
        m2 = last3.get(pl, posm)

        # M3 family: shrunk per-90 rate x expected minutes, one column per k
        emin = p_mean_min.get(pl, posm_min)
        smin = p_sum_min.get(pl, 0.0)
        ssr = p_sum_sr.get(pl, 0.0)
        raw_rate = (90.0 * ssr / smin) if smin > 0 else prate
        m3 = {}
        for k in K_GRID:
            rate_shr = (smin * raw_rate + k * prate) / (smin + k) if (smin + k) > 0 else prate
            m3[k] = rate_shr * emin / 90.0

        rows.append(dict(player=pl, pos=pos, actual=r["sr_total"],
                         M0=m0, M1=m1, M2=m2,
                         **{f"M3_k{k}": m3[k] for k in K_GRID}))
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA).sort_values("date").reset_index(drop=True)
    dates = sorted(df["date"].unique())
    model_cols = ["M0", "M1", "M2"] + [f"M3_k{k}" for k in K_GRID]

    per_slate = []   # list of dicts: {date, n, <model>: spearman}
    pooled = []      # all (date, model projections + actual) for MAE + calibration

    for d in dates[1:]:                       # skip date 1 (no history)
        hist = df[df["date"] < d]
        today = df[df["date"] == d]
        if hist.empty or len(today) < 3:
            continue
        proj = projections_for_date(hist, today)
        slate = {"date": d, "n": len(proj)}
        for mc in model_cols:
            if proj[mc].nunique() < 2:
                slate[mc] = np.nan
            else:
                slate[mc] = spearmanr(proj[mc], proj["actual"]).correlation
        per_slate.append(slate)
        proj["date"] = d
        pooled.append(proj)

    ps = pd.DataFrame(per_slate)
    pool = pd.concat(pooled, ignore_index=True)

    # ---- PRIMARY: mean per-slate Spearman (weighted by n players) -------------
    def wmean(col):
        v = ps[col]; w = ps["n"]
        m = v.notna()
        return np.average(v[m], weights=w[m])
    spear = {mc: wmean(mc) for mc in model_cols}

    # ---- SECONDARY: MAE (pooled) ---------------------------------------------
    mae = {mc: (pool[mc] - pool["actual"]).abs().mean() for mc in model_cols}

    # pick best baseline + best M3
    baselines = ["M0", "M1", "M2"]
    best_base = max(baselines, key=lambda c: spear[c])
    m3_cols = [f"M3_k{k}" for k in K_GRID]
    best_m3 = max(m3_cols, key=lambda c: spear[c])

    print("=" * 64)
    print("PRIMARY — mean per-slate Spearman (weighted), %d slates" % ps["n"].notna().sum())
    print("=" * 64)
    for mc in model_cols:
        tag = ""
        if mc == best_base: tag = "  <- best baseline"
        if mc == best_m3: tag += "  <- best M3"
        print(f"  {mc:8s}  spearman={spear[mc]:+.4f}   MAE={mae[mc]:6.2f}{tag}")

    # ---- per-slate sign test: M3(best) vs best baseline -----------------------
    a = ps[best_m3]; b = ps[best_base]
    m = a.notna() & b.notna()
    wins = int((a[m] > b[m]).sum()); losses = int((a[m] < b[m]).sum())
    print("\n" + "=" * 64)
    print(f"DECISION — {best_m3} vs {best_base} (per-slate sign test)")
    print("=" * 64)
    print(f"  {best_m3} Spearman {spear[best_m3]:+.4f}  vs  {best_base} {spear[best_base]:+.4f}"
          f"  (delta {spear[best_m3]-spear[best_base]:+.4f})")
    print(f"  M3 wins {wins} slates, loses {losses} (of {m.sum()} comparable)")
    # also report the no-tuning default
    dk = f"M3_k{K_DEFAULT}"
    print(f"  [no-tuning ref] {dk} Spearman {spear[dk]:+.4f}  MAE {mae[dk]:.2f}")
    verdict = "BEATS baseline" if (spear[best_m3] > spear[best_base] and wins > losses) else "does NOT beat baseline -> PARK"
    print(f"  VERDICT: model {verdict}")

    # ---- CALIBRATION (deciles) for the winner --------------------------------
    win_col = best_m3 if "BEATS" in verdict else best_base
    print("\n" + "=" * 64)
    print(f"CALIBRATION — decile bins of {win_col} (pooled)")
    print("=" * 64)
    pool2 = pool.dropna(subset=[win_col]).copy()
    pool2["dec"] = pd.qcut(pool2[win_col], 10, labels=False, duplicates="drop")
    cal = pool2.groupby("dec").agg(pred=(win_col, "mean"),
                                   obs=("actual", "mean"), n=("actual", "size"))
    print(cal.round(1).to_string())

    # save artifacts
    ps.to_csv(os.path.join(HERE, "data", "backtest_player_slates.csv"), index=False)
    pool.to_csv(os.path.join(HERE, "data", "backtest_player_pooled.csv"), index=False)
    print("\nwrote backtest_player_slates.csv + backtest_player_pooled.csv")


if __name__ == "__main__":
    main()
