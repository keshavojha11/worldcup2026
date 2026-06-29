"""
tune_rho.py — LEARN the Dixon-Coles rho instead of guessing it.

We sweep rho over a small grid, re-run the walk-forward back-test for each, and
keep the value that minimises out-of-sample Brier. rho<0 pushes probability into
0-0 / 1-1 (more draws) — so we also report a DRAW-ONLY diagnostic: among matches
that actually ended level, does the correction lower our Brier and start naming
draws? That directly tests the weakness we saw in the Jun 5-7 friendlies.

Honest setup: all other knobs stay at their current values; only rho changes, so
any improvement is attributable to Dixon-Coles alone.
"""
import importlib.util
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("bt", "05_backtest.py")
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)

matches = pd.read_csv("matches_played.csv", parse_dates=["date"])

RHOS = [0.0, -0.02, -0.04, -0.06, -0.08, -0.10, -0.12, -0.15, -0.18]

print(f"{'rho':>6}{'Brier':>9}{'RPS':>9}{'LogLoss':>9}{'acc':>7}"
      f"{'  | draws only:':>15}{'n':>5}{'Brier':>9}{'draw-pick%':>11}")
best = None
for rho in RHOS:
    res = bt.run_backtest(matches, rho=rho, verbose=False)
    brier, rps, ll = res["brier"].mean(), res["rps"].mean(), res["logloss"].mean()
    acc = res["hit"].mean()

    d = res[res["actual"] == "D"]                       # matches that really drew
    d_brier = d["brier"].mean()
    d_pickrate = (d[["p_home", "p_draw", "p_away"]].values.argmax(1) == 1).mean()

    flag = ""
    if best is None or brier < best[1]:
        best = (rho, brier); flag = "  <-- best so far"
    print(f"{rho:>6.2f}{brier:>9.4f}{rps:>9.4f}{ll:>9.4f}{acc:>7.1%}"
          f"{'':>15}{len(d):>5}{d_brier:>9.4f}{d_pickrate:>10.1%}{flag}")

print(f"\nBest rho = {best[0]:+.2f}  (Brier {best[1]:.4f}; rho=0 baseline was "
      f"{RHOS[0] == 0.0 and 'the first row' or 'n/a'})")
