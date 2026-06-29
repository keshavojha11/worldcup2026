"""
06_grade.py — grade every completed prediction in predictions_log.csv.

For each row that has a real result filled in, compute the Brier score:
    Brier = (p_home - o_home)^2 + (p_draw - o_draw)^2 + (p_away - o_away)^2
where o_* is 1 for the outcome that actually happened, else 0.

Lower is better. Reference points (3-outcome):
    0.00  = perfect (put 100% on the right result)
    0.667 = clueless (33/33/33 every time)
    2.00  = worst possible (100% on the wrong result)
"""

import pandas as pd

log = pd.read_csv("predictions_log.csv")
done = log.dropna(subset=["result"]).copy()
if done.empty:
    print("no graded matches yet")
    raise SystemExit

def brier(row):
    o = {"home": (1, 0, 0), "draw": (0, 1, 0), "away": (0, 0, 1)}[row["result"]]
    return (row["p_home"] - o[0])**2 + (row["p_draw"] - o[1])**2 + (row["p_away"] - o[2])**2

def hit(row):
    pick_prob = {"home": row["p_home"], "draw": row["p_draw"], "away": row["p_away"]}
    return max(pick_prob, key=pick_prob.get) == row["result"]

done["brier"] = done.apply(brier, axis=1)
done["correct"] = done.apply(hit, axis=1)

print("=== Per-match grades ===")
for _, r in done.iterrows():
    print(f"{r['home_team']} vs {r['away_team']}  ({int(r['home_score'])}-{int(r['away_score'])}, "
          f"{r['result']})  | {r['model']:<14} "
          f"said H{r['p_home']:.0%}/D{r['p_draw']:.0%}/A{r['p_away']:.0%}  "
          f"-> Brier {r['brier']:.3f}  {'HIT' if r['correct'] else 'miss'}")

print("\n=== By model (lower Brier = better) ===")
summary = done.groupby("model").agg(
    matches=("brier", "size"),
    avg_brier=("brier", "mean"),
    hit_rate=("correct", "mean"),
)
for model, s in summary.iterrows():
    print(f"{model:<16} n={int(s['matches'])}  avg Brier {s['avg_brier']:.3f}  "
          f"hit-rate {s['hit_rate']:.0%}")

print("\nbenchmarks: 0.000 perfect | 0.667 clueless (33/33/33) | 2.000 worst")
