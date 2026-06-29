"""
30_grade_scorers.py — grade the pre-registered scorer layer after a tie is played.

Per PREREG_SCORERS.md (amended 2026-06-28): we grade the CALIBRATION of P(scores),
not who is named (the watch pick is the top-share player by construction). For every
NAMED player in the tie we record P(scores) vs whether they actually scored, then
compare the engine's Brier to a flat-base-rate baseline.

Usage (after full-time), pass the actual scorers (any spelling; accents ignored):
    python3 30_grade_scorers.py 73 "Jonathan David" "Cyle Larin"
    python3 30_grade_scorers.py 73            # nobody from the named lists scored

Appends rows to knockout/scorer_grades.csv and prints the running calibration vs
baseline across all graded ties. Read-only on the model and the scorer projections.
"""
import os, sys, unicodedata
import numpy as np
import pandas as pd

GR = "knockout/scorer_grades.csv"

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())

def main(no, scorers):
    sc = pd.read_csv("knockout/r32_scorers.csv")
    tie = sc[sc["match"] == int(no)].copy()
    if not len(tie):
        raise SystemExit(f"match {no} not in r32_scorers.csv")
    scored = {norm(s) for s in scorers}
    tie["did_score"] = tie["player"].map(lambda p: int(norm(p) in scored))

    rows = tie[["match", "team", "player", "p_score", "is_watch", "did_score"]].copy()
    hdr = not os.path.exists(GR)
    rows.to_csv(GR, mode="a", header=hdr, index=False)

    # running calibration across everything graded so far
    g = pd.read_csv(GR)
    p, y = g["p_score"].to_numpy(), g["did_score"].to_numpy()
    base = y.mean()
    brier = np.mean((p - y) ** 2)
    brier_base = np.mean((base - y) ** 2)
    print(f"M{no}: named {len(tie)} players, {int(tie['did_score'].sum())} of them scored.")
    w = tie[tie["is_watch"] == 1]
    for _, r in w.iterrows():
        print(f"   watch {r['team']}: {r['player']}  P={r['p_score']:.0%}  "
              f"{'SCORED' if r['did_score'] else 'no goal'}")
    print(f"\nrunning over {len(g)} named players in "
          f"{g['match'].nunique()} ties (base rate {base:.1%}):")
    print(f"   engine Brier   {brier:.4f}")
    print(f"   flat baseline  {brier_base:.4f}")
    verdict = "engine ahead" if brier < brier_base else "baseline ahead — layer adds nothing yet"
    print(f"   -> {verdict}  (need a full round before reading much into it)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('usage: python3 30_grade_scorers.py <match_no> ["Scorer One" "Scorer Two" ...]')
    main(sys.argv[1], sys.argv[2:])
