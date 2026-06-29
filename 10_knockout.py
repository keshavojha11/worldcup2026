"""
10_knockout.py — single knockout-tie advance probabilities, frozen v1_poisson.

Usage:
    python3 10_knockout.py "France" "Spain"
    python3 10_knockout.py "England" "Panama"

A World Cup knockout tie cannot end in a draw — someone advances. This script
prints the full breakdown of how the frozen model resolves a tie:

    1. 90 minutes  — the existing Dixon-Coles grid (rho=-0.08).
    2. extra time  — 30 min is one-third of 90, so rerun the SAME teams' grid
                     with lambdas scaled to /3. We DROP Dixon-Coles: rho was
                     tuned on 90-minute scorelines, and ET is a short distinct
                     game — applying it would use a parameter outside its data.
    3. shootout    — empirically a coin flip (0.5), justified from data, not
                     assumed (see wc_model.pens_win_prob: first-shooter edge is
                     not statistically significant, p~0.28).

    P(advance_h) = P(win90_h) + P(draw90)*( P(winET_h) + P(drawET)*P(pens_h) )

By construction P(advance_h) + P(advance_a) == 1 (asserted in wc_model).

The advance math itself lives in wc_model.FrozenModel.advance_prob so the
simulator (11_simulate.py) uses the exact same code path.
"""
import sys

from wc_model import FrozenModel, pens_win_prob


def main(h, a):
    model = FrozenModel(verbose=True)
    if not model.has(h, a):
        raise SystemExit(f"team(s) not in model: {[t for t in (h, a) if not model.has(t)]}")
    pens_win_prob(verbose=True)                       # print the shootout justification once
    bd = model.advance_prob(h, a, breakdown=True)
    venue = "neutral" if bd["edge"] is None else f"{(h if bd['edge']=='h' else a)} at home"
    w90h, d90, w90a = bd["win90"]
    wETh, dET, wETa = bd["et"]
    adv_h, adv_a = bd["adv"]
    print(f"\n{h} vs {a}   [{venue}]")
    print(f"  xG: {h} {bd['lh']:.2f}   {a} {bd['la']:.2f}")
    print(f"  90' :  win {h} {w90h:.1%} | draw {d90:.1%} | win {a} {w90a:.1%}")
    print(f"  ET  :  win {h} {wETh:.1%} | draw {dET:.1%} | win {a} {wETa:.1%}")
    print(f"  pens:  {h} {bd['pens']:.0%} / {a} {1-bd['pens']:.0%}")
    print(f"  ----------------------------------------")
    print(f"  ADVANCE:  {h} {adv_h:.1%}   |   {a} {adv_a:.1%}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 10_knockout.py "<team A>" "<team B>"')
    main(sys.argv[1], sys.argv[2])
