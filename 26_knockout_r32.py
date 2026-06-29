"""
26_knockout_r32.py — frozen v1_poisson predictions for all 16 Round-of-32 ties.

Read-only on the frozen model (imports wc_model.FrozenModel). For each tie it
prints the 90' W/D/L, the full advance probability (90'+ET+pens), the model's
pick to advance, and the most-likely 90' scoreline. Writes knockout/r32_predictions.csv.

Bracket order = higher seed (group winner) listed first, per the official FIFA
schedule (Wikipedia 2026 FIFA World Cup knockout stage). Host-nation home edge is
applied by the frozen model's knockout_edge (USA/Canada/Mexico). NOTE: Canada in
Match 73 plays at SoFi (USA) — the frozen model still grants Canada the host edge;
flagged honestly, not changed (model is frozen).
"""
import csv, os
import numpy as np
from wc_model import FrozenModel

# (match_no, date, home/higher-seed, away, venue)
TIES = [
    (73, "Jun 28", "South Africa", "Canada",                 "SoFi Stadium, Inglewood (USA)"),
    (74, "Jun 29", "Germany",      "Paraguay",                "Gillette Stadium, Foxborough"),
    (75, "Jun 29", "Netherlands",  "Morocco",                 "Estadio BBVA, Guadalupe (MEX)"),
    (76, "Jun 29", "Brazil",       "Japan",                   "NRG Stadium, Houston"),
    (77, "Jun 30", "France",       "Sweden",                  "MetLife Stadium, East Rutherford"),
    (78, "Jun 30", "Ivory Coast",  "Norway",                  "AT&T Stadium, Arlington"),
    (79, "Jun 30", "Mexico",       "Ecuador",                 "Estadio Azteca, Mexico City (MEX)"),
    (80, "Jul 1",  "England",      "DR Congo",                "Mercedes-Benz Stadium, Atlanta"),
    (81, "Jul 1",  "United States","Bosnia and Herzegovina",  "Levi's Stadium, Santa Clara (USA)"),
    (82, "Jul 1",  "Belgium",      "Senegal",                 "Lumen Field, Seattle"),
    (83, "Jul 2",  "Portugal",     "Croatia",                 "BMO Field, Toronto"),
    (84, "Jul 2",  "Spain",        "Austria",                 "SoFi Stadium, Inglewood"),
    (85, "Jul 2",  "Switzerland",  "Algeria",                 "BC Place, Vancouver"),
    (86, "Jul 3",  "Argentina",    "Cape Verde",              "Hard Rock Stadium, Miami Gardens"),
    (87, "Jul 3",  "Colombia",     "Ghana",                   "Arrowhead Stadium, Kansas City"),
    (88, "Jul 3",  "Australia",    "Egypt",                   "AT&T Stadium, Arlington"),
]

def ml_score(model, lh, la):
    g = model.grid(lh, la)
    i, j = np.unravel_index(np.argmax(g), g.shape)
    return f"{i}-{j}"

def main():
    m = FrozenModel(verbose=True)
    missing = sorted({t for _,_,h,a,_ in TIES for t in (h,a) if not m.has(t)})
    if missing:
        raise SystemExit(f"teams not in model: {missing}")

    rows = []
    print(f"\n{'Tie':>3}  {'Matchup':<34}  {'90 W/D/L':<22}  {'ADVANCE':<22}  {'pick':<14} ml")
    print("-"*120)
    for no, date, h, a, venue in TIES:
        bd = m.advance_prob(h, a, breakdown=True)
        lh, la = bd["lh"], bd["la"]
        w90h, d90, w90a = bd["win90"]
        adv_h, adv_a = bd["adv"]
        pick = h if adv_h >= adv_a else a
        conf = max(adv_h, adv_a)
        mls  = ml_score(m, lh, la)
        edge = {"h": h, "a": a, None: "neutral"}[bd["edge"]]
        wdl  = f"{w90h:.0%}/{d90:.0%}/{w90a:.0%}"
        advs = f"{h[:12]} {adv_h:.0%} | {a[:12]} {adv_a:.0%}"
        print(f"{no:>3}  {h+' v '+a:<34}  {wdl:<22}  {adv_h:.0%}/{adv_a:.0%}{'':<14}  {pick[:12]+' '+format(conf,'.0%'):<14} {mls}")
        rows.append(dict(match=no, date=date, home=h, away=a, venue=venue,
                         host_edge=edge, xg_home=round(lh,2), xg_away=round(la,2),
                         p_home_90=round(w90h,3), p_draw_90=round(d90,3), p_away_90=round(w90a,3),
                         adv_home=round(adv_h,3), adv_away=round(adv_a,3),
                         pick=pick, pick_conf=round(conf,3), ml_score=mls, result=""))

    os.makedirs("knockout", exist_ok=True)
    out = "knockout/r32_predictions.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}  ({len(rows)} ties)")

if __name__ == "__main__":
    main()
