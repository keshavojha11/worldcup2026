"""
20_blend.py — tightness-aware model↔market blend (Phase B).

Blend formula (pre-registered in PREREG_BLEND.md on 2026-06-26):
    blend = w(t) · model + (1−w(t)) · market

where t = max(p_home, p_draw, p_away) from the frozen v1_poisson model,
and w(t) is the piecewise-linear function anchored at:
    w(0.40) = 0.25  (coin-flip: lean on the market)
    w(0.70) = 0.75  (lopsided: lean on the model)

READ-ONLY: does NOT touch predictions_log.csv, the frozen model, or sportfun/.
Re-running is safe; blend_forward.csv is append-only (skips already-written rows).

Writes:
    blend_forward.csv   — one row per matched graded match; the prospective tally.

Usage:  python3 20_blend.py
"""
import csv
import importlib
import sys
from datetime import datetime

import numpy as np

# Borrow exact metric functions from 18_evaluate to guarantee reconciliation.
# (The module's main() is guarded by __name__=="__main__" so importing runs nothing.)
_ev = importlib.import_module("18_evaluate")
rps               = _ev.rps
brier             = _ev.brier
logloss           = _ev.logloss
onehot            = _ev.onehot
climatology_rates = _ev.climatology_rates
load_market       = _ev.load_market
load_live         = _ev.load_live

BLEND_FORWARD = "blend_forward.csv"
PREREG_DATE   = "2026-06-26"   # matches PREREG_BLEND.md registration date

# ─────────────────────────────────────────────────────────────────────────────
# Pre-registered weight function.  DO NOT CHANGE after 2026-06-26.
# See PREREG_BLEND.md for full justification.
#
# w(t) = weight on the MODEL in  blend = w·model + (1−w)·market
#   t   = max(p_home, p_draw, p_away)  [model top prob = tightness]
#
# Piecewise-linear, clamped to [W_LO, W_HI]:
#   t ≤ 0.40  →  w = 0.25  (coin-flip floor)
#   t ≥ 0.70  →  w = 0.75  (lopsided ceiling)
#   between   →  linear interpolation
# ─────────────────────────────────────────────────────────────────────────────
T_LO, T_HI = 0.40, 0.70
W_LO, W_HI = 0.25, 0.75
_SLOPE      = (W_HI - W_LO) / (T_HI - T_LO)   # = 5/3 ≈ 1.6667


def w_model(t):
    """Pre-registered model weight as a function of tightness t."""
    if t <= T_LO:
        return W_LO
    if t >= T_HI:
        return W_HI
    return W_LO + _SLOPE * (t - T_LO)


def blend_probs(p_model, p_market, t):
    """Blend and renormalise. Returns (blended_vector_list, w)."""
    w = w_model(t)
    b = w * np.asarray(p_model, float) + (1 - w) * np.asarray(p_market, float)
    b /= b.sum()   # floating-point safety
    return b.tolist(), w


def tier_label(t):
    if t < 0.40:
        return "coin-flip"
    if t < 0.55:
        return "lean"
    if t < 0.70:
        return "clear"
    return "lopsided"


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 72)
    print("20_blend.py — tightness-aware model↔market blend  (Phase B)")
    print(f"generated {datetime.now().strftime('%Y-%m-%d %H:%M')} local")
    print("=" * 72)
    print()
    print("Pre-registered weight function (PREREG_BLEND.md, 2026-06-26):")
    print(f"  w(t) piecewise-linear: w({T_LO:.2f})={W_LO:.2f}  →  w({T_HI:.2f})={W_HI:.2f}")
    print(f"  SLOPE = {_SLOPE:.4f}  |  clamped to [{W_LO},{W_HI}]")
    print()

    # ── Load data ────────────────────────────────────────────────────────────
    _, live = load_live()
    mkt_map = load_market()
    clim_rates, _ = climatology_rates()

    # ── Build matched set (inner-join model ↔ market on home+away) ───────────
    matched = []
    for r in live:
        key = (r["home_team"], r["away_team"])
        if key not in mkt_map:
            continue
        p_model  = [float(r["p_home"]), float(r["p_draw"]), float(r["p_away"])]
        p_market = mkt_map[key]
        o        = onehot(r["result"])
        t        = max(p_model)
        p_blend, w = blend_probs(p_model, p_market, t)
        prereg   = "pre" if r["date"] < PREREG_DATE else "forward"
        matched.append({
            "date":          r["date"],
            "home":          r["home_team"],
            "away":          r["away_team"],
            "result":        r["result"],
            "t":             t,
            "w":             w,
            "tier":          tier_label(t),
            "prereg":        prereg,
            "p_model":       p_model,
            "p_market":      p_market,
            "p_blend":       p_blend,
            "o":             o,
            "model_rps":     rps(p_model,  o),
            "market_rps":    rps(p_market, o),
            "blend_rps":     rps(p_blend,  o),
            "model_brier":   brier(p_model,  o),
            "market_brier":  brier(p_market, o),
            "blend_brier":   brier(p_blend,  o),
        })

    n_total   = len(matched)
    n_forward = sum(1 for r in matched if r["prereg"] == "forward")
    n_pre     = n_total - n_forward
    print(f"Matched (model+market graded): {n_total} total  ({n_pre} pre-reg / {n_forward} forward)")
    print()

    # ─────────────────────────────────────────────────────────────────────────
    # IN-SAMPLE SANITY CHECK
    # Labelled explicitly: w(t) shape derived from the tightness-edge pattern,
    # not fitted on this set; still, all 27 graded matches predate the pre-reg
    # date, so this is IN-SAMPLE. The forward tally (blend_forward.csv) is the
    # real test.
    # ─────────────────────────────────────────────────────────────────────────
    mr = float(np.mean([r["model_rps"]  for r in matched]))
    kr = float(np.mean([r["market_rps"] for r in matched]))
    br = float(np.mean([r["blend_rps"]  for r in matched]))
    mb = float(np.mean([r["model_brier"]  for r in matched]))
    kb = float(np.mean([r["market_brier"] for r in matched]))
    bb = float(np.mean([r["blend_brier"]  for r in matched]))

    print("─" * 72)
    print(f"IN-SAMPLE SANITY CHECK — all {n_total} graded matches with a market line")
    print("NOTE: w(t) shape was derived from the B-1 tightness-edge diagnostic, NOT")
    print("      fitted on these scores.  Still, ALL rows predate 2026-06-26 (the")
    print("      pre-registration date), so this table IS in-sample.  Do not tune on it.")
    print("      The real evaluation = blend_forward.csv (forward-only rows, stamped 'forward').")
    print("─" * 72)
    print(f"  {'forecaster':<14}{'Brier':>10}{'RPS *':>10}")
    print(f"  {'':14}{'(lower=better)':>10}")
    print(f"  {'model':<14}{mb:>10.4f}{mr:>10.4f}")
    print(f"  {'market':<14}{kb:>10.4f}{kr:>10.4f}")
    print(f"  {'blend':<14}{bb:>10.4f}{br:>10.4f}")
    print(f"  * RPS is headline (order-aware).")
    print()
    best = min(("model", mr), ("market", kr), ("blend", br), key=lambda x: x[1])[0]
    print(f"  → {best} wins on in-sample RPS. Blend is between model and market by construction;")
    print(f"    a blend-wins result here is a sanity check, not an independent endorsement.")
    print()

    # ─────────────────────────────────────────────────────────────────────────
    # WORKED EXAMPLES — hand calculation for one coin-flip, one lopsided match
    # ─────────────────────────────────────────────────────────────────────────
    coin_rows     = [r for r in matched if r["tier"] == "coin-flip"]
    lopsided_rows = [r for r in matched if r["tier"] == "lopsided"]
    # Stable choice: lowest t for coin-flip, highest t for lopsided
    ex_coin     = min(coin_rows,     key=lambda r: r["t"]) if coin_rows     else min(matched, key=lambda r: r["t"])
    ex_lopsided = max(lopsided_rows, key=lambda r: r["t"]) if lopsided_rows else max(matched, key=lambda r: r["t"])

    for label, ex in [("COIN-FLIP EXAMPLE", ex_coin), ("LOPSIDED EXAMPLE", ex_lopsided)]:
        pm = ex["p_model"]
        pk = ex["p_market"]
        t  = ex["t"]
        w  = ex["w"]
        pb = ex["p_blend"]
        print(f"── {label} ──")
        print(f"   {ex['home']} vs {ex['away']}  ({ex['date']})")
        print(f"   tightness  t = max({pm[0]:.3f}, {pm[1]:.3f}, {pm[2]:.3f}) = {t:.3f}")
        print(f"   tier = {ex['tier']}  →  w(t) = {w:.4f}  (model {w*100:.1f}%  /  market {(1-w)*100:.1f}%)")
        print(f"   model:   H={pm[0]:.3f}   D={pm[1]:.3f}   A={pm[2]:.3f}")
        print(f"   market:  H={pk[0]:.3f}   D={pk[1]:.3f}   A={pk[2]:.3f}")
        print(f"   blend  = {w:.4f} × model  +  {1-w:.4f} × market")
        print(f"     H = {w:.4f}×{pm[0]:.3f} + {1-w:.4f}×{pk[0]:.3f} = {pb[0]:.4f}")
        print(f"     D = {w:.4f}×{pm[1]:.3f} + {1-w:.4f}×{pk[1]:.3f} = {pb[1]:.4f}")
        print(f"     A = {w:.4f}×{pm[2]:.3f} + {1-w:.4f}×{pk[2]:.3f} = {pb[2]:.4f}")
        print(f"   actual result: {ex['result'].upper()}")
        print(f"   RPS — model {ex['model_rps']:.4f}  /  market {ex['market_rps']:.4f}  /  blend {ex['blend_rps']:.4f}")
        print()

    # ─────────────────────────────────────────────────────────────────────────
    # BLEND_FORWARD.CSV — append-only; skip rows already written
    # ─────────────────────────────────────────────────────────────────────────
    existing_keys = set()
    try:
        for row in csv.DictReader(open(BLEND_FORWARD)):
            existing_keys.add((row["date"], row["home"], row["away"]))
    except FileNotFoundError:
        pass

    new_rows = [r for r in matched if (r["date"], r["home"], r["away"]) not in existing_keys]

    fieldnames = [
        "date", "home", "away", "tier", "t", "w", "prereg", "result",
        "p_h_model",  "p_d_model",  "p_a_model",
        "p_h_market", "p_d_market", "p_a_market",
        "p_h_blend",  "p_d_blend",  "p_a_blend",
        "model_rps", "market_rps", "blend_rps",
        "model_brier", "market_brier", "blend_brier",
    ]

    write_mode = "a" if existing_keys else "w"
    with open(BLEND_FORWARD, write_mode, newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        if write_mode == "w":
            writer.writeheader()
        for r in new_rows:
            writer.writerow({
                "date":  r["date"],  "home":  r["home"],  "away":  r["away"],
                "tier":  r["tier"],  "t":     f"{r['t']:.4f}", "w": f"{r['w']:.4f}",
                "prereg": r["prereg"], "result": r["result"],
                "p_h_model":   f"{r['p_model'][0]:.4f}",
                "p_d_model":   f"{r['p_model'][1]:.4f}",
                "p_a_model":   f"{r['p_model'][2]:.4f}",
                "p_h_market":  f"{r['p_market'][0]:.4f}",
                "p_d_market":  f"{r['p_market'][1]:.4f}",
                "p_a_market":  f"{r['p_market'][2]:.4f}",
                "p_h_blend":   f"{r['p_blend'][0]:.4f}",
                "p_d_blend":   f"{r['p_blend'][1]:.4f}",
                "p_a_blend":   f"{r['p_blend'][2]:.4f}",
                "model_rps":   f"{r['model_rps']:.4f}",
                "market_rps":  f"{r['market_rps']:.4f}",
                "blend_rps":   f"{r['blend_rps']:.4f}",
                "model_brier": f"{r['model_brier']:.4f}",
                "market_brier": f"{r['market_brier']:.4f}",
                "blend_brier": f"{r['blend_brier']:.4f}",
            })

    n_existing = len(existing_keys)
    n_new      = len(new_rows)
    print(f"blend_forward.csv: {n_existing} pre-existing rows, {n_new} new rows added → {n_existing+n_new} total.")
    forward_rows = [r for r in matched if r["prereg"] == "forward"]
    if forward_rows:
        fr = float(np.mean([r["blend_rps"]  for r in forward_rows]))
        kr2 = float(np.mean([r["market_rps"] for r in forward_rows]))
        mr2 = float(np.mean([r["model_rps"]  for r in forward_rows]))
        print(f"  Forward-only ({len(forward_rows)} rows): model RPS {mr2:.4f} / market {kr2:.4f} / blend {fr:.4f}")
    else:
        print(f"  Forward-only (0 rows so far): the KO rounds will populate this.")
    print()

    # ─────────────────────────────────────────────────────────────────────────
    # PLAIN-ENGLISH PARAGRAPH
    # ─────────────────────────────────────────────────────────────────────────
    print("─" * 72)
    print("PLAIN-ENGLISH READING")
    print("─" * 72)
    blend_vs_model  = mr - br   # positive = blend beats model
    blend_vs_market = kr - br   # positive = blend beats market
    print(f"""
The blend gives the frozen v1_poisson model a weight that rises from 25% (in tight,
coin-flip games, top prob ≤ 0.40) to 75% (in lopsided games, top prob ≥ 0.70). The
market fills the remaining weight. This shape was pre-registered in PREREG_BLEND.md
on 2026-06-26 based on Phase B-1's finding that the model's edge over climatology
grows monotonically with lopsidedness (+0.005 in coin-flips, +0.146 in blowouts):
lean on the model when it's confident, defer to the sharper market when it isn't.

On the {n_total} in-sample matches (all graded before the pre-registration date),
the blend scores RPS {br:.4f} versus model {mr:.4f} and market {kr:.4f}. The blend
{'beats both model and market' if blend_vs_model > 0 and blend_vs_market > 0
 else 'sits between model and market' if blend_vs_model > 0
 else 'is close to model'} on RPS. This is labelled in-sample — the w(t) shape
was derived from the same tightness pattern and the data predates the pre-registration
date — so it is a sanity check, not an independent endorsement. The honest verdict will
come from blend_forward.csv as newly-graded KO matches with captured odds accumulate
after 2026-06-26. The blend is not published as official picks (predictions_log.csv is
untouched); it is an internal research layer that will inform whether a blend is worth
running publicly in the next tournament.
""")

    print("─" * 72)
    print("HONEST CONSTRAINTS")
    print("─" * 72)
    print("  * w(t) anchors justified from backtest B-1 only; NOT fitted on live data or odds.")
    print("  * In-sample table: all 27 rows predate pre-registration date (2026-06-26).")
    print("  * blend_forward.csv 'forward' rows = the real held-out test; 0 so far.")
    print("  * Blend not added to predictions_log.csv (read-only; frozen log stays clean).")
    print("  * Market = de-vigged Pinnacle (sharpest available).")
    print()


if __name__ == "__main__":
    main()
