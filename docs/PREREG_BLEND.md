# PREREG_BLEND.md — Pre-registered model↔market blend weight function (Phase B)

**Registered: 2026-06-26. Frozen after this date. No post-hoc edits permitted.**

This document specifies the exact tightness-aware blend weight before any blended
score is computed. It is the Phase-B equivalent of the MODEL FROZEN notice in CLAUDE.md:
the rule is committed first, results scored second.

---

## The blend formula

```
blend(match) = w(t) · model + (1 − w(t)) · market
```

where:
- `model` = frozen v1_poisson probability vector [p_home, p_draw, p_away]
- `market` = de-vigged Pinnacle implied probabilities (1/odds, normalised to 1)
- `t = max(p_home, p_draw, p_away)` from the model (the model's "top prob" = tightness)
- `w(t)` = model weight function defined below

The blended vector is renormalised to sum exactly to 1 after mixing.

---

## The weight function w(t)

**Shape:** piecewise-linear, clamped to [W_LO, W_HI].

```
T_LO = 0.40    (lower anchor — coin-flip boundary)
T_HI = 0.70    (upper anchor — lopsided boundary)
W_LO = 0.25    (minimum model weight, used at or below T_LO)
W_HI = 0.75    (maximum model weight, used at or above T_HI)
SLOPE = (W_HI − W_LO) / (T_HI − T_LO) = 0.50 / 0.30 ≈ 1.667

w(t) = W_LO                              if t ≤ T_LO   (0.25, coin-flip)
w(t) = W_LO + SLOPE × (t − T_LO)        if T_LO < t < T_HI
w(t) = W_HI                              if t ≥ T_HI   (0.75, lopsided)
```

Specific values at key points:

| t (top prob) | w(t) | model weight | market weight | note |
|---|---|---|---|---|
| ≤ 0.40 | 0.250 | 25% | 75% | coin-flip floor |
| 0.50 | 0.417 | 42% | 58% | mid coin-flip/lean |
| 0.55 | 0.500 | 50% | 50% | exact midpoint |
| 0.625 | 0.625 | 63% | 37% | mid clear tier |
| ≥ 0.70 | 0.750 | 75% | 25% | lopsided ceiling |

---

## Justification from Phase B-1 (19_skill_by_tightness.py)

The weight shape is derived entirely from the tightness-edge diagnostic on the
3,343-match walk-forward backtest (no odds data — no risk of overfitting to the market).

**Backtest: model edge over climatology (climRPS − modelRPS) by tightness tier:**

| tier | t range | n (backtest) | edge | interpretation |
|---|---|---|---|---|
| coin-flip | < 0.40 | 453 | **+0.0051** | near-zero — model barely beats naive |
| lean | 0.40–0.55 | 1020 | **+0.0206** | small but growing |
| clear | 0.55–0.70 | 874 | **+0.0581** | meaningful |
| lopsided | ≥ 0.70 | 996 | **+0.1460** | large — almost all of the model's measured skill |

The edge is **monotonically increasing** with lopsidedness. In coin-flip games the model
adds almost nothing over the base rate, and it **over-predicts draws** in those games
(predicted 0.326, observed 0.280 in backtest; live coin-flip 0.311 vs 0.125, n=8).
This is a discrimination problem (the v2 draw layer tried and failed to fix it), not a
level problem — the right fix is to defer to the sharper market in those games.

**Why these specific anchors (0.25, 0.75)?**

The diagnostic gives directional guidance — lean on model when lopsided, lean on market
when tight — but cannot give an exact number (the backtest has no odds). The anchors
are set to be:
- **Modest, not extreme:** 0.25 and 0.75 keep both sources in the mix at all tightness
  levels. A 0/1 hard switch would be fragile; a flat 50/50 ignores the proven asymmetry.
- **Symmetric around 0.5** at t=0.55 (the tier midpoint): no arbitrary bias toward either source.
- **Consistent with SKILL_BY_TIGHTNESS.md guidance:** "w ≈ 0.2–0.3 lean/coin-flip,
  w ≈ 0.7–0.8 lopsided" — the pre-registered values (0.25, 0.75) sit in the middle of
  each recommendation range.

**Why linear (not logistic)?**

A logistic would add a steepness hyperparameter that would need to be justified.
The linear form has only the four stated anchors, all of which are derived from the
diagnostic rather than fitted on any odds data. Simpler is more honest here.

---

## Evaluation plan

**In-sample sanity check (20_blend.py, labelled IN-SAMPLE):**
Apply the blend to all currently-graded matches that have a captured market line
(n=27 as of 2026-06-26). Report model/market/blend RPS as a sanity check.
This is IN-SAMPLE because the tightness-edge shape was derived from match history
that overlaps with the training period, and the 27 matches were all graded before
the pre-registration date. DO NOT tune the weight function to improve this table.

**Forward tally (blend_forward.csv):**
All 27 current rows are stamped `prereg=pre`. Every newly-graded match on or after
2026-06-26 with a captured odds line is stamped `prereg=forward` and appended by
running `python3 20_blend.py` after logging the result. This forward tally is the
real evaluation; its cumulative mean RPS will be the honest verdict.

---

## What this document locks

1. The formula: `blend = w(t)·model + (1−w(t))·market`.
2. The tightness definition: `t = max(p_home, p_draw, p_away)` from v1_poisson.
3. The four constants: T_LO=0.40, T_HI=0.70, W_LO=0.25, W_HI=0.75.
4. The interpolation: piecewise-linear between anchors.
5. The pre-registration date: 2026-06-26.

After today, `20_blend.py` may be re-run to add new rows to `blend_forward.csv`
but the `w(t)` function in the script must not change.
