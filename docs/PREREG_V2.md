# PREREG_V2.md — Pre-registered evaluation protocol for v2 model candidates (Phase C)

**Registered: 2026-06-26. Frozen after this date. Do not edit after running any candidate.**

This document commits the evaluation rule for three v2 model candidates BEFORE any
candidate results are observed. Same discipline as PREREG_BLEND.md.

---

## Frozen v1 baseline (from backtest_predictions.csv — the bar to beat)

| metric | value | note |
|---|---|---|
| n matches | 3,343 | walk-forward, 2023-01-01 → 2026-06-02 |
| **RPS** (headline) | **0.16318** | ranked probability score, lower is better |
| Brier | 0.4980 | multi-class (range 0–2) |
| ECE | 0.0134 | expected calibration error, lower is better |

Config: half_life=2.0, friendly_weight=0.5, min_matches=30, rho=-0.08 (Dixon-Coles).

---

## Walk-forward protocol (identical to 05_backtest.py)

- Train window: 2010-01-01 → start of test month (strictly past data only)
- Test window: 2023-01-01 → 2026-06-02
- Refit cadence: monthly (new GLM fit at start of each month)
- Team eligibility: as specified per candidate (see below)
- No lookahead: each month's predictions use only matches before that month
- Metric computation: `rps()`, `brier()`, `logloss()` imported from `18_evaluate.py`
  (guarantees reconciliation with Phase A/B scores)
- ECE: fixed 0.1-width bins, count-weighted mean |predicted − observed|,
  matching `18_evaluate.py`'s `reliability()` function

---

## Candidates, configurations, and comparison sets

### C1 — Bivariate Poisson (17_model_bivpois.py logic)

**What it tests:** does modelling home/away goals as correlated (BivPois with shared
Poisson component λ₃ = φ·min(λh,λa)) outperform independent Poisson + Dixon-Coles
out-of-sample? The shared component induces Cov(home, away) = λ₃ ≥ 0, which shifts
mass onto the diagonal (more draws) without the DC corner-only patch.

**Config sweep:** φ ∈ {0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30},
no DC (rho=0). Also test best-φ + DC (rho=-0.08) to check stacking.

**Comparison set:** same matches as v1 (min_matches=30, HL=2.0). n should match 3,343.

**Key stability check:** report φ_best and whether the sweep produces a well-defined
optimum or a flat plateau (flat = parameter not identified out-of-sample).

### C2 — Half-life sensitivity (time-varying strength proxy)

**What it tests:** the current HL=2.0 years weights a 2-year-old match at 50% and
a 4-year-old match at 25%. A shorter HL tracks recent form more aggressively.
Is HL=2.0 already optimal, or does a shorter window (faster form tracking) improve
out-of-sample RPS?

**Config sweep:** HL ∈ {0.5, 1.0, 1.5, 2.0, 3.0} years (HL=2.0 = v1; the others
are "more time-varying" or "less time-varying").

**Comparison set:** same matches as v1. n should match 3,343 for each HL ≥ 1.0;
HL=0.5 may give fewer predictions if some teams fall below min_matches threshold
with down-weighted old data — report the actual n.

### C3 — Hierarchical shrinkage (ridge L2 + expanded minnow pool)

**What it tests:** v1 uses a hard min_matches=30 cutoff, dropping ~30–40% of teams
entirely. L2 regularisation (ridge penalty) shrinks team coefficients toward zero
(the global mean attack/defence), allowing us to include teams with ≥10 matches
with stabilised estimates. Does this improve coverage and calibration for smaller
nations?

**Config sweep:** alpha ∈ {0.1, 1.0, 10.0} with min_matches=10.
(alpha=1e-8 ≈ no regularisation; alpha=10.0 = strong shrinkage toward global mean.)

**Two comparison sets:**
- **Common set**: only matches where v1 (min_matches=30) also makes a prediction —
  fair head-to-head on the same n as v1.
- **Expanded set**: all matches C3 can score (includes minnow matches v1 skips) —
  reports separately as coverage + calibration bonus, not compared to v1 RPS.

**Minnow calibration target**: for the expanded-set matches involving teams with
10–29 training appearances (the "newly included" teams), acceptable if ECE < 0.05.

---

## Promotion / park rule (pre-registered; do not change after running)

A candidate **EARNS PROMOTE** if and only if:
1. ΔRPS ≥ **0.003** on the **common match set** vs frozen v1 (absolute improvement;
   approximately 1.4 standard errors of the mean difference at n=3343)
2. ΔECE ≤ 0 — calibration must not deteriorate (ECE must not increase vs v1)

If ΔRPS ≥ 0.001 but < 0.003 (suggestive but below threshold): label **MARGINAL —
do not promote; document as worth testing with more data post-WC**.

If ΔRPS < 0.001 or ECE worsens: label **PARK** with the exact numbers.

**Nothing changes in the live model until after the WC ends (July 19, 2026).**
Any promoted candidate is flagged as CANDIDATE-ONLY; the live model stays frozen v1_poisson.

---

## Scope and honesty constraints

- The 3,343-match backtest window is the SAME data we used to observe the model's
  calibration in Phase A. The v2 candidates are tested on the same window — not
  a new hold-out. This is acceptable for research (the walk-forward protocol prevents
  leakage within the window), but any promoted candidate needs further validation
  post-WC before being called production-ready.
- Parameter choices in C1 (φ sweep bounds), C2 (HL sweep bounds), C3 (α sweep bounds)
  are pre-registered here before any results are seen.
- The headline metric is RPS throughout (same as 18_evaluate.py and 19_skill_by_tightness.py).
  Brier and ECE are reported as secondaries.
