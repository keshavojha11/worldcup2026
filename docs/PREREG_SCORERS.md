# PREREG_SCORERS.md — pre-registered player scorer / watch layer (knockouts)

Written **before** any projection is graded, in the same evidence-first spirit as
`PREREG_BLEND.md` and `PREREG_V2.md`. This layer is **additive**: it never touches
the frozen `v1_poisson` match model, `predictions_log.csv`, or anything in `sportfun/`.
It consumes the model's expected goals (λ) and adds a player view on top.

## What it predicts
For each knockout tie, per side:
1. The most likely scorers — `P(player scores ≥ 1)` and expected goal involvement.
2. One **player to watch** = the side's top expected goal threat.

It does **not** claim to rank all key players (no defenders/playmakers without goals,
no assists in v1). It is explicitly a **goal-threat** view, labelled as such.

## The math (frozen, no free knobs tuned on outcomes)
The model already gives `λ_team` = that team's expected goals in the tie (with any
host edge, exactly as logged in `knockout/r32_predictions.csv`). We split λ across
players by recency-weighted **goal share**:

- `weight(goal) = 0.5 ** (age_years / HALF_LIFE)`, `HALF_LIFE = 2.0` (matches the
  frozen model and `sf_01`). Reference date = today. Own goals excluded.
- `share(p) = Σ weight(p's goals) / Σ weight(team's goals)`.
- `exp_goals(p) = share(p) × λ_team`.
- `P(p scores ≥1) = 1 − exp(−exp_goals(p))` (Poisson thinning).
- **Watch(side)** = `argmax_p exp_goals(p)`.

No parameter here is fit to scorer outcomes; `HALF_LIFE` is inherited from the frozen
model, not tuned. So there is nothing to overfit.

## Data sources and the honesty gap
- Primary: `goalscorers.csv` (history → **2026-03-31**; does NOT include WC2026 group
  goals). Recency weighting leans it toward current squads' form.
- Bonus: WC2026 **group-stage** goals harvested from the 13 `commentary/*_events.csv`
  files we built (partial: 13 of 72 group games). Used only to (a) lightly boost and
  (b) annotate "scored in the group stage". Never the sole basis for a pick.
- **No clean current-squad / lineup feed exists locally.** We mitigate with a
  **confidence flag** from recency, and we flag rather than hide uncertainty:
  - `HIGH`  — scored for the team in 2025 or 2026 (almost certainly in the squad).
  - `MED`   — last goal 2023–2024.
  - `LOW`   — older only → shown with `~` and never used as the watch pick.
- Penalties are included in goal counts; the top penalty taker is flagged (`pen`) so a
  share inflated by spot-kicks is visible, not silent.

## Grading rule (decided now, before results)
**Pre-data amendment (2026-06-28, before any knockout match):** the original draft
graded "watch hit vs name-the-top-scorer baseline." That is degenerate — within a team
`exp_goals = share × λ_team` and λ_team is constant, so the watch pick (top exp_goals)
is *identical* to the top-share player. The engine's real value is not WHO it names but
the **calibrated probability** `P(scores)` it attaches. So we grade calibration instead.
This is fixed before any outcome is observed, so no result could have biased it.

After each round, over **every named player** across the played ties, collect
`P(scores)` vs the binary `did they score`. Report:
- **Scorer Brier** = mean `(P − outcome)²`.
- **Baseline to beat** = flat base rate (every named player assigned the overall
  observed scoring rate). If our per-player `P` does not beat that flat Brier, the
  probabilities add nothing and we **park the layer** with the number — same bar that
  retired the v2 draw layer.
- **Watch tracking (descriptive, not the test):** did the watch player score or assist
  (assist credited manually from match data). Reported for colour, not used to promote.

Records go to `knockout/scorer_grades.csv`.

## Scope guards
- Frozen model untouched; this only reads its λ.
- Pre-kickoff only; projections are logged before each tie.
- Every dossier states the caveats inline (goal-threat only, no rotation model, partial
  WC2026 data, penalty flag).
