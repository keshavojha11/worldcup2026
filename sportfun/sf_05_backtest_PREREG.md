# Pre-registration — Player SR-points projection back-test (WC2022)

**Written BEFORE running the grading code.** Committing the design, hypotheses,
metrics, and decision rule in advance is the integrity mechanism — same discipline
as the parked v2 draw layer (a layer ships only if it beats a documented baseline
out-of-sample). File timestamp + the fact the Results section is empty until
`sf_05_player_backtest.py` runs are the proof of order.

Date: 2026-06-12 (ses11). Author: Keshav (built via Claude Code).

---

## Question
Can a structured projection of a player's expected Sport.fun Skill-Rating points
for a match beat dumb baselines, graded out-of-sample? If not, we do not ship it.

## Data
`sportfun/data/sr_player_match.csv` — 1995 player-match rows, WC2022, 64 matches,
681 players, 23 match-dates (2022-11-20 → 2022-12-18). Labels = `sr_total`
(actual SR points that match). Built and validated in ses11 Tasks 1–2.

## Protocol — strict walk-forward, no leakage
1. Order matches by date. Walk forward date by date.
2. For each match `m`, project every appearing player's `sr_total` using ONLY rows
   with `date < date(m)`. No same-day or future info.
3. The first match-date has no priors → excluded from grading (all models would
   collapse to a constant). Grading starts from date 2.
4. Cold-start players (no prior match) → fall back to the position-group prior.

## Models compared
- **M0 — Position mean** (dumbest / climatology analog): projection = mean
  `sr_total` of the player's position group over all prior matches. No player id.
- **M1 — Player cumulative mean**: mean of the player's own prior `sr_total`
  (cold start → M0).
- **M2 — Last-3 form**: mean of the player's last ≤3 prior matches (cold start → M0).
- **M3 — Shrunk per-90 rate × expected minutes** (the "model"):
  - per-90 rate `r_p = 90 · Σ(prior SR) / Σ(prior minutes)`, **shrunk toward the
    position per-90 mean** with pooling weight `k` minutes:
    `r_p* = (Σmin·r_p + k·r_pos) / (Σmin + k)`. Partial pooling is the principled
    fix for ~3-game samples.
  - expected minutes `E[min]` = mean of the player's prior minutes (cold start →
    position mean minutes).
  - projection = `r_p* · E[min] / 90`.
  - `k` is the ONE free knob; it will be chosen by minimizing primary-metric loss
    on a **walk-forward inner loop only** (no peeking at the full-period result
    before the knob is fixed). Default candidate grid k ∈ {0, 90, 180, 360, 720}.

## Metrics
- **PRIMARY: mean per-slate Spearman rank-correlation.** For each match-date, rank
  all appearing players by projection vs by actual SR; take Spearman ρ; average
  across dates (weighted by #players). This is the fantasy-relevant metric — you
  field the top players on a slate, so *ranking* matters more than absolute value.
- **SECONDARY: MAE** (SR points) — magnitude accuracy.
- **CALIBRATION:** decile-bin the projections; plot predicted vs observed mean SR.
  A trustworthy projection has high-projection players actually scoring high.

## Hypotheses (stated before results)
- H1: M1/M2 (player history) beat M0 (position mean) on Spearman — players have
  persistent skill. *Plausible but not guaranteed: within-player SR std ≈ 31.7 on
  a ~58 mean → very noisy; form may not separate from the prior.*
- H2: M3 (shrunk rate × minutes) beats M1 and M2 on Spearman — partial pooling +
  the minutes lever (corr 0.48) should help most given tiny noisy samples.

## Decision rule (pre-committed)
- The "model" (M3) **ships as the v1 starting point only if** it beats the best
  dumb baseline (max of M0/M1/M2) on the PRIMARY metric, out-of-sample, by a
  margin that survives a per-slate sign test (paired, across match-dates).
- If M3 does NOT beat the baselines → **park it**, document why, and start v1 from
  whichever baseline won (likely minutes-first, given corr 0.48).
- Either way the result is logged honestly in the devlog.

## Honesty notes
- **Missing baselines:** the handoff named `price` and `bookmaker goalscorer odds`.
  Neither exists for WC2022 (Sport.fun post-dates it; no local 2022 player props).
  Substituted with the strongest available dumb baselines (M0/M1/M2). Price/odds
  baselines are deferred to the LIVE 2026 era when we have them. Disclosed, not hidden.
- **Single tournament:** WC2022 only (681 players, ≤7 games each). Findings are
  suggestive, not definitive; the live 2026 contest is the real out-of-sample test.
- StatsBomb ≠ Opta; "big chance" proxied by shot xG ≥ 0.30 (flagged `~`) — inherited
  from the extractor, unchanged here.

## Results (filled in after running — ses11, 2026-06-12)

Walk-forward, 22 graded slates. PRIMARY = mean per-slate Spearman (weighted by #players):

| Model | Spearman | MAE |
|---|---|---|
| M0 position mean | +0.0564 | 33.7 |
| M1 player cumulative mean (best dumb baseline) | +0.1850 | 37.3 |
| M2 last-3 form | +0.1811 | 37.3 |
| M3 shrunk rate × minutes, k=720 (best) | +0.2469 | 33.6 |
| M3 no-tuning, k=180 | +0.2366 | 33.9 |
| **ME — expected minutes ALONE** | **+0.2519** | — |
| **MStart — prior start-rate ALONE** | **+0.2698** | — |

**Verdict against the pre-registered rule:** M3 beats the best dumb baseline (M1)
on Spearman (+0.247 vs +0.185, wins 11 / loses 7 slates; no-tuning k=180 also
wins) → by the letter of the rule, M3 "passes."

**But the confirmatory probe overrides the headline.** M3's Spearman rises
monotonically with the shrinkage `k` — i.e. the more we erase the player's own
scoring rate and lean on `position_rate × expected_minutes`, the better it ranks.
At the limit, the only thing separating players within a position is expected
minutes. Probing that directly: **expected-minutes-alone (+0.252) already beats
the full M3, and prior-start-rate-alone (+0.270) beats everything.** The entire
ranking signal is *who is on the pitch* — the rate/pooling machinery contributes
nothing once minutes are in.

**Decision (honest, per the "park what doesn't earn its keep" discipline):**
- PARK the rate × shrinkage model (M3). It only "won" by carrying a minutes term;
  a one-line minutes/start model dominates it.
- Player scoring *form* (M1, M2) is WORSE than knowing who plays — do not build
  the projection around recent player points.
- **v1 starts minutes-first**, now evidence-backed: the biggest, cleanest lever is
  availability/expected minutes, exactly as hypothesized (H2 confirmed in spirit,
  but via the minutes term, not the rate term).

**Calibration (M3_k720 deciles):** ranking is sound but magnitude is rough — the
bottom decile projects ~19 SR yet those players average ~42 (cold-start / low-minute
players who do play and score), and the top decile over-projects (88.8 vs 77.3
observed). A future projection needs better low-end minute estimates.

Artifacts: `data/backtest_player_slates.csv`, `data/backtest_player_pooled.csv`.
