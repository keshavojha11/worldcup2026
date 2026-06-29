# PHASES.md — analysis roadmap & ready-to-run terminal prompts

The model-evaluation track, end to end. Paste each prompt into Claude Code when ready.
Run order: **B-2 → D → C** (B-2 is live-relevant, D is cheap ops hygiene, C is research
that only promotes after the tournament). Everything here is read-only on the frozen
`v1_poisson` model and `predictions_log.csv` values; nothing touches `sportfun/`.

## Status
- **Phase A — evaluation harness: DONE.** `18_evaluate.py`, `EVAL_REPORT.md`,
  `eval_rps_cumulative.png`. Model RPS 0.1610 vs climatology 0.2047 (+21.4%); market ahead
  by 0.0159 on the 23-overlap; backtest calibration ECE 0.0134 (robust), live 0.0604
  (suggestive). Integrity asserts pass.
- **Phase B-1 — skill-by-tightness diagnostic: DONE.** `19_skill_by_tightness.py`,
  `SKILL_BY_TIGHTNESS.md`, `skill_by_tightness.png`, devlog ses14. Finding: model edge over
  climatology grows monotonically with lopsidedness (+0.005 coin-flip → +0.146 blowout);
  model is *worse than climatology* in coin-flips; it over-predicts draws in tight games
  (discrimination, not level). → blend should be tightness-aware.
- **Phase B-2 — tightness-aware model↔market blend: NEXT.**
- **Phase C — v2 research branch: anytime (promote only post-tournament).**
- **Phase D — ops hardening: do early.**

---

## PROMPT — Phase B-2 (pre-registered tightness-aware model↔market blend)

> Continuing WC2026. Run `date`; read `CLAUDE.md`, `LEARN.md`, `EVAL_REPORT.md`,
> `SKILL_BY_TIGHTNESS.md`, `devlog/ses14.md`; build today's todo and confirm. Do NOT modify
> frozen `v1_poisson`, `predictions_log.csv` values, `18_evaluate.py`, or `sportfun/`.
>
> Build `20_blend.py`: a blend `P = w·model + (1−w)·market` (de-vig market = 1/odds
> normalised to 1), where **w depends on match tightness** `t = max(p_home,p_draw,p_away)` —
> lean on the model when lopsided, on the market when tight (the shape Phase B-1 proved).
>
> Honest constraint, state it and respect it: the weight **cannot be numerically optimised**
> — the 3,343-match backtest has no odds, and the live model↔market overlap is only ~23
> games. So:
> 1. **Pre-register first** — before any blended score, write `PREREG_BLEND.md` with an exact
>    frozen `w(t)` curve whose *shape* comes from B-1: w≈0.25 at t≈0.40 (coin-flip) rising
>    smoothly (logistic or linear in t) to w≈0.75 at t≥0.70 (lopsided). Justify from the
>    diagnostic, then lock it.
> 2. **Evaluate, clearly labelled:** (a) frozen blend vs model vs market on the 23-overlap as
>    an *in-sample sanity check* (do NOT tune on it); (b) create a **forward** tally CSV that
>    appends blend/model/market RPS for each newly-graded match that has a captured odds line
>    — that forward record is the real test. Reuse the exact RPS/Brier/log-loss from
>    `18_evaluate.py` so numbers reconcile.
>
> Output: `20_blend.py`, `PREREG_BLEND.md`, a printed model/market/blend RPS table (labelled
> in-sample), `blend_forward.csv`, one-paragraph plain-English reading. Show the blend
> computed by hand for one coin-flip and one lopsided match. Update devlog (ses15).

---

## PROMPT — Phase C (v2 research branch; frozen now, promoted only post-tournament)

> Continuing WC2026. Run `date`; read `CLAUDE.md`, `LEARN.md`, `EVAL_REPORT.md`,
> `05_backtest.py`, `17_model_bivpois.py`, latest devlog; build todo and confirm. The official
> `v1_poisson` stays FROZEN and live predictions are untouched — this is a research branch
> evaluated only on the walk-forward backtest.
>
> Goal: rigorously test candidate v2 model structures against the frozen model on
> **out-of-sample walk-forward RPS** (same protocol as `05_backtest.py`: train on past only,
> monthly refit, no leakage). Promote nothing that doesn't beat the frozen model's RPS and
> stay calibrated. Reuse the RPS/Brier/log-loss + calibration code from `18_evaluate.py`.
>
> Candidates, in priority order, each vs the frozen baseline on the 3,343-match backtest:
> 1. **Bivariate Poisson** (`17_model_bivpois.py`) — does modelling the two teams' goals as
>    correlated beat independent-Poisson + Dixon-Coles out-of-sample, or is it a wash? Report
>    ΔRPS and whether the correlation parameter is stable.
> 2. **Time-varying team strengths** — replace near-static strengths with an Elo-style decay
>    or a state-space random-walk on attack/defence; test if tracking within-season form
>    improves out-of-sample RPS.
> 3. **Hierarchical shrinkage for low-cap nations** — partial-pool minnow teams toward a
>    prior instead of the hard `min_matches=30` cutoff; test calibration on those teams.
>
> Pre-register the evaluation rule (beat frozen RPS by a margin that survives walk-forward
> variance) BEFORE looking at results. Output: `V2_RESEARCH.md` with a comparison table
> (frozen vs each candidate: RPS, Brier, ECE), a chart per candidate, and an explicit verdict
> — promote / park (with the number) for each. Nothing goes live until after the WC. Update
> devlog (ses16).

---

## PROMPT — Phase D (keep the discipline running; ops hardening)

> Continuing WC2026. Run `date`; read `CLAUDE.md`, `LEARN.md`, latest devlog; build todo and
> confirm. Frozen model and `sportfun/` untouched.
>
> Make the live discipline low-effort and provably honest:
> 1. **One-command daily update** — a script (e.g. `21_daily.py`) that fetches the latest
>    finished results, logs them via the existing `08_log_result.py` path (fail-loud on
>    team-name mismatches), runs `06_grade.py` + `18_evaluate.py`, and prints the refreshed
>    scoreboard (hits, RPS, Brier, draw rate, model-vs-market). No more manual per-match grading.
> 2. **Backfill real UTC kickoff times** into `kickoffs.csv` for all 72 fixtures (the
>    "strictly pre-kickoff" integrity check is currently provable for only 26/76 predictions;
>    close that gap), then re-run the `18_evaluate.py` integrity asserts to confirm all PASS
>    against real kickoffs.
> 3. **Weekly refit hook** — a wrapper that runs the pre-registered Monday refit (frozen
>    hyperparameters, logs as `v1_poisson_rN`) and records it in the devlog.
>
> Keep it read-only on the frozen model recipe (refits update strengths only, per the
> pre-registered policy). Output: the scripts, a short `OPS.md` runbook, confirmation the
> integrity asserts now pass on real kickoffs, devlog update (ses17).

---

## Reminders baked into the design
- **B-2 is sample-starved** (market overlap ~23, grows slowly) — its real verdict accrues on
  the forward tally; treat the in-sample number as a sanity check, not proof.
- **C is the data-rich, satisfying one** (full 3,343-match backtest) but its winners only go
  live in July, after the freeze ends.
- **D protects everything else** — run it early so the daily grind is one command and the
  last honesty gap (provable pre-kickoff timestamps) is closed.
