# LEARN.md — Understand this project from the ground up

A single read-through guide, built from the absolute basics up to where we are now.
Everything here maps to *your* files and *your* numbers. Read it in order. There's a
glossary at the bottom.

---

## Part 0 — What this project actually is (one paragraph)

It's a machine that takes two teams and a venue and outputs **three numbers that add
to 100%**: the chance of a home win, a draw, and an away win. We publish those numbers
*before* kickoff, then after the match we score how good they were. The whole project
is: (1) build the machine, (2) prove it's good using history, (3) run it live and grade
it honestly. That's it. Everything in the folder serves one of those three jobs.

The guiding belief: **we are not predicting results, we are estimating probabilities.**
"France 53%" is not a claim that France will win. It's a claim that if this exact match
were played many times, France wins about 53 of every 100. You can't be "wrong" about a
single 53% call. You can only be wrong *on average, over many calls* — and that is
measurable. Hold onto this; it's the whole philosophy.

---

## Part 1 — The basics: probability, model, prediction

**Probability** = a number from 0 to 1 (or 0–100%) measuring how likely something is.
Three mutually exclusive outcomes (home/draw/away) must sum to 1.

**A model** = a rule that turns inputs (the two teams) into outputs (the three
probabilities). Ours is a *statistical* model: it learned its rule from history rather
than us hand-writing it.

**"Predicting a match"** for us means producing the probability distribution
[P(home), P(draw), P(away)], plus optionally the single most-likely scoreline. It does
**not** mean calling a winner. Calling a winner is just "which of the three is biggest,"
and we track it (hit-rate) only as a rough sanity check — it is **not** the real metric
(Part 5 explains why).

---

## Part 2 — The core engine: goals as dice rolls

This is the heart. Read it twice.

### 2a. Goals follow a Poisson distribution
Football goals are rare, independent-ish events that happen at some average rate over 90
minutes. The math object for "rare events at an average rate" is the **Poisson
distribution**. It takes ONE number, called **lambda (λ) = the expected number of
goals**, and turns it into the probability of seeing exactly 0, 1, 2, 3… goals.

Example: if a team's λ = 1.5 expected goals, Poisson says:
- P(0 goals) ≈ 22%, P(1) ≈ 33%, P(2) ≈ 25%, P(3) ≈ 13%, P(4) ≈ 5%, …

So the entire problem reduces to: **find the right λ for each team in a given match.**

### 2b. Where λ comes from: attack, defence, home edge
Each team has an **attack strength** (how much it lifts its own scoring) and a
**defence weakness** (how much it lets opponents score). Playing at home adds a bit.
We combine them like this:

```
log(λ_for_team_A) = intercept + attack[A] + defence[B] + home_edge (if A is home & not neutral)
```

Why `log`? Two reasons: it keeps λ positive (you can't score −1 goals), and it makes the
effects **multiplicative** — a strong attack *multiplies* scoring rather than adding a
flat amount. To get λ you exponentiate: `λ = exp(intercept + attack + defence + home)`.
This structure (a linear formula inside an exp, predicting a count) is called a
**Poisson regression / GLM** (Generalised Linear Model). That phrase just means "linear
model for count data."

Your frozen numbers: home edge coefficient ≈ +0.24, and `exp(0.24) ≈ 1.27`, i.e. playing
at home multiplies a team's expected goals by about **1.27×**. That's the `×1.27` you've
seen in the logs.

### 2c. From two λ's to match probabilities (the scoreline grid)
Now each team has its own λ. Treat the two scores as independent Poisson draws and build
a **grid** of every scoreline:

```
grid[i][j] = P(home scores i) × P(away scores j)
```

Tiny worked example, λ_home = 1.5, λ_away = 1.0:
- The cell for 1–0 = P(home=1)×P(away=0) = 0.33 × 0.37 ≈ 0.12
- Do this for all i,j up to ~10.

Then collapse the grid into three numbers:
- **P(home win)** = sum of all cells where i > j (below the diagonal)
- **P(draw)** = sum of the diagonal cells (i = j: 0-0, 1-1, 2-2…)
- **P(away win)** = sum where j > i (above the diagonal)
- The **most-likely scoreline** = the single biggest cell.

That's how `47/29/24`-type numbers are born: from two λ's and a grid.

### 2d. The Dixon-Coles tweak (the `rho`)
Pure independent Poisson slightly **under-predicts** the very common low scores (0-0,
1-1) because real teams adjust to the score. **Dixon-Coles** is a small correction that
nudges the four lowest-scoreline cells. The strength of the nudge is one number,
**rho (ρ)**. You *learned* yours (ρ = −0.08) by trying values and picking the one that
scored best out-of-sample. Negative ρ = slightly more draws than independence implies.

**That's the entire model.** Attack + defence + home → two λ → grid → three
probabilities, with a small draw correction. Everything else is plumbing and judging.

---

## Part 3 — Training: how the strengths get learned

We never hand-set the attack/defence numbers. We **fit** them to history.

### 3a. The reshape trick
A match "Brazil 2–1 Croatia" contains two scoring facts: Brazil scored 2 (Brazil attack
vs Croatia defence, at home), and Croatia scored 1 (Croatia attack vs Brazil defence,
away). So we split every historical match into **two rows**, one per scoring team. Then
we fit one big Poisson regression over all those rows. The fitted coefficients it spits
out *are* attack[team] and defence[team] for every team, plus the home edge. (See
`03_model.py`, the `long = concat(home_rows, away_rows)` step.)

### 3b. Weighting: not all matches count equally
Two knobs decide how much each historical match influences the strengths:
- **Recency (half-life = 2 years):** a match's weight halves every 2 years. A game from
  2026 counts fully; one from 2022 counts ~¼. Form drifts, so old games matter less.
- **Competition (friendlies × 0.5):** friendlies are noisy (rotated squads, low
  intensity), so they count half as much as competitive games.

These were deliberate choices (called out in the code as "magic numbers" to eventually
learn rather than guess).

### 3c. Dropping minnows (`min_matches = 30`)
A team with very few games has an unreliable, unstable strength estimate (and can even
break the math — "separation"). So we only keep teams with ≥30 matches since 2010.

### 3d. The freeze
On 2026-06-08 you **froze** the model: half_life=2.0, friendly_weight=0.5,
min_matches=30, rho=−0.08. Frozen means: during the tournament you do **not** change the
recipe, so you can't fool yourself into tuning it to fit results you've already seen.
The only thing that updates is team strengths, **refit weekly** on new results with the
*same* frozen recipe (pre-registered before any WC match, so outcomes can't bias it).
This discipline is *why* the project is trustworthy. It also means the itch to "improve
the model" mid-tournament is intentionally blocked.

---

## Part 4 — The codebase, file by file (what represents what)

Think of the numbered scripts as a story in order. Inputs are CSVs; the honesty ledger
is `predictions_log.csv`.

**Raw data (inputs):**
- `results.csv` — 49,368 international matches, 1872→2026. The training history.
- `matches_played.csv` — the cleaned "played" matches used for fitting.
- `fixtures_upcoming.csv` — the 72 World Cup group fixtures (who plays who, where, neutral?).
- `fifaRank.csv` — current FIFA ranking snapshot (used by the old v0 baseline only).
- `goalscorers.csv`, `shootouts.csv` — extra detail (who scored; penalty shootouts).
- `kickoffs.csv` — real UTC kickoff times pulled from the odds API.
- `market_odds.csv` — bookmaker odds we captured (the market benchmark).

**The pipeline (scripts):**
- `01_explore.py` — sanity-check the data. "Look before you trust."
- `02_prep.py` — split history into played vs upcoming; write the clean CSVs.
- `03_model.py` — **the model itself** (Part 2 & 3). Fits attack/defence/home, has
  `predict(home, away, neutral)` → probabilities + scoreline.
- `04_predict_v0.py` — the *old* baseline that turned FIFA-ranking gaps into a win
  probability with hand-tuned constants. Kept for comparison; superseded by the Poisson model.
- `05_backtest.py` — **the proving ground** (Part 5). Walk-forward test on history.
- `06_grade.py` — scores graded predictions (Brier, hit-rate) from `predictions_log.csv`.
- `07_predict_wc.py` — runs the FROZEN model on all 72 fixtures, writes them to the log
  with a pre-kickoff timestamp.
- `08_log_result.py` — after a match, fills in the real score + result.
- `09_model_v2.py` — a tested draw-layer idea that was **worse**, so it was parked
  (honest record of a dead end).
- `10_knockout.py`, `11_simulate.py` — simulate the whole tournament thousands of times
  to get "chance to qualify / reach final / win it" numbers.
- `12_log_odds.py`, `14_fetch_odds.py` — capture bookmaker odds (the market).
- `13_fan_charts.py`, `13_viz_sim.py`, `15_matchday.py` — visualisations / match cards.
- `16_calibration.py` — calibration analysis (Part 5c). **Phase A builds on this.**
- `17_model_bivpois.py` — an experimental *bivariate* Poisson (models the two teams'
  goals as correlated, not independent). Research only — NOT the frozen model.

**The ledger:**
- `predictions_log.csv` — one row per prediction. Columns:
  `timestamp_utc, date, home_team, away_team, neutral, p_home, p_draw, p_away, pick,
  model, home_score, away_score, result, ml_score`. The pre-kickoff timestamp + the
  probabilities are the **honest, immutable record**; score/result get filled in after.
- `devlog/sesN.md` — your learning journal per session.

(The `sportfun/` folder is a separate track — out of scope for this guide by request.)

---

## Part 5 — How we know it's any good (evaluation theory)

You cannot judge a probability on one match. You judge it over **many** matches, with
**proper scoring rules** — metrics designed so that the only way to score well is to
report your *honest* probabilities.

### 5a. Brier score (what you've been using)
For one match, take your three probabilities and the actual outcome written as
(1 for what happened, 0 for the others). Brier = sum of squared differences.

Worked example — Mexico 2–0 South Africa (a home win). Model said home 59.6%, draw 26.1%,
away 14.3%:
```
Brier = (0.596 − 1)² + (0.261 − 0)² + (0.143 − 0)²
      = 0.163      + 0.068        + 0.020
      = 0.251
```
**Lower is better.** 0 = perfect (you said 100% on the right outcome). The "know-nothing"
baseline that always guesses 1/3-1/3-1/3 scores **0.667** — so anything under 0.667 means
you're beating pure ignorance. Average Brier over all graded matches is your headline so far.

### 5b. RPS — the *better* metric for football (Phase A makes this primary)
Brier treats draw-instead-of-away the same as home-instead-of-away. But W/D/L is
**ordered**: home → draw → away is a line. Being "one step off" (predicted home, got
draw) should hurt less than being "two steps off" (predicted home, got away). The
**Ranked Probability Score (RPS)** respects that order by working with *cumulative*
probabilities. It's the standard metric for football forecasting. Your backtest RPS was
**0.1632 vs 0.228 climatology (+28.6% better)**. We'll make live RPS the number we watch.

### 5c. Calibration — "do your 60%s happen 60% of the time?"
Take every match where you said ~60% home. If you're **calibrated**, home actually
happened in ~60% of them. Plot predicted-probability buckets (x) against observed
frequency (y); perfect calibration is the 45° line. This is the **reliability diagram**.
A model can have good calibration but be timid (always near 33%) — so we also care about
**sharpness** (confidence). The goal: as sharp as possible *while staying calibrated*.
Your backtest was well-calibrated across deciles; `16_calibration.py` is where this lives.

### 5d. Baselines — "better than what?"
A score means nothing alone. Compare against:
- **Climatology** — just predict the historical base rates (≈ home 45% / draw 27% /
  away 28%) every time. The dumb-but-not-stupid floor.
- **The market** — bookmaker odds with the bookmaker's margin ("vig") removed. This is
  the **real** benchmark: the closing line aggregates millions of dollars of opinion and
  is extremely hard to beat. **Beating the market on RPS is the definition of skill** in
  this game. You're already capturing odds in `market_odds.csv` for exactly this.

### 5e. Back-testing & walk-forward (why `05_backtest.py` exists)
You can't test a model on data it was trained on (it would just memorise). So we
**walk forward**: stand at some past date, train *only* on matches before it, predict the
next ones, score them, then roll the date forward and refit. This simulates real life —
you only ever know the past. No peeking at the future = **no leakage**. Your backtest did
this over 3,343 out-of-sample matches (2023→2026), monthly refit, and that's where the
"+21.8% Brier, +28.6% RPS, well-calibrated" evidence comes from. **That evidence — not the
live 20 games — is the real proof the model has skill.**

---

## Part 6 — Reading the live results correctly

Live so far: **10/20 picks correct, average Brier 0.639, 8 of 20 matches drawn.**

Two things a beginner misreads and a senior DS reads correctly:
1. **Hit-rate (10/20) is noisy and not the goal.** A model can be perfectly calibrated and
   still "only" pick the winner half the time, because lots of matches genuinely are
   coin-flips. We track it, we don't optimise it.
2. **The draw spike (40–50%) is almost certainly variance, not a broken model.** Your
   backtest showed draw probabilities that matched reality (predicted ≈ observed). Over
   only 20 games, getting 8 draws when ~5–6 were expected is a normal swing. Phase B will
   *quantify* exactly how normal (how many standard deviations). The honest read: 20
   games is a small sample; Brier 0.639 still edges the 0.667 baseline; carry on.

---

## Part 7 — What Phase A builds (now you'll know *why*)

Phase A = **one evaluation harness** that computes, for both the 3,343-match backtest and
the live graded matches:
- Brier, **RPS**, and log-loss,
- for **model vs climatology vs market**,
- plus a calibration curve (reliability diagram).

Why this is the right first move: it replaces the noisy hit-rate you've been emotionally
tracking with the **true** scoreboard — "is the model calibrated, and does it beat the
market on RPS?" That single answer tells you whether the model is genuinely good, and it
points directly at the highest-value future upgrade (blending in the market). It touches
**none** of the frozen model — it only *measures* — so it's completely safe to build now.

---

## Glossary (quick reference)

- **λ (lambda):** expected goals for a team in a match. The one number the model predicts per side.
- **Poisson distribution:** turns λ into P(0,1,2,… goals).
- **Poisson regression / GLM:** the linear-formula-inside-exp that learns attack/defence/home.
- **Attack / Defence coefficient:** learned per-team strengths (how much they lift their own / opponents' scoring).
- **Home edge (×1.27):** multiplier on expected goals for the home, non-neutral side.
- **Scoreline grid:** table of P(every i–j scoreline); collapses to W/D/L.
- **Dixon-Coles / rho (−0.08):** small correction boosting low/drawn scorelines.
- **Half-life (2y):** how fast old matches lose weight in training.
- **Brier score:** mean squared error of probabilities. Lower better; 0.667 = clueless.
- **RPS (Ranked Probability Score):** Brier's order-aware cousin; the right football metric.
- **Log-loss:** punishes confident-and-wrong harshly.
- **Calibration / reliability diagram:** do your stated %s match real frequencies?
- **Sharpness:** how confident (far from 33/33/33) you are.
- **Climatology:** always predict historical base rates. Dumb baseline.
- **Market (de-vigged odds):** bookmaker probabilities with margin removed. The benchmark to beat.
- **Walk-forward backtest:** train on past only, predict forward, no leakage.
- **The freeze:** model recipe locked for the tournament; only weekly strength refits, pre-registered.
- **predictions_log.csv:** the immutable honesty ledger of every pre-kickoff call + result.

---

## Part 8 — Phase A: the real scoreboard we built (`18_evaluate.py`)

Everything up to Part 7 was *the model*. Part 8 is *judging the model* — the evaluation
harness we built, and what it found. This is read-only: it measures, it never changes a
prediction.

### 8a. What the harness does
`18_evaluate.py` loads the graded predictions (`predictions_log.csv`) and the captured
bookmaker lines (`market_odds.csv`) and reports, for three forecasters side by side:
- **the model**, **climatology** (always predict the historical base rates), and **the
  market** (bookmaker odds with the vig removed),
- scored by **Brier, RPS, and log-loss** (RPS is the headline — the order-aware one),
- plus **calibration** curves (live + backtest) and **data-integrity asserts**.

Two honesty rules baked in: model-vs-climatology runs on all **44** live matches, but
model-vs-market only on the **23** that have a captured line; and live calibration is
labelled *suggestive* because 44 points is thin — the **3,343-match backtest** is the
real calibration evidence.

### 8b. The de-vig (turning odds into probabilities)
Bookmakers quote decimal odds. The raw implied probability of an outcome is `1 / odds`.
But those add up to **more** than 1 — the excess is the bookmaker's margin ("vig" or
"overround"). To get fair probabilities you **normalise**: divide each `1/odds` by their
sum so they total 1. Example: odds 2.00 / 3.40 / 3.75 → raw 0.500 / 0.294 / 0.267 (sum
1.061) → de-vigged 0.471 / 0.277 / 0.251. That's the "market probability" we compare against.

### 8c. What it found (the honest result)
- **Model vs climatology, 44 games:** model RPS **0.1610** vs **0.2047** = **+21.4%** over
  the dumb floor — right in line with the backtest's +28.6%. Translation: the model has
  **real, confirmed skill**, and it's behaving live the way the backtest promised (so the
  backtest wasn't overfit).
- **Model vs market, 23 games:** model RPS **0.1909** vs market **0.1750** — the market is
  **ahead by 0.0159**. Beating the closing line is the formal definition of skill; we
  don't (yet), on a small noisy sample. That's expected — almost no public model beats a
  sharp book. "Competitive, slightly behind, undecided" is a good place to be.
- **Calibration:** live ECE 0.0604 (noisy, suggestive); **backtest ECE 0.0134** — nearly
  perfect across all ten probability deciles. *That* is the number we trust.

### 8d. The sharp insight (where skill actually lives)
On those 23 tightly-priced games, the model (0.1909) was **worse than even climatology**
(0.1837) — while on all 44 it beats climatology by 21%. Put together, that says:
**the model's edge is concentrated in lopsided matches** (nailing the 4-0s and 6-0s), and
**in genuinely close games it adds little or slightly hurts** versus just guessing base
rates. This is the same truth as the early "draws everywhere" slump: in a coin-flip game,
committing hard to one side gets punished. It is also exactly where the market beats us —
which tells us the fix isn't "make a better model everywhere," it's **lean on the market
in tight games, trust the model in lopsided ones.**

### Key terms added in Part 8
- **ECE (Expected Calibration Error):** average gap between predicted probability and
  observed frequency across buckets. 0 = perfectly calibrated. Backtest 0.0134 = excellent.
- **De-vig / overround:** removing the bookmaker margin so implied odds sum to 1.
- **Tightness / lopsidedness:** how confident the model is in a match, measured by
  `max(p_home, p_draw, p_away)`. High = lopsided (one outcome dominant); low = coin-flip.

---

## Part 9 — Where we are now (Phase B-1, in progress)

Phase A answered *"is the model good?"* → **yes, calibrated and skilled, market-competitive
but not market-beating.** Phase B-1 (`19_skill_by_tightness.py`) answers the follow-up the
data demanded: **exactly how does the model's edge change as a match gets tighter?** We
bucket both the 3,343-match backtest and the 44 live games by tightness
(coin-flip / lean / clear / lopsided) and measure model-vs-climatology-vs-market RPS in
each tier, plus draw calibration per tier.

The point: the next real upgrade is a **model↔market blend**, and this diagnostic makes it
*targeted* — the blend should weight the market heavily in coin-flip games (where we're
weak) and lean on the model in lopsided ones (where we're strong), instead of a flat mix.
Everything stays frozen for the live tournament; the blend is a pre-registered v2 candidate
to be promoted only if it beats both the frozen model and the market out-of-sample.
