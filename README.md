# World Cup 2026: forecasting in public

[![Live demo](https://img.shields.io/badge/live-scoreboard-5d6e2c)](https://ko-forecast-wc2026.vercel.app)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776ab)

I built a match-prediction model for the 2026 FIFA World Cup and ran it **in public**:
every match gets a probability **before kickoff**, and the full scoreboard, hits *and*
misses, is published. The model is judged on **calibration, not win-rate**.

**Live scoreboard:** https://ko-forecast-wc2026.vercel.app
**Build-in-public:** [@11_ojha](https://x.com/11_ojha) · [@keshav0jha](https://x.com/keshav0jha)

![Model calibration on 3,343 out-of-sample matches](assets/hero_calibration.png)

---

## The idea

Most football "prediction" content tells you who will win and quietly forgets the misses.
This project does the opposite. Every prediction is timestamped before kickoff and locked,
the misses stay on the board, and success is measured by a proper scoring rule. The bar is
not "did the favourite win." It is this: **when I say 70%, does it happen about 70% of the
time.**

## Does it actually work? (the honest numbers)

Validated on a **walk-forward backtest of 3,343 out-of-sample matches** (2023-01 to 2026-06,
train on the past only, monthly refit, no data leakage):

| Metric | Model | Climatology baseline | Edge |
|---|---|---|---|
| Brier | 0.498 | 0.637 | **+21.8%** |
| RPS | 0.163 | 0.228 | **+28.6%** |
| Accuracy | 60.4% | — | — |
| Calibration (ECE) | **0.013** | — | near-perfect |

The reliability curve (above) sits on the diagonal across every probability bucket. During
the tournament itself, the model called **26 of the 32 knockout qualifiers** before a ball
was kicked, and the six it missed were the genuine shocks (Cape Verde advancing above
Uruguay, and so on), which are documented rather than hidden.

## How the model works

A **weighted Poisson GLM** with a **Dixon-Coles** low-score correction:

```
λ_home = exp(intercept + home_edge + attack[home] + defense[away])
λ_away = exp(intercept            + attack[away] + defense[home])
P(i,j) = Poisson(λ_home, i) · Poisson(λ_away, j) · τ(i, j)     # τ = Dixon-Coles, ρ = −0.08
```

Two expected-goals numbers per match give a full scoreline grid, which collapses into Win /
Draw / Loss (and, for knockouts, extra time plus a data-backed shootout coin flip). Each team
is two learned numbers: an attack rating and a defense rating.

**Frozen, pre-registered config** (locked before the tournament, never tuned mid-event):
`half_life = 2.0y`, `friendly_weight = 0.5`, `min_matches = 30`, `ρ = −0.08`, trained on
international matches since 2010. Recency-weighted (a 2019 game counts half as much as a 2021
one) and friendlies down-weighted because they are noisier.

## Why you can trust it

- **Pre-registration.** Hyperparameters were frozen and written down *before* any World Cup
  match. A forecast you can edit after the fact is not a forecast.
- **No leakage.** The backtest only ever trains on matches before the one it predicts.
- **Proper scoring.** Graded with Brier and RPS, not hit-rate, and checked for calibration.
- **Misses published.** The full scoreboard is public, including the model's worst calls.

## Reproduce it

```bash
python3 -m pip install -r requirements.txt     # pandas, numpy, scipy, scikit-learn, statsmodels
cp .env.example .env                           # optional: add an Odds API key for market data
python3 check_reproducibility.py               # smoke test: engine still matches reference outputs
python3 05_backtest.py                          # the walk-forward calibration harness
python3 07_predict_wc.py                        # frozen-model predictions for WC fixtures
python3 18_evaluate.py                          # the proper-scoring scoreboard (Brier/RPS/calibration)
```

(System `python3` 3.9+ recommended; scipy and scikit-learn required.)

## Repo map

| File | What it does |
|---|---|
| `wc_model.py` | The frozen v1_poisson engine (factored out, importable). |
| `check_reproducibility.py` | Smoke test that verifies the frozen engine still matches reference outputs. |
| `03_model.py`, `07_predict_wc.py` | Fit the model; predict WC fixtures. |
| `05_backtest.py` | Walk-forward, no-leakage backtest and tuning rig. |
| `18_evaluate.py` | Proper-scoring scoreboard: Brier, RPS, calibration vs climatology and market. |
| `10_knockout.py`, `26_knockout_r32.py` | Knockout advance probabilities (90' + ET + pens). |
| `27_scorers.py`, `28_dossier.py` | Player scorer-threat layer and per-match dossiers. |
| `site_export.py` | Emits the JSON the live site reads. |
| `predictions_log.csv` | The honesty ledger: one row per pre-kickoff prediction and its result. |
| `docs/LEARN.md` | A ground-up explainer of the whole system. |

## A note on method

This started as a transparent Elo-style baseline and grew into the Poisson model here. Along
the way several "improvements" were tested and **parked** because they did not beat the frozen
model out-of-sample (a flat draw-correction layer, a bivariate-Poisson variant, time-varying
strengths). Those negative results are kept too, because knowing what *does not* help is part
of the work. See `docs/` for the pre-registrations and write-ups.

---

*Predictions are probabilistic, not betting advice. Model frozen before kickoff. Calibration
validated on 3,343 out-of-sample matches with no data leakage.*
