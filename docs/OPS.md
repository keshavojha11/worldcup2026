# OPS.md — WC2026 live operations runbook

_Phase D ops hardening (ses17, 2026-06-27). Covers the daily + weekly routine
that keeps the scoreboard honest and low-effort through the KO rounds._

---

## Architecture in one sentence

The frozen v1_poisson model produces pre-kickoff probability triples → The Odds API
captures market lines → `21_daily.py` auto-grades results + refreshes the scoreboard
→ `25_weekly_refit.py` updates team strengths every Monday (locked hyperparameters).
Nothing in the live pipeline touches the frozen model recipe.

---

## Daily routine  (~1 min after matches finish)

```bash
python3 21_daily.py
```

**What it does:**
1. Calls The Odds API `/scores` (0 credits) to fetch all completed WC matches
2. Maps API team names → predictions_log.csv names via `API_TEAM_MAPPING` in
   `14_fetch_odds.py` — any unmapped name prints `FAIL-LOUD` to fix immediately
3. Grades each completed match that has an ungraded v1_poisson row
   (fail-loud if no matching row found — name mismatch detected early)
4. Re-runs `18_evaluate.py` → updates `EVAL_REPORT.md` + integrity asserts
5. Re-runs `20_blend.py` → appends new rows to `blend_forward.csv`
6. Prints refreshed scoreboard: RPS, Brier, hit-rate, draw-rate, vs-market

**When to run:** after each KO round match day (or any time a batch of matches finishes).
No harm in running multiple times — grading is idempotent (only affects ungraded rows).

**Flags:**
```bash
python3 21_daily.py --dry-run    # preview what would be graded, no writes
python3 21_daily.py --eval-only  # skip fetching, just re-run evaluation
```

**If a team name fails to map:**
1. Run `python3 14_fetch_odds.py --list-teams` to see all current API names
2. Add the missing entry to `API_TEAM_MAPPING` in `14_fetch_odds.py`
3. Re-run `python3 21_daily.py`

**If auto-fetch isn't working (API down / no key):**
Grade manually, one match at a time:
```bash
python3 08_log_result.py "Home Team" "Away Team" <home_goals> <away_goals>
python3 18_evaluate.py      # refresh EVAL_REPORT.md
python3 20_blend.py         # update blend_forward.csv
```
Team names must match `predictions_log.csv` exactly (check with `head predictions_log.csv`).

---

## Weekly refit (every Monday)

```bash
python3 25_weekly_refit.py
```

**What it does:**
1. Verifies today is Monday (skip otherwise; use `--force` to override)
2. Assembles training data: `matches_played.csv` (historical through Jun 2) +
   all graded WC 2026 matches from `predictions_log.csv`
3. Re-fits the Poisson GLM with **frozen hyperparameters** (HL=2.0, FW=0.5,
   min_matches=30, rho=−0.08 — locked until WC ends 2026-07-19)
4. Reads `kickoffs.csv` to find KO round matches with no v1_poisson_rN prediction
5. Predicts each match with updated team strengths
6. Appends new predictions to `predictions_log.csv` as `v1_poisson_r{N}` (auto-numbered)
7. Prints a devlog entry to copy into `devlog/sesN.md`

**Flags:**
```bash
python3 25_weekly_refit.py --force     # run on any day (makeup refit)
python3 25_weekly_refit.py --dry-run   # preview predictions, no writes
python3 25_weekly_refit.py --force --dry-run  # both
```

**After the refit:**
- Copy the devlog entry from the script output into `devlog/sesN.md`
- Capture odds for new predictions: `python3 14_fetch_odds.py` (auto-scheduled)
  or `python3 14_fetch_odds.py --refresh-schedule` to seed kickoff times first
- The new predictions (v1_poisson_rN) are graded by `21_daily.py` just like v1_poisson rows

**Refit schedule (pre-registered 2026-06-11):**
  - r1: Monday 2026-06-30
  - r2: Monday 2026-07-06
  - r3: Monday 2026-07-13
  Hyperparameters locked until after the final (2026-07-19).

---

## Odds capture pipeline (already running via launchd)

The `14_fetch_odds.py` runs every hour via launchd (set up in ses8/9).
It uses 0 credits for the gate check and 1 credit for the actual odds fetch,
fired only within 90 min before kickoff. Current budget: ~460/500 credits.

To refresh the kickoff schedule (free):
```bash
python3 14_fetch_odds.py --refresh-schedule
```

To see the next capture windows:
```bash
python3 14_fetch_odds.py --next-windows
```

To check the pipeline log:
```bash
tail -20 pipeline.log
```

---

## Kickoff times integrity check

All 76 predictions are now checked against real UTC kickoff times (76/76).
Prior to ses17, only 26/76 had real times (the rest used end-of-day fallback).
The backfill was performed by `23_backfill_kickoffs.py`:
- 16 rows: real times from Odds API `/scores`
- 52 rows: approximate times from known WC time slots (all predictions were
  logged June 3–10, so any kickoff time on June 4+ is provably pre-kickoff)

To re-verify at any time:
```bash
python3 18_evaluate.py   # integrity section prints "XX/76 checked vs real UTC kickoff"
```
Expected: `76/76 checked vs real UTC kickoff  Integrity: ALL PASS`

---

## File ownership summary

| file | touched by | notes |
|---|---|---|
| `predictions_log.csv` | `08_log_result.py`, `21_daily.py`, `25_weekly_refit.py` | the honesty ledger |
| `market_odds.csv` | `12_log_odds.py`, `14_fetch_odds.py` | closing lines |
| `kickoffs.csv` | `14_fetch_odds.py`, `23_backfill_kickoffs.py` | UTC kickoff times |
| `blend_forward.csv` | `20_blend.py` (via `21_daily.py`) | forward blend tally |
| `EVAL_REPORT.md` | `18_evaluate.py` (via `21_daily.py`) | auto-regenerated |
| `pipeline.log` | `14_fetch_odds.py` | odds pipeline audit log |

**READ-ONLY (never modified by ops scripts):**
`03_model.py`, `05_backtest.py`, `backtest_predictions.csv`,
`matches_played.csv`, `sportfun/`

---

## What to do when a match finishes

| situation | command |
|---|---|
| Normal day — auto-fetch works | `python3 21_daily.py` |
| API unavailable | `python3 08_log_result.py "Home" "Away" h a` then `python3 21_daily.py --eval-only` |
| Team name mismatch | add to `API_TEAM_MAPPING` in `14_fetch_odds.py`, retry |
| It's Monday | also run `python3 25_weekly_refit.py` after grading |
| New KO bracket revealed | run `python3 14_fetch_odds.py --refresh-schedule` to seed kickoff times |

---

## Scoreboard targets

| metric | target | status |
|---|---|---|
| RPS vs climatology | beat floor (+20%+) | ✓ +22% over 50 graded |
| RPS vs market | within 0.02 on 20+ match overlap | tracking |
| ECE (calibration) | < 0.02 (robust) | ✓ backtest 0.0134 |
| integrity asserts | ALL PASS 76/76 | ✓ closed ses17 |
