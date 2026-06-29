"""
25_weekly_refit.py — pre-registered weekly refit wrapper.

Pre-registered refit policy (CLAUDE.md, 2026-06-11):
  - Fires every MONDAY on all new results available to that date.
  - Frozen hyperparameters: half_life=2.0, friendly_weight=0.5,
    min_matches=30, rho=-0.08.
  - New predictions logged as v1_poisson_rN (N = refit number, auto-incremented).
  - Hyperparameters locked until WC ends (2026-07-19).

What this script does:
  1. Checks today is Monday (unless --force is passed).
  2. Builds the extended training dataset:
       matches_played.csv (historical through 2026-06-02)
     + newly-graded WC 2026 matches from predictions_log.csv
  3. Fits the Poisson GLM with frozen hyperparameters.
  4. Reads kickoffs.csv to find upcoming matches with no v1_poisson_rN prediction.
  5. Predicts each upcoming match using the updated team strengths.
  6. Appends new predictions to predictions_log.csv as v1_poisson_rN.
  7. Prints a brief devlog entry to copy into the devlog.

Usage:
    python3 25_weekly_refit.py           # runs only on Monday
    python3 25_weekly_refit.py --force   # run any day (testing / makeup)
    python3 25_weekly_refit.py --dry-run # show predictions without writing
"""
import argparse
import csv
import importlib
import os
import sys
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
from scipy.stats import poisson

bt = importlib.import_module("05_backtest")

PRED_LOG      = "predictions_log.csv"
PLAYED_CSV    = "matches_played.csv"
KICKOFFS_CSV  = "kickoffs.csv"
MODEL_PREFIX  = "v1_poisson"

# Frozen hyperparameters (pre-registered 2026-06-08)
HL     = 2.0
FW     = 0.5
MM     = 30
RHO    = -0.08

IST = timezone(timedelta(hours=5, minutes=30))


def next_refit_n():
    """Determine next refit number: count existing v1_poisson_rN rows."""
    with open(PRED_LOG, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    existing = set()
    for r in rows:
        if r["model"].startswith(MODEL_PREFIX + "_r"):
            try:
                n = int(r["model"].split("_r")[1])
                existing.add(n)
            except ValueError:
                pass
    return max(existing, default=0) + 1


def load_extended_matches():
    """Historical matches + graded WC 2026 matches from predictions_log.csv."""
    hist = pd.read_csv(PLAYED_CSV, parse_dates=["date"])

    with open(PRED_LOG, newline="", encoding="utf-8") as f:
        preds = list(csv.DictReader(f))
    graded_wc = [r for r in preds
                 if r["result"] and r["model"].startswith(MODEL_PREFIX)
                 and r["date"] >= "2026-06-11"]  # WC group stage only

    if not graded_wc:
        print("  No graded WC matches yet — using historical data only.")
        return hist

    wc_rows = []
    for r in graded_wc:
        wc_rows.append({
            "date":       pd.Timestamp(r["date"]),
            "home_team":  r["home_team"],
            "away_team":  r["away_team"],
            "home_score": int(float(r["home_score"])),
            "away_score": int(float(r["away_score"])),
            "tournament": "FIFA World Cup",
            "neutral":    r.get("neutral", "False").lower() in ("true", "1"),
        })
    wc_df = pd.DataFrame(wc_rows)
    extended = pd.concat([hist, wc_df], ignore_index=True)
    print(f"  Training data: {len(hist)} historical + {len(wc_df)} graded WC "
          f"= {len(extended)} total matches")
    return extended


def predict_match(model, teams, home, away, neutral=True):
    """Return (p_home, p_draw, p_away) or None if team unknown."""
    if home not in teams or away not in teams:
        return None
    return bt.predict_probs(model, teams, home, away, neutral, rho=RHO)


def load_upcoming_to_predict(model_version):
    """Find matches in kickoffs.csv with no prediction yet for this version."""
    kicks = {}
    if os.path.exists(KICKOFFS_CSV):
        for r in csv.DictReader(open(KICKOFFS_CSV)):
            kicks[(r["home"], r["away"])] = r["commence_utc"]

    with open(PRED_LOG, newline="", encoding="utf-8") as f:
        preds = {(r["home_team"], r["away_team"])
                 for r in csv.DictReader(f)
                 if r["model"] == model_version}

    now = datetime.now(timezone.utc)
    upcoming = []
    for (home, away), ko_str in kicks.items():
        if (home, away) in preds:
            continue  # already predicted by this model version
        try:
            ko = datetime.fromisoformat(ko_str.replace("Z", "+00:00"))
        except ValueError:
            continue
        if ko > now:
            upcoming.append((home, away, ko, ko_str))
    upcoming.sort(key=lambda x: x[2])
    return upcoming


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force",   action="store_true",
                    help="run even if today is not Monday")
    ap.add_argument("--dry-run", action="store_true",
                    help="print predictions without writing to predictions_log.csv")
    args = ap.parse_args()

    now     = datetime.now(IST)
    now_utc = datetime.now(timezone.utc)

    print("=" * 62)
    print(f"25_weekly_refit.py — {now.strftime('%A %Y-%m-%d %H:%M IST')}")
    print("=" * 62)

    # ── Monday gate ───────────────────────────────────────────────────────────
    if not args.force and now.weekday() != 0:  # 0 = Monday
        print(f"\nToday is {now.strftime('%A')} — refit runs on Mondays only.")
        print("Use --force to override.")
        sys.exit(0)
    if args.force and now.weekday() != 0:
        print(f"  [--force] running on {now.strftime('%A')} (not Monday)")

    refit_n = next_refit_n()
    model_version = f"{MODEL_PREFIX}_r{refit_n}"
    print(f"\nRefit #{refit_n} → model version: {model_version}")
    print(f"Frozen hyperparameters: HL={HL}  FW={FW}  min_matches={MM}  rho={RHO}")

    # ── Build extended training set ───────────────────────────────────────────
    print("\n── Building training set ──")
    matches = load_extended_matches()

    # ── Fit the model on all data up to now ───────────────────────────────────
    # fit_model expects a tz-naive datetime (matches_played.csv dates are tz-naive)
    ref_date = now_utc.replace(tzinfo=None)
    print(f"\n── Fitting GLM (ref_date={ref_date.date()}) ──")
    model, teams = bt.fit_model(matches, ref_date, HL, FW, MM)
    if model is None:
        print("ERROR: fit_model returned None (not enough data?)")
        sys.exit(1)
    print(f"  Teams in model: {len(teams)}  Intercept: {model['intercept']:.4f}")

    # ── Find upcoming matches to predict ──────────────────────────────────────
    upcoming = load_upcoming_to_predict(model_version)
    print(f"\n── Upcoming matches to predict ({len(upcoming)}) ──")
    if not upcoming:
        print("  Nothing to predict — all kickoff matches already have predictions.")
        print("  (Run 14_fetch_odds.py --refresh-schedule to update kickoffs.csv)")
        sys.exit(0)

    # ── Predict ───────────────────────────────────────────────────────────────
    new_rows = []
    skipped  = []
    print(f"\n  {'match':<44}{'H%':>5}{'D%':>5}{'A%':>5}  pick")
    for home, away, ko, ko_str in upcoming:
        probs = predict_match(model, teams, home, away, neutral=True)
        if probs is None:
            skipped.append((home, away))
            print(f"  {home} vs {away}  → SKIP (team not in model)")
            continue
        ph, pd_, pa = probs
        pick = "home" if ph >= pd_ and ph >= pa else ("draw" if pd_ >= pa else "away")
        ko_date = ko.strftime("%Y-%m-%d")
        print(f"  {home[:20]:<20} vs {away[:20]:<20}  "
              f"{ph:.0%}{pd_:.0%}{pa:.0%}  {pick}")
        new_rows.append({
            "timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
            "date":          ko_date,
            "home_team":     home,
            "away_team":     away,
            "neutral":       "True",
            "p_home":        f"{ph:.4f}",
            "p_draw":        f"{pd_:.4f}",
            "p_away":        f"{pa:.4f}",
            "pick":          pick,
            "model":         model_version,
            "home_score":    "",
            "away_score":    "",
            "result":        "",
            "ml_score":      "",
        })

    if skipped:
        print(f"\n  Skipped {len(skipped)} matches (team not in model):")
        for h, a in skipped:
            print(f"    {h} vs {a}")

    # ── Write to predictions_log.csv ──────────────────────────────────────────
    if args.dry_run:
        print(f"\n[DRY-RUN] would append {len(new_rows)} rows; no file written.")
    else:
        with open(PRED_LOG, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            existing   = list(reader)
        all_rows = existing + new_rows
        with open(PRED_LOG, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames,
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\n  ✓ Appended {len(new_rows)} predictions to {PRED_LOG} "
              f"(model={model_version})")

    # ── Devlog entry (copy into devlog/sesN.md) ───────────────────────────────
    print(f"""
── Devlog entry (copy into devlog/sesN.md) ──────────────────────
Refit #{refit_n} — {now.strftime('%Y-%m-%d')}
  Model version: {model_version}
  Training data: historical + {sum(1 for r in new_rows if True)} graded WC matches
  Predicted:     {len(new_rows)} upcoming KO matches
  HL={HL}  FW={FW}  mm={MM}  rho={RHO}  (FROZEN — no hyperparameter changes)
──────────────────────────────────────────────────────────────────""")


if __name__ == "__main__":
    main()
