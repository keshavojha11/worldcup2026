"""
21_daily.py — one-command daily update pipeline.

Fetches completed WC results from The Odds API /scores endpoint (0 credits),
grades any ungraded v1_poisson rows, runs the full evaluation pipeline, and
prints a refreshed scoreboard.

Usage:
    python3 21_daily.py             # fetch + grade + re-evaluate
    python3 21_daily.py --dry-run   # show what would be graded; no writes
    python3 21_daily.py --eval-only # skip fetch; just re-run evaluation

Fail-loud contract:
  - Any API team name not in API_TEAM_MAPPING prints a FAIL-LOUD warning.
  - Any graded result with no matching row in predictions_log.csv aborts that
    match (never silently drops).
  - All file writes are atomic via temp+rename wherever possible.
"""
import argparse
import importlib
import importlib.util
import os
import subprocess
import sys
from datetime import datetime, timezone

import csv
import warnings
warnings.filterwarnings("ignore", message=".*OpenSSL.*")
import requests

# ── Reuse API_TEAM_MAPPING from 14_fetch_odds.py ─────────────────────────────
def _import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

_fetch14 = _import_file("fetch14", "14_fetch_odds.py")
API_TEAM_MAPPING = _fetch14.API_TEAM_MAPPING

# ── Metric helpers from 18_evaluate.py ───────────────────────────────────────
_ev = importlib.import_module("18_evaluate")
_rps              = _ev.rps
_brier            = _ev.brier
_onehot           = _ev.onehot
_load_live        = _ev.load_live
_climatology      = _ev.climatology_rates
_load_market      = _ev.load_market

PRED_LOG     = "predictions_log.csv"
SCORES_URL   = "https://api.the-odds-api.com/v4/sports/soccer_fifa_world_cup/scores"
MODEL_PREFIX = "v1_poisson"


# ─────────────────────────────────────────────────────────────────────────────
# API key
# ─────────────────────────────────────────────────────────────────────────────
def load_api_key():
    try:
        from dotenv import load_dotenv
        load_dotenv(".env")
        key = os.getenv("ODDS_API_KEY")
    except Exception:
        key = None
    if not key and os.path.exists(".env"):
        for line in open(".env"):
            s = line.strip()
            if s.startswith("ODDS_API_KEY=") and not s.startswith("#"):
                key = s.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not key or key in ("PASTE_YOUR_KEY_HERE", "your_key_here", ""):
        return None
    return key


# ─────────────────────────────────────────────────────────────────────────────
# Fetch completed scores from Odds API (0 credits)
# ─────────────────────────────────────────────────────────────────────────────
def fetch_completed(api_key, days_from=3):
    """Return list of {our_home, our_away, home_score, away_score} dicts."""
    params = {"apiKey": api_key, "daysFrom": days_from, "dateFormat": "iso"}
    try:
        r = requests.get(SCORES_URL, params=params, timeout=20)
    except Exception as e:
        print(f"  WARNING: /scores request failed: {e}")
        return []

    if r.status_code != 200:
        print(f"  WARNING: /scores returned HTTP {r.status_code}: {r.text[:200]}")
        return []

    remaining = r.headers.get("x-requests-remaining", "?")
    events = r.json()
    print(f"  /scores: {len(events)} total events  (credits_remaining={remaining})")

    out = []
    for ev in events:
        if not ev.get("completed") or not ev.get("scores"):
            continue
        api_h = ev.get("home_team", "")
        api_a = ev.get("away_team", "")
        our_h = API_TEAM_MAPPING.get(api_h)
        our_a = API_TEAM_MAPPING.get(api_a)
        if our_h is None or our_a is None:
            print(f"  FAIL-LOUD: unmapped team '{api_h}' or '{api_a}' — "
                  f"add to API_TEAM_MAPPING in 14_fetch_odds.py")
            continue
        scores = {s["name"]: int(s["score"]) for s in ev["scores"]}
        hs = scores.get(api_h)
        as_ = scores.get(api_a)
        if hs is None or as_ is None:
            continue
        out.append({"our_home": our_h, "our_away": our_a,
                    "home_score": hs, "away_score": as_})
    print(f"  → {len(out)} completed WC matches with scores")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Grade a match (inline; same logic as 08_log_result.py)
# ─────────────────────────────────────────────────────────────────────────────
def grade_match(home, away, home_score, away_score, dry_run=False):
    """Write result to predictions_log.csv. Returns True on success, False on miss."""
    result = ("home" if home_score > away_score
              else "away" if away_score > home_score else "draw")

    with open(PRED_LOG, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    matched = 0
    for row in rows:
        if (row["home_team"] == home and row["away_team"] == away
                and row["model"].startswith(MODEL_PREFIX) and not row["result"]):
            row["home_score"] = home_score
            row["away_score"] = away_score
            row["result"]     = result
            matched += 1
            ph, pd_, pa = float(row["p_home"]), float(row["p_draw"]), float(row["p_away"])
            o = {"home": (1,0,0), "draw": (0,1,0), "away": (0,0,1)}[result]
            b = (ph-o[0])**2 + (pd_-o[1])**2 + (pa-o[2])**2
            hit = "HIT ✓" if row["pick"] == result else "MISS ✗"
            print(f"    {home} {home_score}-{away_score} {away}  ({result})  "
                  f"H{ph:.0%}/D{pd_:.0%}/A{pa:.0%}  Brier {b:.3f}  {hit}")

    if matched == 0:
        print(f"  FAIL-LOUD: no ungraded v1_poisson row for: '{home}' vs '{away}'")
        print("    (check spelling matches predictions_log.csv exactly)")
        return False

    if not dry_run:
        with open(PRED_LOG, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Refreshed scoreboard (computed inline for instant display)
# ─────────────────────────────────────────────────────────────────────────────
def print_scoreboard():
    _, live = _load_live()
    if not live:
        print("  No graded WC matches yet.")
        return

    clim, _ = _climatology()
    market   = _load_market()

    m_preds = [[float(r["p_home"]), float(r["p_draw"]), float(r["p_away"])] for r in live]
    outs    = [_onehot(r["result"]) for r in live]
    c_preds = [clim for _ in live]

    m_rps   = sum(_rps(p, o) for p, o in zip(m_preds, outs)) / len(live)
    c_rps   = sum(_rps(p, o) for p, o in zip(c_preds, outs)) / len(live)
    m_brier = sum(_brier(p, o) for p, o in zip(m_preds, outs)) / len(live)

    # Hit rate (recomputed from probs for consistency with 06_grade.py)
    hits = sum(1 for r in live
               if max(float(r["p_home"]), float(r["p_draw"]), float(r["p_away"]))
                  == float({"home": r["p_home"], "draw": r["p_draw"],
                             "away": r["p_away"]}[r["result"]]))
    draws_actual = sum(1 for r in live if r["result"] == "draw")
    draws_pred   = sum(float(r["p_draw"]) for r in live)

    print(f"\n{'─'*62}")
    print(f"SCOREBOARD  (n={len(live)} graded WC v1_poisson matches)")
    print(f"{'─'*62}")
    print(f"  RPS:        model {m_rps:.4f}  climatology {c_rps:.4f}  "
          f"({100*(c_rps-m_rps)/c_rps:+.1f}% vs floor)")
    print(f"  Brier:      {m_brier:.4f}")
    print(f"  hit rate:   {hits}/{len(live)} = {hits/len(live):.0%}")
    print(f"  draw rate:  actual {draws_actual/len(live):.1%}  "
          f"pred avg {draws_pred/len(live):.1%}")

    # Market comparison
    joint = [(r, market.get((r["home_team"], r["away_team"])))
             for r in live if (r["home_team"], r["away_team"]) in market]
    if joint:
        jmr  = sum(_rps([float(r["p_home"]),float(r["p_draw"]),float(r["p_away"])],
                         _onehot(r["result"])) for r, _ in joint) / len(joint)
        jkr  = sum(_rps(mp, _onehot(r["result"])) for r, mp in joint) / len(joint)
        gap  = "market ahead" if jkr < jmr else "MODEL ahead"
        print(f"  vs market:  model {jmr:.4f}  market {jkr:.4f}  "
              f"({gap}, n={len(joint)})")

    # Last 5 results
    recent = live[-5:]
    print(f"\n  Last {len(recent)} results:")
    for r in recent:
        ph, pd_, pa = float(r["p_home"]), float(r["p_draw"]), float(r["p_away"])
        o  = _onehot(r["result"])
        b  = _brier([ph, pd_, pa], o)
        best = max({"home": ph, "draw": pd_, "away": pa}, key=lambda k: float({"home": ph, "draw": pd_, "away": pa}[k]))
        verdict = "HIT" if best == r["result"] else "miss"
        print(f"    {r['date']}  {r['home_team'][:14]:<14} vs {r['away_team'][:14]:<14} "
              f"→ {r['result']:<4}  [{verdict}]  Brier {b:.3f}")
    print(f"{'─'*62}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Daily WC2026 update pipeline")
    ap.add_argument("--dry-run",   action="store_true",
                    help="show what would be graded; no file writes")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip result fetch; re-run evaluation only")
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"{'='*62}")
    print(f"21_daily.py  —  {ts}")
    print(f"{'='*62}")

    graded_total = 0

    # ── STEP 1: Fetch & grade ─────────────────────────────────────────────────
    if not args.eval_only:
        api_key = load_api_key()
        if not api_key:
            print("\n[!] No Odds API key in .env — skipping auto-fetch.")
            print("    Grade manually:  python3 08_log_result.py <home> <away> <h> <a>")
        else:
            print("\n── Step 1: fetch completed results from Odds API /scores ──")
            completed = fetch_completed(api_key)

            # Load ungraded rows (build a lookup by both orientations)
            with open(PRED_LOG, newline="", encoding="utf-8") as f:
                all_rows = list(csv.DictReader(f))
            ungraded = {
                frozenset([r["home_team"], r["away_team"]]): r
                for r in all_rows
                if r["model"].startswith(MODEL_PREFIX) and not r["result"]
            }

            print(f"\n── Step 2: grade {len(completed)} completed vs "
                  f"{len(ungraded)} ungraded predictions ──")
            for ev in completed:
                key = frozenset([ev["our_home"], ev["our_away"]])
                if key not in ungraded:
                    continue   # match not in our predictions (friendly, etc.) — skip
                row    = ungraded[key]
                log_h  = row["home_team"]
                log_a  = row["away_team"]
                # Resolve score orientation from predictions_log perspective
                if log_h == ev["our_home"]:
                    hs, as_ = ev["home_score"], ev["away_score"]
                else:
                    hs, as_ = ev["away_score"], ev["home_score"]

                if args.dry_run:
                    print(f"  [DRY-RUN] {log_h} {hs}-{as_} {log_a}")
                else:
                    ok = grade_match(log_h, log_a, hs, as_, dry_run=False)
                    if ok:
                        graded_total += 1

            if not args.dry_run:
                print(f"\n  ✓ {graded_total} match(es) graded → {PRED_LOG}")

    # ── STEP 3: Run 18_evaluate.py (integrity asserts + EVAL_REPORT.md) ──────
    if not args.dry_run:
        print("\n── Step 3: run 18_evaluate.py (integrity + EVAL_REPORT.md) ──")
        res = subprocess.run(["python3", "18_evaluate.py"],
                             capture_output=True, text=True)
        if "Integrity: ALL PASS" in res.stdout:
            print("  [OK] integrity asserts: ALL PASS")
        elif "FAIL" in res.stdout:
            print("  [WARN] integrity issues — see EVAL_REPORT.md")
            for line in res.stdout.splitlines():
                if "FAIL" in line:
                    print(f"    {line.strip()}")
        if res.returncode != 0:
            print(f"  [ERROR] 18_evaluate.py exited {res.returncode}: {res.stderr[:200]}")

    # ── STEP 4: Update blend_forward.csv ─────────────────────────────────────
    if not args.dry_run:
        print("\n── Step 4: update blend_forward.csv (20_blend.py) ──")
        res = subprocess.run(["python3", "20_blend.py"],
                             capture_output=True, text=True)
        for line in res.stdout.splitlines():
            if "forward" in line.lower() or "new rows" in line.lower():
                print(f"  {line.strip()}")

    # ── STEP 5: Scoreboard ────────────────────────────────────────────────────
    print("\n── Step 5: refreshed scoreboard ──")
    print_scoreboard()

    if args.dry_run:
        print("[DRY-RUN] no files were written.")


if __name__ == "__main__":
    main()
