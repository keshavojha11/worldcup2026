"""
12_log_odds.py — log closing 1X2 market odds for a fixture, pre-kickoff.

Usage (manual, the always-works fallback):
    python3 12_log_odds.py "Mexico" "South Africa" 1.65 3.9 5.5 bet365

Why this exists
---------------
After all 104 matches we want to publish "my model vs the betting market" —
the single most credible artifact this project can produce. The closing line
(the final odds just before kickoff) is the market's sharpest forecast, and it
is UNRECOVERABLE after the match: books take the market down and history sites
rarely keep the closing 1X2. So we capture it pre-kickoff, from ONE consistent
source, into market_odds.csv.

What it stores
--------------
Raw decimal odds AND the vig-free implied probabilities.

  Decimal odds -> raw implied prob = 1 / odds.
  Those three raw probs sum to MORE than 1; the excess is the bookmaker's
  margin ("overround" / "vig"). We strip it by normalizing:

      imp_x = (1/odds_x) / (1/odds_h + 1/odds_d + 1/odds_a)

  so imp_h + imp_d + imp_a == 1 and is directly comparable to our model's
  p_home/p_draw/p_away. We also store the overround itself.

Safeguards
----------
* Team names are validated against predictions_log.csv — we only log odds for
  fixtures we actually predicted, with the exact home/away orientation.
* Duplicates (same home+away already logged) are refused — manual entries always
  win; an automated re-run will NOT overwrite an existing row.

Reuse
-----
The core logic is exposed as functions (compute_implied / find_fixture /
already_logged / log_odds) so 14_fetch_odds.py can reuse the SAME validation and
vig-removal by import instead of copy-pasting. `log_odds()` returns a status dict
and never calls sys.exit, so an automated caller can handle failures gracefully.
"""
import sys
from datetime import datetime, timezone

import pandas as pd

ODDS_FILE = "market_odds.csv"
LOG_FILE = "predictions_log.csv"


def die(msg):
    print(f"ERROR: {msg}")
    sys.exit(1)


def compute_implied(odds_h, odds_d, odds_a):
    """Decimal odds -> (imp_h, imp_d, imp_a, overround) with the vig removed."""
    raw = [1 / odds_h, 1 / odds_d, 1 / odds_a]
    overround = sum(raw)                       # > 1; the book's margin
    imp_h, imp_d, imp_a = (x / overround for x in raw)
    return imp_h, imp_d, imp_a, overround


def find_fixture(home, away, preds):
    """Look up (home, away) in the v1_poisson predictions. Returns
    (found: bool, date_or_None, hint_str). Orientation must match exactly."""
    fixtures = preds[preds["model"] == "v1_poisson"][["home_team", "away_team", "date"]].drop_duplicates()
    match = fixtures[(fixtures["home_team"] == home) & (fixtures["away_team"] == away)]
    if not match.empty:
        return True, match.iloc[0]["date"], ""
    cand = fixtures[(fixtures["home_team"] == home) | (fixtures["away_team"] == away)
                    | (fixtures["home_team"] == away) | (fixtures["away_team"] == home)]
    hint = ""
    if not cand.empty:
        hint = "\n  did you mean one of:\n" + "\n".join(
            f"    {r.home_team} v {r.away_team}" for r in cand.itertuples())
    return False, None, hint


def _load_existing():
    try:
        return pd.read_csv(ODDS_FILE)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def already_logged(home, away, existing=None):
    """True if market_odds.csv already has a row for this fixture (manual wins)."""
    if existing is None:
        existing = _load_existing()
    if existing.empty:
        return False
    return not existing[(existing["home"] == home) & (existing["away"] == away)].empty


def log_odds(home, away, odds_h, odds_d, odds_a, source):
    """Validate + dedupe + vig-strip + append one row. Returns a status dict:
        {"ok": True,  "row": {...}, "n": <rows>}
        {"ok": False, "reason": "<why>"}
    Never calls sys.exit — automated callers branch on ok. Duplicate-refusal and
    fixture validation are identical to the manual CLI path."""
    if min(odds_h, odds_d, odds_a) <= 1.0:
        return {"ok": False, "reason": "decimal odds must be > 1.0"}

    preds = pd.read_csv(LOG_FILE)
    found, fixture_date, hint = find_fixture(home, away, preds)
    if not found:
        return {"ok": False,
                "reason": f'no logged fixture "{home}" v "{away}" '
                          f"(check spelling AND home/away order){hint}"}

    existing = _load_existing()
    if already_logged(home, away, existing):
        when = existing[(existing.home == home) & (existing.away == away)].iloc[0]["logged_at"]
        return {"ok": False,
                "reason": f'odds already logged for "{home}" v "{away}" '
                          f"(logged_at {when}); refusing to overwrite"}

    imp_h, imp_d, imp_a, overround = compute_implied(odds_h, odds_d, odds_a)
    row = {
        "date": fixture_date, "home": home, "away": away,
        "odds_h": odds_h, "odds_d": odds_d, "odds_a": odds_a,
        "imp_h": round(imp_h, 4), "imp_d": round(imp_d, 4), "imp_a": round(imp_a, 4),
        "overround": round(overround, 4), "source": source,
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    new = pd.DataFrame([row])
    out = new if existing.empty else pd.concat([existing, new], ignore_index=True)
    out.to_csv(ODDS_FILE, index=False)
    return {"ok": True, "row": row, "n": len(out)}


def main():
    if len(sys.argv) != 7:
        die('usage: python3 12_log_odds.py "<home>" "<away>" <odds_h> <odds_d> <odds_a> <source>')
    home, away = sys.argv[1], sys.argv[2]
    try:
        odds_h, odds_d, odds_a = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    except ValueError:
        die("odds must be numeric decimal odds, e.g. 1.65 3.9 5.5")
    source = sys.argv[6]

    res = log_odds(home, away, odds_h, odds_d, odds_a, source)
    if not res["ok"]:
        die(res["reason"])
    r = res["row"]
    print(f"logged {home} v {away}  ({source})")
    print(f"  raw odds   H {odds_h}  D {odds_d}  A {odds_a}")
    print(f"  overround  {r['overround']:.3f}  (book margin {100*(r['overround']-1):.1f}%)")
    print(f"  vig-free   H {r['imp_h']:.1%}  D {r['imp_d']:.1%}  A {r['imp_a']:.1%}")
    print(f"  market_odds.csv now {res['n']} row(s)")


if __name__ == "__main__":
    main()
