"""
08_log_result.py — fill in a real result for a prediction in predictions_log.csv.

Usage:
    python3 08_log_result.py "Mexico" "South Africa" 1 0
    python3 08_log_result.py "South Korea" "Czech Republic" 0 0

Arguments:
    home_team   exact name as it appears in predictions_log.csv
    away_team   exact name as it appears in predictions_log.csv
    home_score  integer goals scored by home team
    away_score  integer goals scored by away team

What it does:
    - Finds the v1_poisson row(s) for that fixture
    - Derives result = "home" / "draw" / "away" from the scores
    - Writes home_score, away_score, result back to predictions_log.csv
    - Prints a confirmation line showing HIT or MISS

Run 06_grade.py afterwards to see the full Brier summary.
"""

import sys
import csv
import os

LOG = os.path.join(os.path.dirname(__file__), "predictions_log.csv")

def main():
    if len(sys.argv) != 5:
        print("Usage: python3 08_log_result.py <home_team> <away_team> <home_score> <away_score>")
        sys.exit(1)

    home_team  = sys.argv[1].strip()
    away_team  = sys.argv[2].strip()
    home_score = int(sys.argv[3])
    away_score = int(sys.argv[4])

    if home_score > away_score:
        result = "home"
    elif away_score > home_score:
        result = "away"
    else:
        result = "draw"

    rows = []
    with open(LOG, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    matched = 0
    for row in rows:
        if (row["home_team"].strip() == home_team and
                row["away_team"].strip() == away_team and
                row["model"] == "v1_poisson" and
                row["result"] == ""):

            row["home_score"] = home_score
            row["away_score"] = away_score
            row["result"]     = result
            matched += 1

            pick   = row["pick"]
            ph     = float(row["p_home"])
            pd_    = float(row["p_draw"])
            pa     = float(row["p_away"])
            o      = {"home":(1,0,0),"draw":(0,1,0),"away":(0,0,1)}[result]
            brier  = (ph-o[0])**2 + (pd_-o[1])**2 + (pa-o[2])**2
            verdict = "HIT ✓" if pick == result else "MISS ✗"

            print(f"{home_team} {home_score}-{away_score} {away_team}  "
                  f"({result})  |  pick={pick}  "
                  f"H{ph:.0%}/D{pd_:.0%}/A{pa:.0%}  "
                  f"Brier {brier:.3f}  {verdict}")

    if matched == 0:
        print(f"No ungraded v1_poisson row found for: {home_team} vs {away_team}")
        print("Check spelling — names must match predictions_log.csv exactly.")
        sys.exit(1)

    with open(LOG, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✓ predictions_log.csv updated ({matched} row(s) written).")
    print("  Run:  python3 06_grade.py  to see full summary.")

if __name__ == "__main__":
    main()
