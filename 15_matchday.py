"""
15_matchday.py — screenshot-ready matchday card for Twitter.

Prints a clean terminal card of the model's pre-kickoff predictions for every
match on a given day, with the betting-market odds overlaid where we captured
them. READ-ONLY: it never writes to predictions_log.csv or anything else — it
just renders what's already logged, so it's safe to run as many times as you like.

Usage
-----
    python3 15_matchday.py              # today (system date)
    python3 15_matchday.py 2026-06-13   # a specific day (YYYY-MM-DD)

Sources
-------
    predictions_log.csv  — the model's logged W/D/L probs + most-likely score
    kickoffs.csv         — real UTC kickoff times (for the clock line)
    market_odds.csv      — pinnacle/bookmaker odds, de-vigged for a fair compare

Why de-vig? A book's three implied probabilities sum to >100% (the "overround" =
their margin). Dividing each by the overround strips the margin so the market's
*fair* probability can be compared apples-to-apples with the model's.
"""
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

MODEL_LABEL = "v1_poisson (Poisson + Dixon-Coles)"
HANDLE = "@11_ojha"
IST = timezone(timedelta(hours=5, minutes=30))
BAR_W = 24  # width of the probability bar

# Flag emojis render in most modern terminals; fall back to a ball if unmapped.
FLAGS = {
    "Canada": "🇨🇦", "Bosnia and Herzegovina": "🇧🇦", "United States": "🇺🇸",
    "Paraguay": "🇵🇾", "Mexico": "🇲🇽", "South Africa": "🇿🇦", "South Korea": "🇰🇷",
    "Czech Republic": "🇨🇿", "Qatar": "🇶🇦", "Switzerland": "🇨🇭", "Brazil": "🇧🇷",
    "Morocco": "🇲🇦", "Argentina": "🇦🇷", "France": "🇫🇷", "England": "🏴",
    "Spain": "🇪🇸", "Germany": "🇩🇪", "Portugal": "🇵🇹", "Netherlands": "🇳🇱",
    "Belgium": "🇧🇪", "Croatia": "🇭🇷", "Uruguay": "🇺🇾", "Colombia": "🇨🇴",
    "Japan": "🇯🇵", "Senegal": "🇸🇳", "Iran": "🇮🇷", "Australia": "🇦🇺",
    "Ecuador": "🇪🇨", "Ghana": "🇬🇭", "Nigeria": "🇳🇬", "Egypt": "🇪🇬",
    "Denmark": "🇩🇰", "Poland": "🇵🇱", "Serbia": "🇷🇸", "Tunisia": "🇹🇳",
    "Cameroon": "🇨🇲", "Saudi Arabia": "🇸🇦", "Ivory Coast": "🇨🇮", "Norway": "🇳🇴",
    "Italy": "🇮🇹", "Austria": "🇦🇹", "Turkey": "🇹🇷", "Scotland": "🏴",
    "Wales": "🏴", "Algeria": "🇩🇿", "Peru": "🇵🇪", "Chile": "🇨🇱",
    "Costa Rica": "🇨🇷", "Panama": "🇵🇦", "Jamaica": "🇯🇲", "Honduras": "🇭🇳",
    "New Zealand": "🇳🇿", "Jordan": "🇯🇴", "Uzbekistan": "🇺🇿", "Cape Verde": "🇨🇻",
}

# Short display names so the card stays narrow.
SHORT = {
    "Bosnia and Herzegovina": "Bosnia & Herz.",
    "United States": "USA",
    "Czech Republic": "Czechia",
    "South Africa": "South Africa",
    "South Korea": "South Korea",
}


def flag(team):
    return FLAGS.get(team, "⚽")


def short(team):
    return SHORT.get(team, team)


def bar(p):
    fill = round(p * BAR_W)
    return "█" * fill + "░" * (BAR_W - fill)


def load_kickoffs():
    try:
        k = pd.read_csv("kickoffs.csv")
        return {(r.home, r.away): r.commence_utc for r in k.itertuples()}
    except FileNotFoundError:
        return {}


def load_odds(date):
    try:
        o = pd.read_csv("market_odds.csv")
    except FileNotFoundError:
        return {}
    o = o[o["date"] == date]
    out = {}
    for r in o.itertuples():
        ov = r.overround if r.overround else 1.0
        out[(r.home, r.away)] = {
            "h": r.imp_h / ov, "d": r.imp_d / ov, "a": r.imp_a / ov,
            "src": r.source,
        }
    return out


def kickoff_line(commence_utc):
    if not commence_utc:
        return "kickoff: TBD"
    dt = datetime.fromisoformat(commence_utc.replace("Z", "+00:00"))
    ist = dt.astimezone(IST)
    return (f"kickoff: {dt:%a} {dt:%H:%M} UTC  /  "
            f"{ist:%a} {ist:%H:%M} IST")


def next_fixtures(preds, kicks, window_hours=12):
    """Return the rows for the next batch of matches by real kickoff time,
    sidestepping the UTC/local date-rollover confusion. Includes anything that
    kicked off up to 2h ago (still 'live') through the next `window_hours`."""
    now = datetime.now(timezone.utc)
    rows = []
    for r in preds.itertuples():
        cu = kicks.get((r.home_team, r.away_team))
        if not cu:
            continue
        dt = datetime.fromisoformat(cu.replace("Z", "+00:00"))
        if -timedelta(hours=2) <= (dt - now) <= timedelta(hours=window_hours):
            rows.append(r.Index)
    return preds.loc[rows]


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None

    preds = pd.read_csv("predictions_log.csv")
    kicks = load_kickoffs()

    if arg in ("--next", "-n"):
        day = next_fixtures(preds, kicks)
        date = day["date"].iloc[0] if not day.empty else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    else:
        date = arg if arg else datetime.now().strftime("%Y-%m-%d")
        day = preds[preds["date"] == date].copy()

    # If a fixture was predicted more than once (e.g. a weekly refit), keep the latest.
    day = day.drop_duplicates(subset=["home_team", "away_team"], keep="last")

    odds = load_odds(date)

    pretty = datetime.strptime(date, "%Y-%m-%d").strftime("%a %d %b %Y")
    W = 60  # inner width

    def hrow(left, right=""):
        gap = W - len(left) - len(right)
        return f"║{left}{' ' * max(1, gap)}{right}║"

    title = "  WORLD CUP 2026 — MATCHDAY PREDICTIONS"
    line = "═" * W
    print(f"\n╔{line}╗")
    print(hrow(title, HANDLE + "  "))
    print(hrow(f"  {pretty}   ·   model: {MODEL_LABEL}"))
    print(f"╚{line}╝")

    if day.empty:
        print(f"\n  No matches logged for {date}.")
        print("  (Try a date with fixtures, e.g. 2026-06-13)\n")
        return

    for r in day.itertuples():
        h, a = r.home_team, r.away_team
        outcomes = [
            (short(h), flag(h), r.p_home, "home"),
            ("Draw", "⚖️ ", r.p_draw, "draw"),
            (short(a), flag(a), r.p_away, "away"),
        ]
        print(f"\n {flag(h)} {short(h)}  vs  {short(a)} {flag(a)}")
        print(f"    {kickoff_line(kicks.get((h, a), ''))}")
        print()
        for name, fl, p, key in outcomes:
            tag = "  ← pick" if r.pick == key else ""
            print(f"    {name:<14} {bar(p)}  {p*100:4.1f}%{tag}")
        print(f"    most likely score: {r.ml_score}")

        mk = odds.get((h, a))
        if mk:
            print(f"    market ({mk['src']}):  "
                  f"{mk['h']*100:.0f} / {mk['d']*100:.0f} / {mk['a']*100:.0f}  "
                  f"(W/D/L, de-vigged)")
            # Edge on the model's pick outcome.
            mp = {"home": mk["h"], "draw": mk["d"], "away": mk["a"]}[r.pick]
            model_p = {"home": r.p_home, "draw": r.p_draw, "away": r.p_away}[r.pick]
            edge = (model_p - mp) * 100
            pick_name = {"home": short(h), "draw": "Draw", "away": short(a)}[r.pick]
            sign = "+" if edge >= 0 else ""
            print(f"    model edge on {pick_name}: {sign}{edge:.1f}%")
        else:
            print("    market: no capture yet")

    print("\n " + "─" * 60)
    print("  predictions logged BEFORE kickoff · full scoreboard public")
    print("  calibration > calling winners · let the data lead\n")


if __name__ == "__main__":
    main()
