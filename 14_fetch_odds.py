"""
14_fetch_odds.py — automated closing-line capture via The Odds API.

Goal: log bet365 (fallback pinnacle) 1X2 closing lines for WC matches without
manual work, while NEVER wasting the 500-credit/month free budget.

Architecture (why it's budget-safe)
-----------------------------------
The Odds API has two relevant endpoints:
  * /events  — list upcoming matches + commence_time. COSTS 0 CREDITS.
  * /odds    — the actual prices. COSTS 1 CREDIT per call.

So:
  1. SCHEDULE REFRESH (free): pull /events, map team names, cache UTC kickoff
     times in kickoffs.csv. fixtures_upcoming.csv has only dates (and those are
     Americas-local), so we need real commence times to gate on; /events gives
     them for free.
  2. LOCAL CHECK (zero network): using kickoffs.csv + fixtures_upcoming.csv +
     predictions_log.csv, find WC matches kicking off within the next 90 min that
     are NOT already in market_odds.csv. If none -> exit without touching /odds.
  3. FETCH (1 credit): only when step 2 finds an imminent match. Pull /odds,
     extract bet365 (or pinnacle), and log via 12_log_odds.log_odds (same
     validation + vig-removal; manual rows always win, never overwritten).

Every run appends one audit line to pipeline.log.

Modes
-----
  python3 14_fetch_odds.py                  # full pipeline (the scheduled run)
  python3 14_fetch_odds.py --refresh-schedule   # just refresh kickoffs.csv (free)
  python3 14_fetch_odds.py --list-teams         # print API team names + mapping status
  python3 14_fetch_odds.py --dry-run [--mock-now ISO]  # local check only, no network

No new deps beyond requests + python-dotenv.
"""
import argparse
import importlib.util
import os
import sys
import warnings
from datetime import datetime, timezone, timedelta

import pandas as pd

# quiet the harmless LibreSSL notice urllib3 emits on this system's python3,
# so pipeline.log (which captures stderr) stays clean
warnings.filterwarnings("ignore", message=".*OpenSSL.*")
import requests

# ---- config -----------------------------------------------------------------
SPORT = "soccer_fifa_world_cup"
BASE = f"https://api.the-odds-api.com/v4/sports/{SPORT}"
PREFERRED_BOOKS = ["pinnacle"]                    # bet365 isn't on the API's `eu` region
                                                  # (verified live 2026-06-12, ses9); pinnacle
                                                  # is the sharpest book → best closing-line ref
WINDOW_MIN = 90                                   # "imminent" = kickoff within 90 min
REGIONS, MARKETS, ODDS_FORMAT = "eu", "h2h", "decimal"

FIXTURES_FILE = "fixtures_upcoming.csv"
LOG_FILE = "predictions_log.csv"
ODDS_FILE = "market_odds.csv"
KICKOFFS_FILE = "kickoffs.csv"
PIPELINE_LOG = "pipeline.log"
ENV_FILE = ".env"

# API team name -> OUR team name (as used in fixtures_upcoming.csv).
# Every API name we encounter MUST be a key here; an unmapped name fails loudly
# (logged + skipped) rather than being guessed. Identity entries are explicit on
# purpose. Verified/extended against a real /events response on 2026-06-12.
API_TEAM_MAPPING = {
    "Mexico": "Mexico", "South Africa": "South Africa", "South Korea": "South Korea",
    "Czech Republic": "Czech Republic", "Czechia": "Czech Republic",
    "Canada": "Canada", "Bosnia and Herzegovina": "Bosnia and Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "United States": "United States", "USA": "United States", "Paraguay": "Paraguay",
    "Qatar": "Qatar", "Switzerland": "Switzerland", "Brazil": "Brazil",
    "Morocco": "Morocco", "Haiti": "Haiti", "Scotland": "Scotland",
    "Australia": "Australia", "Turkey": "Turkey", "Türkiye": "Turkey",
    "Germany": "Germany", "Curacao": "Curaçao", "Curaçao": "Curaçao",
    "Ivory Coast": "Ivory Coast", "Cote d'Ivoire": "Ivory Coast", "Côte d'Ivoire": "Ivory Coast",
    "Ecuador": "Ecuador", "Netherlands": "Netherlands", "Japan": "Japan",
    "Sweden": "Sweden", "Tunisia": "Tunisia", "Belgium": "Belgium", "Egypt": "Egypt",
    "Iran": "Iran", "IR Iran": "Iran", "New Zealand": "New Zealand", "Spain": "Spain",
    "Cape Verde": "Cape Verde", "Cabo Verde": "Cape Verde", "Saudi Arabia": "Saudi Arabia",
    "Uruguay": "Uruguay", "France": "France", "Senegal": "Senegal", "Iraq": "Iraq",
    "Norway": "Norway", "Argentina": "Argentina", "Algeria": "Algeria",
    "Austria": "Austria", "Jordan": "Jordan", "Portugal": "Portugal",
    "DR Congo": "DR Congo", "Congo DR": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Uzbekistan": "Uzbekistan", "England": "England", "Croatia": "Croatia",
    "Ghana": "Ghana", "Panama": "Panama", "Colombia": "Colombia",
}


# ---- env / key --------------------------------------------------------------
def load_api_key(required=False):
    """Read ODDS_API_KEY from .env (python-dotenv if present, else manual parse).
    Returns the key, or None. If required=True and missing, die()."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ENV_FILE)
        key = os.getenv("ODDS_API_KEY")
    except Exception:
        key = None
    if not key and os.path.exists(ENV_FILE):
        for line in open(ENV_FILE):
            line = line.strip()
            if line.startswith("ODDS_API_KEY=") and not line.startswith("#"):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not key or key in ("PASTE_YOUR_KEY_HERE", "your_key_here"):
        if required:
            die("ODDS_API_KEY not set in .env (paste your real key there).")
        return None
    return key


def die(msg):
    pipeline_log(f"FATAL {msg}")
    print(f"ERROR: {msg}")
    sys.exit(1)


# ---- reuse 12_log_odds (digit-prefixed filename -> import by path) -----------
def _import_log12():
    spec = importlib.util.spec_from_file_location("log12", "12_log_odds.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LOG12 = _import_log12()


# ---- small helpers ----------------------------------------------------------
def now_utc():
    return datetime.now(timezone.utc)


def pipeline_log(msg):
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(PIPELINE_LOG, "a") as f:
        f.write(f"{ts}  {msg}\n")


def our_teams():
    fx = pd.read_csv(FIXTURES_FILE)
    return set(fx["home_team"]) | set(fx["away_team"])


def map_team(api_name, valid_teams, context=""):
    """API name -> our name, or None (logged loudly) if unmapped/unknown."""
    ours = API_TEAM_MAPPING.get(api_name)
    if ours is None:
        pipeline_log(f"UNMAPPED API team '{api_name}' {context} — add to API_TEAM_MAPPING; skipped")
        return None
    if ours not in valid_teams:
        pipeline_log(f"MAPPED '{api_name}'->'{ours}' but '{ours}' not a WC fixture team {context}; skipped")
        return None
    return ours


# ---- The Odds API calls -----------------------------------------------------
def api_get(path, key, extra=None):
    params = {"apiKey": key}
    if extra:
        params.update(extra)
    r = requests.get(f"{BASE}{path}", params=params, timeout=20)
    used = r.headers.get("x-requests-last")
    remaining = r.headers.get("x-requests-remaining")
    if r.status_code != 200:
        pipeline_log(f"API {path} HTTP {r.status_code}: {r.text[:200]} (remaining={remaining})")
        return None, remaining, used
    return r.json(), remaining, used


def refresh_schedule(key, valid_teams):
    """Pull /events (free) and (re)write kickoffs.csv with UTC commence times."""
    data, remaining, used = api_get("/events", key, {"dateFormat": "iso"})
    if data is None:
        return None, remaining, used
    rows = []
    for ev in data:
        h = map_team(ev.get("home_team", ""), valid_teams, "(events home)")
        a = map_team(ev.get("away_team", ""), valid_teams, "(events away)")
        if not h or not a:
            continue
        rows.append({"home": h, "away": a, "commence_utc": ev["commence_time"],
                     "event_id": ev.get("id", "")})
    if rows:
        pd.DataFrame(rows).drop_duplicates(subset=["home", "away"]).to_csv(KICKOFFS_FILE, index=False)
    return len(rows), remaining, used


def read_kickoffs():
    """(home,away) -> aware-UTC datetime, from kickoffs.csv (empty if absent)."""
    if not os.path.exists(KICKOFFS_FILE):
        return {}
    df = pd.read_csv(KICKOFFS_FILE)
    out = {}
    for _, r in df.iterrows():
        t = pd.to_datetime(r["commence_utc"], utc=True).to_pydatetime()
        out[(r["home"], r["away"])] = t
    return out


# ---- core: local check ------------------------------------------------------
def local_imminent(now):
    """WC fixtures kicking off within [now, now+WINDOW] that aren't logged yet.
    Pure local (no network). Returns list of (home, away, commence_utc)."""
    fx = pd.read_csv(FIXTURES_FILE)
    preds = pd.read_csv(LOG_FILE)
    logged_preds = set(zip(preds[preds.model == "v1_poisson"]["home_team"],
                           preds[preds.model == "v1_poisson"]["away_team"]))
    try:
        existing = pd.read_csv(ODDS_FILE)
        already = set(zip(existing["home"], existing["away"]))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        already = set()
    kicks = read_kickoffs()

    horizon = now + timedelta(minutes=WINDOW_MIN)
    out = []
    for _, r in fx.iterrows():
        key = (r["home_team"], r["away_team"])
        if key not in logged_preds or key in already:
            continue
        ko = kicks.get(key)
        if ko is None:
            continue                                # no known time yet -> not imminent
        if now <= ko <= horizon:
            out.append((key[0], key[1], ko))
    return out


# ---- core: extract prices ---------------------------------------------------
def extract_prices(event, home, away, valid_teams):
    """From an /odds event, return (odds_h, odds_d, odds_a, source) using the
    first available preferred book. Maps by TEAM (not API home/away slot), so our
    orientation is honoured even on neutral games. None if no usable book."""
    for book in PREFERRED_BOOKS:
        bm = next((b for b in event.get("bookmakers", []) if b.get("key") == book), None)
        if not bm:
            continue
        h2h = next((m for m in bm.get("markets", []) if m.get("key") == "h2h"), None)
        if not h2h:
            continue
        price = {"home": None, "draw": None, "away": None}
        ok = True
        for oc in h2h.get("outcomes", []):
            name = oc.get("name", "")
            if name == "Draw":
                price["draw"] = oc.get("price")
                continue
            mapped = map_team(name, valid_teams, "(odds outcome)")
            if mapped == home:
                price["home"] = oc.get("price")
            elif mapped == away:
                price["away"] = oc.get("price")
            else:
                ok = False
        if ok and all(price.values()):
            return price["home"], price["draw"], price["away"], book
    return None


SCHEDULE_STALE_HOURS = 6        # refresh kickoffs.csv (free /events) at most this often


def maybe_refresh_schedule(valid):
    """Best-effort, NON-FATAL: refresh kickoffs.csv via the free /events endpoint
    if it's missing or older than SCHEDULE_STALE_HOURS. Needs the key but never
    crashes the run if the key/network is unavailable — the gate just uses
    whatever times are already cached. /events costs 0 credits, so this never
    touches the 500-credit budget."""
    fresh = False
    if os.path.exists(KICKOFFS_FILE):
        age_h = (now_utc().timestamp() - os.path.getmtime(KICKOFFS_FILE)) / 3600
        fresh = age_h < SCHEDULE_STALE_HOURS
    if fresh:
        return "cached"
    key = load_api_key(required=False)
    if not key:
        pipeline_log("schedule refresh skipped: no API key (using cached kickoffs.csv)")
        return "no-key"
    try:
        n, rem, used = refresh_schedule(key, valid)
        if n is None:
            return "error"
        pipeline_log(f"schedule refreshed: {n} events (free /events, credits_remaining={rem})")
        return "refreshed"
    except Exception as e:                          # network down, etc. — never crash
        pipeline_log(f"schedule refresh error (non-fatal): {e}")
        return "error"


# ---- orchestration ----------------------------------------------------------
def run_pipeline(now):
    valid = our_teams()

    # (0) keep kickoff times fresh — free, best-effort, never fatal
    maybe_refresh_schedule(valid)

    # (1) LOCAL gate (zero credit, no network): does the budget-costing /odds
    #     call get made at all? Only if a tracked match is imminent + unlogged.
    imminent = local_imminent(now)
    checked = len(pd.read_csv(FIXTURES_FILE))
    if not imminent:
        pipeline_log(f"checked={checked} imminent=0 fetched=0 logged=0")
        print("no imminent kickoffs")
        return 0

    # (2) something's imminent -> now we need the key for the /odds call
    key = load_api_key(required=False)
    if not key:
        pipeline_log(f"checked={checked} imminent={len(imminent)} fetched=0 logged=0 "
                     f"(NO API KEY — use manual 12_log_odds.py)")
        print("imminent match(es) but no API key set; log manually with 12_log_odds.py")
        return 0

    print(f"{len(imminent)} imminent match(es): " +
          ", ".join(f"{h} v {a}" for h, a, _ in imminent))

    # (3) one /odds call (1 credit) covers all imminent matches at once
    data, remaining, used = api_get("/odds", key,
                                    {"regions": REGIONS, "markets": MARKETS,
                                     "oddsFormat": ODDS_FORMAT, "dateFormat": "iso"})
    if data is None:
        pipeline_log(f"checked={checked} imminent={len(imminent)} fetched=ERROR "
                     f"logged=0 credits_remaining={remaining}")
        print("ERROR: /odds fetch failed (see pipeline.log); manual 12_log_odds.py still works")
        return 1

    # index API events by our mapped (home,away) AND (away,home) for robustness
    ev_by_pair = {}
    for ev in data:
        h = map_team(ev.get("home_team", ""), valid)
        a = map_team(ev.get("away_team", ""), valid)
        if h and a:
            ev_by_pair[frozenset((h, a))] = ev

    logged = 0
    for home, away, ko in imminent:
        ev = ev_by_pair.get(frozenset((home, away)))
        if not ev:
            pipeline_log(f"no API event for {home} v {away} (book not posted yet?)")
            continue
        prices = extract_prices(ev, home, away, valid)
        if not prices:
            pipeline_log(f"no bet365/pinnacle h2h for {home} v {away}")
            continue
        oh, od, oa, source = prices
        res = LOG12.log_odds(home, away, oh, od, oa, source)
        if res["ok"]:
            logged += 1
            print(f"  logged {home} v {away}: {oh}/{od}/{oa} ({source})")
        else:
            pipeline_log(f"log_odds refused {home} v {away}: {res['reason']}")
            print(f"  skipped {home} v {away}: {res['reason']}")

    pipeline_log(f"checked={checked} imminent={len(imminent)} fetched={len(data)} "
                 f"logged={logged} credits_used={used} credits_remaining={remaining}")
    return 0


# ---- modes ------------------------------------------------------------------
IST = timezone(timedelta(hours=5, minutes=30))


def first_tick_in_window(ko):
    """First launchd :15 tick at or after (kickoff - 90min) — i.e. when the hourly
    job would first see this match as imminent and capture its line."""
    start = ko - timedelta(minutes=WINDOW_MIN)
    tick = start.replace(minute=15, second=0, microsecond=0)
    if tick < start:                                # already past :15 this hour
        tick += timedelta(hours=1)
    return tick


def mode_next_windows(now, n=5):
    """Print the next N capture windows (in IST) for unlogged upcoming matches."""
    kicks = read_kickoffs()
    try:
        existing = pd.read_csv(ODDS_FILE)
        logged = set(zip(existing["home"], existing["away"]))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        logged = set()
    upcoming = sorted(((ko, h, a) for (h, a), ko in kicks.items()
                       if ko >= now and (h, a) not in logged), key=lambda x: x[0])
    if not upcoming:
        print("no upcoming unlogged matches with known kickoff times "
              "(seed first: python3 14_fetch_odds.py --refresh-schedule)")
        return
    print(f"next {min(n, len(upcoming))} fetch windows (capture fires at the :15 "
          f"launchd tick inside each match's 90-min pre-kickoff window):\n")
    print(f"  {'capture (IST)':<24}{'kickoff (IST)':<24}match")
    for ko, h, a in upcoming[:n]:
        tick = first_tick_in_window(ko)
        print(f"  {tick.astimezone(IST):%a %d %b %H:%M}        "
              f"{ko.astimezone(IST):%a %d %b %H:%M}        {h} v {a}")


def mode_list_teams():
    valid = our_teams()
    key = load_api_key(required=True)
    data, remaining, used = api_get("/events", key, {"dateFormat": "iso"})
    if data is None:
        die("could not fetch /events")
    names = sorted({ev.get("home_team", "") for ev in data} | {ev.get("away_team", "") for ev in data})
    print(f"{len(names)} distinct API team names (credits_remaining={remaining}):")
    for n in names:
        mapped = API_TEAM_MAPPING.get(n)
        status = "OK -> " + mapped if mapped in valid else ("UNMAPPED" if mapped is None else f"BAD -> {mapped}")
        print(f"  {n:<32} {status}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-schedule", action="store_true")
    ap.add_argument("--list-teams", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="local check only, no network")
    ap.add_argument("--next-windows", nargs="?", type=int, const=5, default=None,
                    help="print the next N capture windows in IST (default 5)")
    ap.add_argument("--mock-now", help="override 'now' (ISO UTC) for testing the gate")
    args = ap.parse_args()

    now = (pd.to_datetime(args.mock_now, utc=True).to_pydatetime() if args.mock_now else now_utc())

    if args.next_windows is not None:
        mode_next_windows(now, args.next_windows)
        return
    if args.list_teams:
        mode_list_teams()
        return
    if args.refresh_schedule:
        n, rem, used = refresh_schedule(load_api_key(required=True), our_teams())
        print(f"schedule refreshed: {n} events -> {KICKOFFS_FILE} (credits_remaining={rem})")
        return
    if args.dry_run:
        imm = local_imminent(now)
        print(f"[dry-run] now={now.isoformat()}  imminent={len(imm)}")
        for h, a, ko in imm:
            print(f"  WOULD FETCH: {h} v {a}  (kickoff {ko.isoformat()})")
        if not imm:
            print("  (nothing imminent -> /odds would NOT be called)")
        return

    sys.exit(run_pipeline(now))


if __name__ == "__main__":
    main()
