"""
sf_09_ingest_commentary.py — turn the FotMob/Opta commentary folder into a growing
LIVE WC2026 box-score Skill-Rating file:  data/sr_2026_player_match.csv

Why "box-score" SR (honest scope)
---------------------------------
The commentary CSVs are KEY EVENTS for 11/13 matches (only 2 are full minute-by-
minute), so per-player passing/defending VOLUME is NOT enumerated. We therefore
score the RELIABLE, dominant terms and approximate the rest:
  RELIABLE (from events + XI):  appearance, minutes, goals(+SoT), assists, cards,
                                clean sheet, conceded, result bonus.
  APPROXIMATED:                 positional VOLUME per-90 (passes/defending) using the
                                WC2022 baseline (ses11 showed volume is the positional
                                average, NOT the player differentiator).
  OMITTED (too sparse here):    individual shots/saves/blocks (key-events only).
Output column `sr_box` is this box-score SR; `vol_pts` is the approximated slice, so
a grader can use sr_box or sr_box-minus-vol as needed.

Positions come from the XI formation+order in each *_commentary.md (GK; DEF band;
MID band(s); FWD band). Sub-ons get position from WC2022 (sr_player_match) if matched,
else MID. Matches with no parseable XI are scored events-only and flagged.

Run:  python3 sportfun/sf_09_ingest_commentary.py
"""
import os, re, glob, unicodedata
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COMM = os.path.join(ROOT, "commentary")
DATA = os.path.join(HERE, "data")

# ---- Sport.fun scoring (verified vs docs.sport.fun, ses12) -------------------
CS_PTS   = {"GK": 40, "DEF": 30, "MID": 10, "FWD": 0}
CONCEDED = {"GK": -5, "DEF": -5, "MID": -3, "FWD": 0}
PTS_GOAL, PTS_SOT, PTS_ASSIST, PTS_YELLOW, PTS_RED, PTS_OG = 50, 10, 30, -10, -20, -20
PTS_START, PTS_SUB = 10, 5
WIN_BASE, DRAW_BASE, WIN_BIG, DRAW_BIG = 10, 5, 30, 15
# elite proxy for OPTA>=88 big-match modifier (consistent with sf_07)
ELITE = {"Spain","France","Argentina","England","Brazil","Portugal","Netherlands",
         "Germany","Belgium","Morocco","Colombia","Italy","Croatia"}

# =============================================================================
# helpers
# =============================================================================
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii","ignore").decode().lower()
    return "".join(c if (c.isalnum() or c==" ") else " " for c in s)

def toks(s):
    return set(t for t in norm(s).split() if len(t) > 1)

def parse_min(m):
    """'90+7' -> 97.0 ; '62' -> 62.0"""
    m = str(m).strip()
    if "+" in m:
        a, b = m.split("+"); return float(a) + float(b)
    try: return float(m)
    except Exception: return np.nan

def pos_for_band(i, nbands):
    if i == 0: return "GK"
    if i == 1: return "DEF"
    if i == nbands - 1: return "FWD"
    return "MID"

# ---- WC2022 baselines: per-position volume per-90 + per-player position -------
sr22 = pd.read_csv(os.path.join(DATA, "sr_player_match.csv"))
model_cols = ["appearance","goals","sot","clean_sheet","result_bonus","conceded"]
for c in model_cols:
    if c not in sr22: sr22[c] = 0.0
sr22["vol"] = sr22["sr_total"] - sr22[model_cols].fillna(0).sum(axis=1)
VOL90 = (sr22.groupby("pos").apply(lambda d: 90*d["vol"].sum()/d["minutes"].sum())).to_dict()
pos22 = sr22.groupby("player")["pos"].agg(lambda s: s.value_counts().index[0]).to_dict()
pos22_by_team = {}
for p, t in sr22.drop_duplicates(["player","team"])[["player","team"]].values:
    pos22_by_team.setdefault(t, []).append((p, toks(p), pos22.get(p, "MID")))

def lookup_pos(name, team):
    """best-effort position for a sub-on via WC2022 token overlap; else MID."""
    nt = toks(name); best, bn = "MID", 0
    for p, st, pp in pos22_by_team.get(team, []):
        inter = len(nt & st)
        if (inter >= 2 or (nt <= st or st <= nt) and inter >= 1) and inter > bn:
            best, bn = pp, inter
    return best

# =============================================================================
# XI parser (from *_commentary.md)
# =============================================================================
# formation may carry extra text in the parens, e.g. "(4-2-3-1, defending as 5-4-1)"
XI_RE = re.compile(r"^[-*\s]*([A-Za-zÀ-ÿ .'&]+?)\s*\((\d(?:-\d){1,3})[^)]*\)\s*:?\**\s*(.+)$")

def parse_xis(md_path):
    """return {team_name: [(player, pos), ...11]} parsed from formation lines."""
    out = {}
    if not os.path.exists(md_path): return out
    for line in open(md_path, encoding="utf-8"):
        m = XI_RE.match(line.strip())
        if not m: continue
        team, formation, rest = m.group(1).strip(), m.group(2), m.group(3).strip()
        # cut trailing prose (Coach:/Bench inc./WC debutants/(c) markers etc.)
        rest = re.split(r"\b(?:Coach|Bench|Subs?|WC|Seven|Starting|inc)\b", rest)[0]
        rest = re.sub(r"\([^)]*\)", "", rest)                   # drop any parenthetical
        rest = rest.replace("**", "").strip().rstrip(".")
        sep = "—" if "—" in rest else (";" if ";" in rest else None)
        if sep is None: continue
        bands = [b.strip() for b in rest.split(sep) if b.strip()]
        sizes = [1] + [int(d) for d in formation.split("-")]
        if len(bands) != len(sizes): continue                   # band/formation mismatch
        players = []
        for bi, band in enumerate(bands):
            names = [n.strip() for n in band.split(",") if n.strip()]
            # first band (GK) may be a single name without comma
            for nm in names:
                players.append((nm, pos_for_band(bi, len(bands))))
        if len(players) >= 10:                                   # sane XI
            out[team] = players
    return out

def match_team(xi_team, event_teams):
    """map an XI team label to one of the two event-team strings."""
    xt = toks(xi_team)
    best, bn = None, 0
    for et in event_teams:
        inter = len(xt & toks(et))
        if inter > bn: best, bn = et, inter
    return best if bn >= 1 else None

# =============================================================================
# score one match
# =============================================================================
def score_match(events_csv):
    name = os.path.basename(events_csv).replace("_events.csv","")
    ev = pd.read_csv(events_csv)
    ev["m"] = ev["minute"].map(parse_min)
    teams = [t for t in ev["team"].dropna().unique() if str(t).strip()]
    # full-time score (authoritative; INDEX says goals verified)
    ft = ev[ev["event_type"]=="full_time"]
    match_end = float(ev["m"].max() or 90)
    # goals for each team (goal + penalty_scored; own_goal counts for the OPPONENT)
    gf = {t: 0 for t in teams}
    goal_rows = ev[ev["event_type"].isin(["goal","penalty_scored"])]
    for _, r in goal_rows.iterrows():
        if r["team"] in gf: gf[r["team"]] += 1
    for _, r in ev[ev["event_type"]=="own_goal"].iterrows():
        if r["team"] in gf: gf[r["team"]] += 1     # event team is the BENEFICIARY
    if len(teams) != 2:
        return pd.DataFrame(), f"{name}: !=2 teams, skipped"

    # lineups
    xis = parse_xis(os.path.join(COMM, f"{name}_commentary.md"))
    xi_map = {}                       # event-team -> [(player,pos)]
    for xt, pl in xis.items():
        et = match_team(xt, teams)
        if et: xi_map[et] = pl
    xi_avail = len(xi_map) == 2

    # build per-player records: minutes, started, pos, team
    rec = {}   # (team, player) -> dict
    def ensure(team, player, pos, started, on):
        k = (team, player)
        if k not in rec:
            rec[k] = dict(team=team, player=player, pos=pos, started=started,
                          on=on, off=match_end)
        return rec[k]
    def resolve(team, ev_name):
        """map an event/sub name (often full) to an existing rec on that team
        (XI names are often short): exact, else token subset or >=2 shared."""
        if not isinstance(ev_name, str) or not ev_name.strip(): return None
        if (team, ev_name) in rec: return ev_name
        nt = toks(ev_name); best, bn = None, 0
        for (tt, pp) in list(rec):
            if tt != team: continue
            st = toks(pp); inter = len(nt & st)
            if (inter >= 2 or ((nt <= st or st <= nt) and inter >= 1)) and inter > bn:
                best, bn = pp, inter
        return best

    for et, pl in xi_map.items():
        for nm, ps in pl:
            ensure(et, nm, ps, True, 0.0)
    # substitutions: detail "ON for <Off>" — resolve OFF to the XI name
    for _, r in ev[ev["event_type"]=="substitution"].iterrows():
        on_pl, team, mn = r["player"], r["team"], r["m"]
        mo = re.search(r"ON for (.+)$", str(r["detail"]))
        if mo:
            off_canon = resolve(team, mo.group(1).strip())
            if off_canon: rec[(team, off_canon)]["off"] = mn
        if isinstance(on_pl, str) and on_pl.strip() and resolve(team, on_pl) is None:
            ensure(team, on_pl, lookup_pos(on_pl, team), False, mn)

    # event tallies per player — bind to the canonical rec via resolve()
    goals = {}; assists = {}; yc = {}; rc = {}; og = {}
    def add_to(d, team, ev_name):
        canon = resolve(team, ev_name)
        if canon is None:                              # scored/carded but unknown -> add
            ensure(team, ev_name, lookup_pos(ev_name, team), True, 0.0); canon = ev_name
        d[(team, canon)] = d.get((team, canon), 0) + 1
    for _, r in ev.iterrows():
        p, t, et_ = r["player"], r["team"], r["event_type"]
        if et_ in ("goal","penalty_scored") and isinstance(p,str):
            add_to(goals, t, p)
            mo = re.search(r"assist ([^;]+)", str(r["detail"]))
            if mo: add_to(assists, t, mo.group(1).strip())
        elif et_ == "own_goal" and isinstance(p,str):   # -20 to the own-scorer (opponent team)
            opp_ = [x for x in teams if x != t]
            if opp_: add_to(og, opp_[0], p)
        elif et_ == "yellow_card" and isinstance(p,str): add_to(yc, t, p)
        elif et_ == "red_card" and isinstance(p,str): add_to(rc, t, p)

    rows = []
    for (team, player), d in rec.items():
        opp = [t for t in teams if t != team][0]
        ga = gf[opp]; gfor = gf[team]
        mins = max(0.0, d["off"] - d["on"])
        if mins <= 0: continue
        pos = d["pos"] if d["pos"] in CS_PTS else "MID"
        appearance = PTS_START if d["started"] else PTS_SUB
        g = goals.get((team,player),0); a = assists.get((team,player),0)
        goal_pts = g*(PTS_GOAL+PTS_SOT); assist_pts = a*PTS_ASSIST
        card_pts = yc.get((team,player),0)*PTS_YELLOW + rc.get((team,player),0)*PTS_RED \
                   + og.get((team,player),0)*PTS_OG
        cs = CS_PTS[pos] if (ga == 0 and mins >= 45) else 0
        conceded = CONCEDED[pos]*ga
        big = (team in ELITE and opp in ELITE)
        wp, dp = (WIN_BIG, DRAW_BIG) if big else (WIN_BASE, DRAW_BASE)
        res = wp if gfor > ga else (dp if gfor == ga else 0)
        res *= (1.0 if mins >= 45 else 0.5)
        vol = VOL90.get(pos, 0.0) * (mins/90.0)
        sr_box = appearance + goal_pts + assist_pts + card_pts + cs + conceded + res + vol
        rows.append(dict(match=name, team=team, opponent=opp, player=player, pos=pos,
                         started=d["started"], minutes=round(mins,0), gf=gfor, ga=ga,
                         goals=g, assists=a, appearance=appearance, goal_pts=goal_pts,
                         assist_pts=assist_pts, card_pts=card_pts, cs_pts=cs,
                         conceded_pts=conceded, result_pts=round(res,1), vol_pts=round(vol,1),
                         sr_box=round(sr_box,1), xi_avail=xi_avail,
                         pos_src="xi" if (team in xi_map and d["started"]) else "inferred"))
    note = (f"{name}: {teams[0]} {gf[teams[0]]}-{gf[teams[1]]} {teams[1]}  "
            f"{len(rows)} players  XI={'yes' if xi_avail else 'NO'}")
    return pd.DataFrame(rows), note

# =============================================================================
# run over the whole folder
# =============================================================================
frames, notes = [], []
for f in sorted(glob.glob(os.path.join(COMM, "*_events.csv"))):
    df, note = score_match(f); notes.append(note)
    if len(df): frames.append(df)
allp = pd.concat(frames, ignore_index=True)
out = os.path.join(DATA, "sr_2026_player_match.csv")
allp.to_csv(out, index=False)

print("=== per-match ingest ===")
for n in notes: print("  " + n)
print(f"\nwrote {len(allp)} player-match rows from {allp['match'].nunique()} matches -> {out}")
print(f"XI parsed for {allp[allp.xi_avail].match.nunique()} / {allp.match.nunique()} matches")
print("\nTop 15 box-score SR performers across the played matches:")
cols = ["match","player","team","pos","minutes","goals","assists","cs_pts","sr_box"]
print(allp.sort_values("sr_box", ascending=False).head(15)[cols].to_string(index=False))
print("\nMean sr_box by position:", {k: round(v,1) for k,v in allp.groupby("pos").sr_box.mean().items()})
