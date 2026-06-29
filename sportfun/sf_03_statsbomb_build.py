"""
sf_03_statsbomb_build.py — RUN THIS LOCALLY ON YOUR MAC (it needs GitHub access).

What it does
------------
Pulls StatsBomb open event data for a men's international tournament and turns it
into ONE compact, tidy file:

    sportfun/data/sr_player_match.csv   (one row per player per match)

with each player's Sport.fun "Skill Rating" components and a total, computed from
real on-pitch events. This is the labelled ground truth we use to (a) build player
rate priors and (b) BACK-TEST the projection layer before trusting it live.

Why local
---------
The Cowork sandbox is firewalled off GitHub. Your Mac isn't. So you run the pull;
Claude then does the modelling on the CSV it writes into the shared folder.

Setup (once)
------------
    pip3 install statsbombpy --break-system-packages
    # system python3 per CLAUDE.md (has pandas/numpy already)

Usage
-----
    python3 sportfun/sf_03_statsbomb_build.py --smoke      # 1 match, prints a sanity table
    python3 sportfun/sf_03_statsbomb_build.py              # full WC2022 (64 matches)
    python3 sportfun/sf_03_statsbomb_build.py --comp 55 --season 282   # Euro 2024
Tournaments available (men's intl): WC2022 43/106 · WC2018 43/3 · Euro2024 55/282
    · Euro2020 55/43 · Copa America 2024 223/282 · AFCON 2023 1267/107

SCORING NOTES (honesty)
-----------------------
Sport.fun scores Opta events; StatsBomb is a different (excellent) provider. Most
of the matrix maps cleanly. Exceptions are PROXIED and flagged with a `~`:
  ~big_chance        : a shot with xG >= BIG_CHANCE_XG (Opta's "big chance" has no
                       StatsBomb equivalent; xG threshold is the standard proxy).
  ~assist_the_assist : omitted in v0 (needs possession-chain reconstruction).
  errors-leading-to  : partial (StatsBomb flags some, not all).
Win/draw bonus uses a configurable WC tier (verify vs docs.sport.fun).
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

# ---- Sport.fun scoring matrix (base + positional), from the FDF docs ----------
PTS = dict(start=10, sub_on=5, goal=50, sot=10, shot_blocked=3, assist=30,
           big_chance_created=10, pass_opp=0.75, pass_own=0.25, dribble_base=3,
           foul_won=2, pen_won=10, tackle=3, interception=3, interception_box=5,
           recovery=2, clearance=1, duel_won=3, block=5, block_six=8,
           save_out=3, save_in=5, save_pen=30, yellow=-10, red=-20, own_goal=-20,
           pen_conceded=-20, foul=-3, offside_base=0)
# positional deltas (added to base); key = position group
SHOT_OFF   = {"GK": 0,  "DEF": 0,  "MID": -1, "FWD": -3}
BIG_MISS   = {"GK": -10,"DEF": -10,"MID": -13,"FWD": -15}   # base -10 + pos extra
# NOTE (ses12): corrected vs published docs.sport.fun scoring matrix.
# Miscontrol/Dispossess: Base0, GK-5/DEF-5/MID-3/FWD-1. DuelLost: GK-3/DEF-3/MID-2/FWD-1.
MISCONTROL = {"GK": -5, "DEF": -5, "MID": -3, "FWD": -1}
DISPOSSESS = {"GK": -5, "DEF": -5, "MID": -3, "FWD": -1}
DRIBBLE    = {"GK": 3,  "DEF": 3,  "MID": 4,  "FWD": 5}     # base 3 + pos (1/2)
CLEANSHEET = {"GK": 40, "DEF": 30, "MID": 10, "FWD": 0}
CONCEDED   = {"GK": -5, "DEF": -5, "MID": -3, "FWD": 0}
DUEL_LOST  = {"GK": -3, "DEF": -3, "MID": -2, "FWD": -1}
OFFSIDE    = {"GK": 0,  "DEF": 0,  "MID": -3, "FWD": -3}
BIG_CHANCE_XG = 0.30
# ses12: docs have NO World Cup row. Only intl comp listed (Nations League) = 10/5;
# big-match modifier -> 30 when BOTH teams' OPTA Power Ranking >= 88. WC tier UNRESOLVED
# (pending user/app confirm). Labels here unchanged (back-test conclusion is robust to it).
WC_WIN_PTS, WC_DRAW_PTS = 30, 15   # <-- ASSUMPTION, likely should be 10/5 + big-match=30

def pos_group(name: str) -> str:
    if not isinstance(name, str): return "MID"
    n = name.lower()
    if "goalkeeper" in n: return "GK"
    if "back" in n or "defend" in n: return "DEF"
    if "forward" in n or "wing" in n or "striker" in n or "attack" in n: return "FWD"
    return "MID"

def col(df, name):
    """Safe column access (statsbombpy omits columns that never occur in a match)."""
    return df[name] if name in df.columns else pd.Series([np.nan] * len(df), index=df.index)

# ---- minutes + position from substitutions + Starting XI ---------------------
# NOTE: the lineup `positions` from/to strings are unreliable (per-period clocks,
# garbled tactical-shift rows, null `to` on extra-time games -> minutes blew up to
# 212 for Messi in the WC2022 final). Substitution events are the clean source:
# a starter plays until subbed off (else match_end); a sub plays from on-minute to
# off-minute (else match_end). Position GROUP still comes from the first spell.
def player_minutes(lineups, ev, match_end):
    typ = col(ev, "type"); pl = col(ev, "player")
    repl = col(ev, "substitution_replacement"); mn = col(ev, "minute")
    sub_off, sub_on = {}, {}
    for i in ev.index[typ == "Substitution"]:
        off, on = pl[i], repl[i]
        if isinstance(off, str): sub_off[off] = float(mn[i])
        if isinstance(on, str): sub_on[on] = float(mn[i])
    rows = []
    for team, ldf in lineups.items():
        for _, p in ldf.iterrows():
            name = p.get("player_name")
            spells = p.get("positions") or []
            if not spells:
                continue                      # unused sub — never took the pitch
            started = any(s.get("start_reason") == "Starting XI" for s in spells)
            on_min = 0.0 if started else sub_on.get(name)
            if on_min is None:
                continue                      # not a starter, no recorded sub-on
            off_min = sub_off.get(name, match_end)
            mins = max(0.0, off_min - on_min)
            if mins > 0:
                rows.append(dict(player=name, team=team,
                                 minutes=round(mins, 1), started=started,
                                 pos=pos_group(spells[0].get("position"))))
    return pd.DataFrame(rows)

def _mins(v):
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, str) and ":" in v:           # "MM:SS"
        m, s = v.split(":"); return int(m) + int(s) / 60.0
    try: return float(v)
    except Exception: return 0.0

# ---- score one match ---------------------------------------------------------
def score_match(ev, lineups, match_row):
    # Drop the penalty shootout (period 5): its pens are NOT match goals and its
    # minutes are not played time. This fixes both the 7-3 "score" and the minutes.
    ev = ev[col(ev, "period").fillna(1) <= 4].copy()
    match_end = float(col(ev, "minute").max() or 90)
    pm = player_minutes(lineups, ev, match_end)
    if pm.empty: return pd.DataFrame()
    pm = pm.set_index("player")

    typ = col(ev, "type")
    player = col(ev, "player")
    # team goals (for win/draw + clean sheet), excluding own goals from scorer team
    teams = list(lineups.keys())
    goals_for = {t: 0 for t in teams}
    sh_out = col(ev, "shot_outcome")
    for t in teams:
        goals_for[t] = int(((typ == "Shot") & (sh_out == "Goal") & (col(ev, "team") == t)).sum())
    # own goals add to the OTHER team
    og_for = col(ev, "type").eq("Own Goal For")
    for t in teams:
        goals_for[t] += int((og_for & (col(ev, "team") == t)).sum())
    opp = {teams[0]: teams[1], teams[1]: teams[0]}

    comp = {}  # player -> {component: pts}
    def add(pl, key, v):
        if not isinstance(pl, str) or pl not in pm.index: return
        comp.setdefault(pl, {}).setdefault(key, 0.0)
        comp[pl][key] += v

    xg = col(ev, "shot_statsbomb_xg")
    pass_assist = col(ev, "pass_goal_assist").fillna(False)
    pass_outcome = col(ev, "pass_outcome")      # NaN == complete in StatsBomb
    end_loc = col(ev, "pass_end_location")
    loc = col(ev, "location")
    drib_out = col(ev, "dribble_outcome")
    duel_out = col(ev, "duel_outcome")
    intercept = col(ev, "interception_outcome")
    fc_card = col(ev, "foul_committed_card")
    bb_card = col(ev, "bad_behaviour_card")
    fw_pen = col(ev, "foul_won_penalty").fillna(False)
    gk_out = col(ev, "goalkeeper_outcome")
    gk_type = col(ev, "goalkeeper_type")

    for i in ev.index:
        pl, t = player[i], typ[i]
        if t == "Shot":
            o = sh_out[i]
            if o == "Goal":
                add(pl, "goals", PTS["goal"]); add(pl, "sot", PTS["sot"])
            elif o in ("Saved", "Saved To Post", "Saved Off Target"):
                add(pl, "sot", PTS["sot"])
            elif o == "Blocked":
                add(pl, "shot_blocked", PTS["shot_blocked"])
            else:  # Off T, Wayward, Post
                g = pm.loc[pl, "pos"] if pl in pm.index else "MID"
                add(pl, "shot_off", SHOT_OFF[g])
            # ~big chance missed proxy
            if pd.notna(xg[i]) and xg[i] >= BIG_CHANCE_XG and o != "Goal":
                g = pm.loc[pl, "pos"] if pl in pm.index else "MID"
                add(pl, "~big_chance_missed", BIG_MISS[g])
        elif t == "Pass":
            complete = pd.isna(pass_outcome[i])
            if complete and isinstance(loc[i], list):
                add(pl, "passes", PTS["pass_opp"] if loc[i][0] >= 60 else PTS["pass_own"])
            if bool(pass_assist[i]):
                add(pl, "assist", PTS["assist"])
            # ~big chance created proxy: a completed pass that becomes a high-xG shot
            # (approx via shot_key_pass linkage is omitted in v0; see notes)
        elif t == "Dribble":
            if drib_out[i] == "Complete":
                g = pm.loc[pl, "pos"] if pl in pm.index else "MID"
                add(pl, "dribble", DRIBBLE[g])
        elif t == "Miscontrol":
            g = pm.loc[pl, "pos"] if pl in pm.index else "MID"; add(pl, "miscontrol", MISCONTROL[g])
        elif t == "Dispossessed":
            g = pm.loc[pl, "pos"] if pl in pm.index else "MID"; add(pl, "dispossessed", DISPOSSESS[g])
        elif t == "Foul Won":
            add(pl, "foul_won", PTS["foul_won"])
            if bool(fw_pen[i]): add(pl, "pen_won", PTS["pen_won"])
        elif t == "Foul Committed":
            add(pl, "foul", PTS["foul"])
            if fc_card[i] in ("Yellow Card", "Second Yellow"): add(pl, "yellow", PTS["yellow"])
            if fc_card[i] == "Red Card": add(pl, "red", PTS["red"])
        elif t == "Bad Behaviour":
            if bb_card[i] in ("Yellow Card", "Second Yellow"): add(pl, "yellow", PTS["yellow"])
            if bb_card[i] == "Red Card": add(pl, "red", PTS["red"])
        elif t == "Duel":
            if duel_out[i] in ("Won", "Success In Play", "Success Out"):
                add(pl, "duel_won", PTS["duel_won"])
                if "Tackle" in str(col(ev, "duel_type")[i]): add(pl, "tackle", PTS["tackle"])
            elif duel_out[i] in ("Lost In Play", "Lost Out", "Lost"):
                g = pm.loc[pl, "pos"] if pl in pm.index else "MID"; add(pl, "duel_lost", DUEL_LOST[g])
        elif t == "Interception":
            inbox = isinstance(loc[i], list) and loc[i][0] >= 102 and 18 <= loc[i][1] <= 62
            add(pl, "interception", PTS["interception_box"] if inbox else PTS["interception"])
        elif t == "Ball Recovery":
            add(pl, "recovery", PTS["recovery"])
        elif t == "Clearance":
            add(pl, "clearance", PTS["clearance"])
        elif t == "Block":
            add(pl, "block", PTS["block"])
        elif t == "Offside":
            g = pm.loc[pl, "pos"] if pl in pm.index else "MID"; add(pl, "offside", OFFSIDE[g])
        elif t == "Own Goal Against":
            add(pl, "own_goal", PTS["own_goal"])
        elif t == "Goal Keeper":
            if gk_out[i] in ("Saved Twice", "Success", "Saved", "In Play Safe", "Touched Out"):
                add(pl, "gk_save", PTS["save_in"])
            if str(gk_type[i]) == "Penalty Saved": add(pl, "gk_save_pen", PTS["save_pen"])

    # appearance + clean sheet + conceded (per player, needs minutes & team)
    out = []
    for pl, r in pm.reset_index().iterrows():
        name = r["player"]; t = r["team"]; g = r["pos"]
        d = comp.get(name, {})
        d["appearance"] = PTS["start"] if r["started"] else PTS["sub_on"]
        if r["minutes"] >= 45 and goals_for[opp[t]] == 0:
            d["clean_sheet"] = CLEANSHEET[g]
        if goals_for[opp[t]] > 0:
            d["conceded"] = CONCEDED[g] * goals_for[opp[t]]
        # win/draw bonus
        gf, ga = goals_for[t], goals_for[opp[t]]
        d["result_bonus"] = WC_WIN_PTS if gf > ga else (WC_DRAW_PTS if gf == ga else 0)
        row = dict(match_id=match_row["match_id"],
                   date=match_row.get("match_date"), team=t, opponent=opp[t],
                   player=name, pos=g, minutes=r["minutes"], started=r["started"],
                   gf=gf, ga=ga, sr_total=round(sum(d.values()), 1))
        row.update({k: round(v, 2) for k, v in d.items()})
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp", type=int, default=43)
    ap.add_argument("--season", type=int, default=106)
    ap.add_argument("--smoke", action="store_true", help="one match, print sanity table")
    args = ap.parse_args()
    try:
        from statsbombpy import sb
    except ImportError:
        sys.exit("Install first:  pip3 install statsbombpy --break-system-packages")

    matches = sb.matches(competition_id=args.comp, season_id=args.season)
    matches = matches.sort_values("match_date").reset_index(drop=True)
    if args.smoke:
        matches = matches.tail(1)   # the final = best sanity check (big names)
    print(f"scoring {len(matches)} match(es) from comp {args.comp}/{args.season} ...")

    frames = []
    for _, m in matches.iterrows():
        mid = m["match_id"]
        try:
            ev = sb.events(match_id=mid)
            lu = sb.lineups(match_id=mid)
            df = score_match(ev, lu, m)
            frames.append(df)
            print(f"  {m['home_team']} {m['home_score']}-{m['away_score']} "
                  f"{m['away_team']}  ->  {len(df)} players")
        except Exception as e:
            print(f"  [skip] match {mid}: {e}")

    full = pd.concat(frames, ignore_index=True)
    path = os.path.join(OUT, "sr_player_match.csv" if not args.smoke else "sr_smoke.csv")
    full.to_csv(path, index=False)
    print(f"\nwrote {len(full)} player-match rows -> {path}")

    if args.smoke:
        top = full.sort_values("sr_total", ascending=False).head(12)
        cols = ["player", "team", "pos", "minutes", "gf", "ga", "sr_total"]
        print("\nTop SR performers in this match (sanity check):")
        print(top[cols].to_string(index=False))
        print("\nEyeball: goalscorers and 90-min defenders on the clean-sheet side "
              "should sit near the top. If they don't, ping Claude before the full run.")


if __name__ == "__main__":
    main()
