"""
27_scorers.py — additive player scorer / watch layer for the knockouts.

Pre-registered in PREREG_SCORERS.md. Does NOT touch the frozen v1_poisson model:
it only READS the model's expected goals (lambda) from knockout/r32_predictions.csv
and splits each team's lambda across its players by recency-weighted goal share.

    exp_goals(player) = share(player) * lambda_team
    P(scores >=1)     = 1 - exp(-exp_goals)
    watch(side)       = argmax exp_goals  (HIGH/MED confidence only)

Data:
  - goalscorers.csv         history -> 2026-03-31 (own goals dropped)
  - commentary/*_events.csv WC2026 group goals (13 of 72 games) -> appended as
                            recent goals so the same recency weighting boosts them
                            and marks the scorer HIGH confidence + "scored at WC".

Outputs:
  knockout/r32_scorers.csv  (long: one row per named player per side per tie)
Run:  python3 27_scorers.py
"""
import csv, glob, os, unicodedata
from datetime import date
import numpy as np
import pandas as pd

HALF_LIFE = 2.0
REF = pd.Timestamp(date.today())
TOPN = 4                      # players named per side
KO = {'South Africa','Canada','Germany','Paraguay','Netherlands','Morocco','Brazil',
      'Japan','France','Sweden','Ivory Coast','Norway','Mexico','Ecuador','England',
      'DR Congo','United States','Bosnia and Herzegovina','Belgium','Senegal','Portugal',
      'Croatia','Spain','Austria','Switzerland','Algeria','Argentina','Cape Verde',
      'Colombia','Ghana','Australia','Egypt'}

def norm(s):
    """Accent/case-insensitive key so 'Vinícius Júnior' == 'Vinicius Junior'."""
    if not isinstance(s, str): return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())

def load_goals():
    g = pd.read_csv("goalscorers.csv", parse_dates=["date"])
    g = g[g["team"].isin(KO)].copy()
    g["own_goal"] = g["own_goal"].astype(str).str.upper().eq("TRUE")
    g["penalty"]  = g["penalty"].astype(str).str.upper().eq("TRUE")
    g = g[~g["own_goal"]].copy()
    g["src"] = "history"
    return g[["date", "team", "scorer", "penalty", "src"]]

def harvest_wc_goals():
    """WC2026 group goals from the commentary we transcribed (partial coverage)."""
    rows = []
    for f in glob.glob("commentary/*_events.csv"):
        d = pd.read_csv(f)
        for _, e in d[d["event_type"].isin(["goal", "penalty_scored"])].iterrows():
            t, p = e.get("team"), e.get("player")
            if t in KO and isinstance(p, str) and p.strip():
                rows.append(dict(date=pd.Timestamp("2026-06-18"), team=t, scorer=p.strip(),
                                 penalty=(e["event_type"] == "penalty_scored"), src="wc2026"))
    return pd.DataFrame(rows)

def build_shares():
    g = load_goals()
    wc = harvest_wc_goals()
    allg = pd.concat([g, wc], ignore_index=True) if len(wc) else g
    allg["key"] = allg["scorer"].map(norm)
    age = (REF - allg["date"]).dt.days / 365.25
    allg["w"] = 0.5 ** (age / HALF_LIFE)
    # canonical display name = most recent spelling seen for that key+team
    disp = (allg.sort_values("date").groupby(["team", "key"])["scorer"].last())
    agg = allg.groupby(["team", "key"]).agg(
        w=("w", "sum"),
        last=("date", "max"),
        pen_w=("w", lambda s: s[allg.loc[s.index, "penalty"]].sum()),
        wc=("src", lambda s: int((s == "wc2026").sum())),
    ).reset_index()
    agg["player"] = agg.set_index(["team", "key"]).index.map(disp).to_numpy()
    team_w = agg.groupby("team")["w"].transform("sum")
    agg["share"] = agg["w"] / team_w
    agg["pen_share"] = np.where(agg["w"] > 0, agg["pen_w"] / agg["w"], 0.0)
    yr = agg["last"].dt.year
    agg["conf"] = np.where(yr >= 2025, "HIGH", np.where(yr >= 2023, "MED", "LOW"))
    return agg

def confident_top(team_rows, lam, n=TOPN):
    r = team_rows.copy()
    r["exp_goals"] = r["share"] * lam
    r["p_score"] = 1 - np.exp(-r["exp_goals"])
    r = r.sort_values("exp_goals", ascending=False)
    return r

def main():
    shares = build_shares()
    pred = pd.read_csv("knockout/r32_predictions.csv")
    out = []
    print(f"recency-weighted scorer engine  (half-life {HALF_LIFE}y, ref {REF.date()})")
    print("WC2026 group goals harvested from commentary:",
          int(shares["wc"].sum()), "goal-rows across",
          shares.loc[shares.wc > 0, "team"].nunique(), "teams\n")
    for _, m in pred.iterrows():
        for side, team, lam in [("home", m["home"], m["xg_home"]), ("away", m["away"], m["xg_away"])]:
            tr = shares[shares["team"] == team]
            top = confident_top(tr, lam).head(TOPN)
            # watch = best HIGH/MED exp_goals; fall back to best overall if none
            elig = top[top["conf"].isin(["HIGH", "MED"])]
            watch_key = (elig.iloc[0]["key"] if len(elig) else top.iloc[0]["key"]) if len(top) else None
            for _, p in top.iterrows():
                out.append(dict(match=int(m["match"]), side=side, team=team, lam_team=round(lam, 2),
                                player=p["player"], share=round(p["share"], 4),
                                exp_goals=round(p["exp_goals"], 3), p_score=round(p["p_score"], 3),
                                conf=p["conf"], pen_share=round(p["pen_share"], 2),
                                wc_goals=int(p["wc"]), is_watch=int(p["key"] == watch_key)))
    od = pd.DataFrame(out)
    os.makedirs("knockout", exist_ok=True)
    od.to_csv("knockout/r32_scorers.csv", index=False)

    # sanity print: watch picks for a few marquee ties
    print("WATCH PICKS (sanity):")
    pmap = {int(r["match"]): (r["home"], r["away"]) for _, r in pred.iterrows()}
    for no in [77, 76, 86, 75, 79, 73]:
        w = od[(od["match"] == no) & (od["is_watch"] == 1)]
        h, a = pmap[no]
        bits = " | ".join(f"{r['team']}: {r['player']} ({r['p_score']:.0%}, {r['conf']})"
                          for _, r in w.iterrows())
        print(f"  M{no} {h} v {a}\n     {bits}")
    print(f"\nwrote knockout/r32_scorers.csv  ({len(od)} rows)")

if __name__ == "__main__":
    main()
