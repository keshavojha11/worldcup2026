"""
28_dossier.py — knockout match dossier (markdown) for all 16 R32 ties.

Composes three READ-ONLY sources (nothing here re-models anything):
  knockout/r32_predictions.csv  frozen v1_poisson: advance %, 90' W/D/L, likely score
  knockout/r32_scorers.csv      pre-registered scorer layer (27_scorers.py)
  shootouts.csv                 team shootout records (penalty note, tight ties only)

Writes knockout/R32_dossier.md. Run: python3 28_dossier.py
"""
import pandas as pd

TIGHT = 0.58          # max advance <= this => coin-flip tie => add a penalty note
SINCE = "2014-01-01"  # shootout look-back

def shootout_rec(s, team):
    sub = s[((s.home_team == team) | (s.away_team == team)) & (s.date >= SINCE)]
    return int((sub.winner == team).sum()), len(sub)

def scorer_line(sc, no, team):
    r = sc[(sc["match"] == no) & (sc["team"] == team)].sort_values("p_score", ascending=False)
    bits = []
    for _, p in r.iterrows():
        name = p["player"]
        tags = []
        if p["conf"] == "LOW": name = "~" + name
        if p["pen_share"] >= 0.34: tags.append("pen")
        if p["wc_goals"] > 0: tags.append(f"{int(p['wc_goals'])}@WC")
        tag = f" ({', '.join(tags)})" if tags else ""
        bits.append(f"{name} {p['p_score']:.0%}{tag}")
    return ", ".join(bits)

def watch(sc, no, team):
    r = sc[(sc["match"] == no) & (sc["team"] == team) & (sc["is_watch"] == 1)]
    return r.iloc[0]["player"] if len(r) else "—"

def main():
    pred = pd.read_csv("knockout/r32_predictions.csv")
    sc = pd.read_csv("knockout/r32_scorers.csv")
    s = pd.read_csv("shootouts.csv", parse_dates=["date"])

    L = []
    L.append("# Round of 32 — match dossiers (frozen model + scorer layer)\n")
    L.append("Generated 2026-06-28, pre-kickoff. Model = frozen `v1_poisson` "
             "(`26_knockout_r32.py`). Scorers = pre-registered recency layer "
             "(`27_scorers.py`, see `PREREG_SCORERS.md`). **This is a goal-threat view**: "
             "`P` = chance that player scores in the tie; it does not rank defenders, "
             "playmakers, or assists, and there is no rotation model. Tags: `pen` = penalty-"
             "heavy share, `N@WC` = goals already scored this World Cup, `~` = low-confidence "
             "(older data, squad unconfirmed).\n")
    L.append("---\n")

    for _, m in pred.iterrows():
        no, h, a = int(m["match"]), m["home"], m["away"]
        advh, adva = m["adv_home"], m["adv_away"]
        wdl = f"{m['p_home_90']:.0%} / {m['p_draw_90']:.0%} / {m['p_away_90']:.0%}"
        fav = h if advh >= adva else a
        edge_note = ""
        if m["host_edge"] in (h, a):
            edge_note = f"  _(host edge: {m['host_edge']})_"
        L.append(f"## M{no} · {m['date']} · {h} v {a}")
        L.append(f"_{m['venue']}_{edge_note}\n")
        L.append(f"- **Advance:** {h} {advh:.0%} / {a} {adva:.0%}  →  model leans **{fav}**")
        L.append(f"- **90 minutes (W/D/L):** {wdl}  ·  likely score **{m['ml_score']}**")
        L.append(f"- **Likely scorers — {h}:** {scorer_line(sc, no, h)}")
        L.append(f"- **Likely scorers — {a}:** {scorer_line(sc, no, a)}")
        L.append(f"- **Watch:** {watch(sc, no, h)} ({h})  ·  {watch(sc, no, a)} ({a})")
        if max(advh, adva) <= TIGHT:
            wh, nh = shootout_rec(s, h)
            wa, na = shootout_rec(s, a)
            L.append(f"- **Coin-flip — penalties in play.** Shootout record since 2014: "
                     f"{h} {wh}/{nh}, {a} {wa}/{na}. _(Model resolves pens as a 50/50; "
                     f"this is historical context, not a model input.)_")
        L.append("")
    L.append("---\n")
    L.append("_Caveats: goal-threat only; partial WC2026 data (13 of 72 group games "
             "harvested for the boost); penalty takers flagged but not separately modelled; "
             "a watch player could be rested or suspended. Grade after each round vs the "
             "top-scorer baseline (PREREG_SCORERS.md)._")

    open("knockout/R32_dossier.md", "w").write("\n".join(L))
    print("wrote knockout/R32_dossier.md  (16 ties)")

if __name__ == "__main__":
    main()
