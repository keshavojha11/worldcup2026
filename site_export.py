"""
site_export.py — emit the four JSON data files the scoreboard site consumes.

READ-ONLY on the frozen model and logs. Produces (into jobhunt/site_data/, copy to
the Next.js public/ folder):
  model.json        frozen v1_poisson coefficients -> client-side engine picker
  scoreboard.json   every graded v1_poisson prediction + live hero stats
  calibration.json  reliability buckets from the 3,343-match walk-forward backtest
  misses.json       curated, real wrong calls for the "misses museum"

Run: python3 site_export.py
"""
import json, os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from wc_model import FrozenModel, RHO, MAX_GOALS, HOST_NATIONS

OUT = "jobhunt/site_data"
os.makedirs(OUT, exist_ok=True)
OUTCOMES = ["H", "D", "A"]

def brier(p, oi):
    o = np.zeros(3); o[oi] = 1.0
    return float(np.sum((np.array(p) - o) ** 2))

def rps(p, oi):
    o = np.zeros(3); o[oi] = 1.0
    cp, co = np.cumsum(p), np.cumsum(o)
    return float(np.sum((cp - co) ** 2) / 2.0)

def res_to_idx(r):
    return {"home": 0, "draw": 1, "away": 2, "H": 0, "D": 1, "A": 2}.get(str(r))

# ---------- 1. model.json (frozen coefficients) ------------------------------
def export_model():
    m = FrozenModel()
    k = m.k
    teams = {t: {"attack": round(float(m.c[1 + m.idx[t]]), 6),
                 "defense": round(float(m.c[1 + k + m.idx[t]]), 6)} for t in m.teams}
    obj = {"intercept": round(m.b, 6), "home_edge_coef": round(float(m.c[0]), 6),
           "home_edge_mult": round(m.home_edge, 4), "rho": RHO, "max_goals": MAX_GOALS,
           "host_nations": sorted(HOST_NATIONS), "n_teams": k,
           "note": "lambda = exp(intercept + (home_edge_coef if host & not neutral) + attack[h] + defense[a]); "
                   "Dixon-Coles tweak on the 4 low-score cells with rho; frozen, do not edit.",
           "teams": teams}
    json.dump(obj, open(f"{OUT}/model.json", "w"), indent=1)
    return m

# ---------- 2. scoreboard.json (graded predictions + hero stats) -------------
def export_scoreboard():
    rows = []
    # group + friendly predictions (official model only)
    p = pd.read_csv("predictions_log.csv")
    p = p[(p["model"] == "v1_poisson") & p["result"].notna() & (p["result"].astype(str) != "")]
    for _, r in p.iterrows():
        oi = res_to_idx(r["result"])
        if oi is None:
            continue
        probs = [float(r["p_home"]), float(r["p_draw"]), float(r["p_away"])]
        pick_i = int(np.argmax(probs))
        stage = "friendly" if r["date"] <= "2026-06-10" else "group"
        rows.append(dict(date=r["date"], home=r["home_team"], away=r["away_team"],
                         stage=stage, p=[round(x, 3) for x in probs],
                         actual=OUTCOMES[oi], pick=OUTCOMES[pick_i], hit=int(pick_i == oi),
                         score=(f"{int(r['home_score'])}-{int(r['away_score'])}"
                                if pd.notna(r["home_score"]) else None),
                         ml_score=(r["ml_score"] if isinstance(r["ml_score"], str) else None),
                         brier=round(brier(probs, oi), 4), rps=round(rps(probs, oi), 4)))
    # knockout ties already graded (90' result)
    kf = "knockout/r32_predictions.csv"
    if os.path.exists(kf):
        kk = pd.read_csv(kf)
        kk = kk[kk["result"].notna() & (kk["result"].astype(str) != "")]
        for _, r in kk.iterrows():
            probs = [float(r["p_home_90"]), float(r["p_draw_90"]), float(r["p_away_90"])]
            # parse 90' outcome from the score in result, e.g. "SA 0-1 Canada (...)"
            import re
            mscore = re.search(r"(\d+)\s*-\s*(\d+)", str(r["result"]))
            if not mscore:
                continue
            hs, as_ = int(mscore.group(1)), int(mscore.group(2))
            oi = 0 if hs > as_ else 1 if hs == as_ else 2
            pick_i = int(np.argmax(probs))
            rows.append(dict(date=r["date"], home=r["home"], away=r["away"], stage="r32",
                             p=[round(x, 3) for x in probs], actual=OUTCOMES[oi],
                             pick=OUTCOMES[pick_i], hit=int(pick_i == oi), score=f"{hs}-{as_}",
                             ml_score=r.get("ml_score"), brier=round(brier(probs, oi), 4),
                             rps=round(rps(probs, oi), 4)))
    rows.sort(key=lambda x: x["date"])

    # climatology base rates from played history
    hist = pd.read_csv("matches_played.csv").dropna(subset=["home_score", "away_score"])
    hh = (hist["home_score"] > hist["away_score"]).mean()
    dd = (hist["home_score"] == hist["away_score"]).mean()
    aa = (hist["home_score"] < hist["away_score"]).mean()
    clim = [float(hh), float(dd), float(aa)]
    comp = [r for r in rows if r["stage"] != "friendly"]   # headline = competitive only
    def mean_rps(rs, use_clim=False):
        if not rs: return None
        vals = [rps(clim, OUTCOMES.index(r["actual"])) if use_clim else r["rps"] for r in rs]
        return float(np.mean(vals))
    m_rps, c_rps = mean_rps(comp), mean_rps(comp, True)
    stats = dict(
        n_graded=len(rows), n_competitive=len(comp),
        accuracy=round(np.mean([r["hit"] for r in comp]), 3) if comp else None,
        exact_scorelines=int(sum(1 for r in comp if r.get("ml_score") and r["ml_score"] == r["score"])),
        model_rps=round(m_rps, 4) if m_rps else None,
        climatology_rps=round(c_rps, 4) if c_rps else None,
        rps_improvement_pct=round(100 * (c_rps - m_rps) / c_rps, 1) if m_rps else None,
        qualifiers_called="26/32",
        updated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    json.dump(dict(stats=stats, rows=rows), open(f"{OUT}/scoreboard.json", "w"), indent=1)
    return stats

# ---------- 3. calibration.json (from the backtest) --------------------------
def export_calibration():
    b = pd.read_csv("backtest_predictions.csv")
    amap = {"H": 0, "D": 1, "A": 2}
    P, Y = [], []
    for _, r in b.iterrows():
        oi = amap.get(str(r["actual"]))
        if oi is None: continue
        for j, col in enumerate(["p_home", "p_draw", "p_away"]):
            P.append(float(r[col])); Y.append(1 if j == oi else 0)
    P, Y = np.array(P), np.array(Y)
    edges = np.linspace(0, 1, 11)
    buckets, N, ece = [], len(P), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        msk = (P >= lo) & (P < hi if hi < 1 else P <= hi)
        n = int(msk.sum())
        if n == 0:
            buckets.append(dict(lo=round(lo, 1), hi=round(hi, 1), n=0, predicted=None, observed=None)); continue
        pm, om = float(P[msk].mean()), float(Y[msk].mean())
        ece += (n / N) * abs(pm - om)
        buckets.append(dict(lo=round(lo, 1), hi=round(hi, 1), n=n,
                            predicted=round(pm, 3), observed=round(om, 3)))
    obj = dict(source="walk-forward backtest, 3,343 out-of-sample matches (2023-01 to 2026-06)",
               n_predictions=N, ece=round(float(ece), 4), buckets=buckets)
    json.dump(obj, open(f"{OUT}/calibration.json", "w"), indent=1)
    return obj

# ---------- 4. misses.json (curated, real) -----------------------------------
def export_misses():
    p = pd.read_csv("predictions_log.csv")
    def prob(home, away, model="v1_poisson"):
        r = p[(p.home_team == home) & (p.away_team == away) & (p.model == model)]
        return None if not len(r) else [round(float(r.iloc[0].p_home), 2),
                                        round(float(r.iloc[0].p_draw), 2), round(float(r.iloc[0].p_away), 2)]
    misses = [
        dict(title="France 1-2 Ivory Coast", tag="friendly · day one",
             model=f"France favoured {int((prob('France','Ivory Coast') or [0])[0]*100)}%",
             line="Tournament opener for the model, and it got humbled. A noisy warm-up friendly, "
                  "but a miss is a miss and it goes on the board."),
        dict(title="Spain 1-1 Iraq", tag="friendly",
             model=f"Spain heavy favourite ({int((prob('Spain','Iraq') or [0])[0]*100)}%)",
             line="The other day-one miss. Both early favourites failed; the back-test said this was "
                  "noise, not a broken model, and it was right once the real games started."),
        dict(title="Uruguay & South Korea sent home", tag="group stage · qualification",
             model="rated 90% and 95% to reach the knockouts",
             line="The model's two most confident qualifiers both went out. Cape Verde, rated 30%, "
                  "went through above two-time champions Uruguay. Football."),
        dict(title="South Africa 0-1 Canada", tag="round of 32 · a half-miss",
             model="exact scoreline right, scorer pick wrong",
             line="Called the 0-1 to the goal and Canada at 73%, but the player-to-watch (Jonathan "
                  "David) didn't score. Eustaquio nicked it in stoppage time. Right result, wrong man."),
    ]
    json.dump(dict(misses=misses), open(f"{OUT}/misses.json", "w"), indent=1)
    return misses

if __name__ == "__main__":
    export_model()
    stats = export_scoreboard()
    cal = export_calibration()
    ms = export_misses()
    print("wrote 4 files to", OUT)
    print(f"  scoreboard: {stats['n_graded']} graded ({stats['n_competitive']} competitive), "
          f"acc {stats['accuracy']}, model RPS {stats['model_rps']} vs clim {stats['climatology_rps']} "
          f"(+{stats['rps_improvement_pct']}%), {stats['exact_scorelines']} exact scorelines")
    print(f"  calibration: {cal['n_predictions']} preds, ECE {cal['ece']}")
    print(f"  misses: {len(ms)} curated")
