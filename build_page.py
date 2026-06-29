#!/usr/bin/env python3
"""
Build the live WC2026 forecast page from predictions_log.csv.
Run:  python3 build_page.py
Then: vercel public/ --prod
"""
import pandas as pd, numpy as np, json, math, sys
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).parent
OUT  = HERE / "public" / "index.html"

# ── Load & filter to v1_poisson ──────────────────────────────────────────────
df = pd.read_csv(HERE / "predictions_log.csv", parse_dates=["date"])
v1 = df[df["model"] == "v1_poisson"].copy()
v1 = v1.sort_values("date")

GRADED_RESULTS = {"home", "draw", "away"}
graded = v1[v1["result"].isin(GRADED_RESULTS)].copy()
pending = v1[~v1["result"].isin(GRADED_RESULTS)].copy()

# ── Compute Brier / RPS / hit ─────────────────────────────────────────────────
CLIM = [0.490, 0.227, 0.283]

def brier(row):
    p = [row.p_home, row.p_draw, row.p_away]
    a = [int(row.result=="home"), int(row.result=="draw"), int(row.result=="away")]
    return sum((p[i]-a[i])**2 for i in range(3))

def rps(p_list, result):
    a = [int(result=="home"), int(result=="draw"), int(result=="away")]
    cp = [sum(p_list[:i+1]) for i in range(3)]
    ca = [sum(a[:i+1]) for i in range(3)]
    return sum((cp[i]-ca[i])**2 for i in range(2)) / 2

def is_hit(row):
    probs = {"home": row.p_home, "draw": row.p_draw, "away": row.p_away}
    return max(probs, key=probs.get) == row.result

graded["brier"] = graded.apply(brier, axis=1)
graded["rps"]   = graded.apply(lambda r: rps([r.p_home, r.p_draw, r.p_away], r.result), axis=1)
graded["rps_clim"] = graded.apply(lambda r: rps(CLIM, r.result), axis=1)
graded["hit"]   = graded.apply(is_hit, axis=1)

n         = len(graded)
n_hits    = int(graded["hit"].sum())
avg_brier = graded["brier"].mean()
avg_rps   = graded["rps"].mean()
avg_rps_clim = graded["rps_clim"].mean()
rps_pct   = (avg_rps_clim - avg_rps) / avg_rps_clim * 100

# ── Stage classification ──────────────────────────────────────────────────────
GROUP_END  = pd.Timestamp("2026-06-27")
R32_START  = pd.Timestamp("2026-06-28")
R16_START  = pd.Timestamp("2026-07-02")
QF_START   = pd.Timestamp("2026-07-05")
SF_START   = pd.Timestamp("2026-07-08")
FINAL_DATE = pd.Timestamp("2026-07-19")
FRIENDLY_DATES = {pd.Timestamp("2026-06-04"), pd.Timestamp("2026-06-05"),
                  pd.Timestamp("2026-06-06"), pd.Timestamp("2026-06-07"),
                  pd.Timestamp("2026-06-08"), pd.Timestamp("2026-06-09"),
                  pd.Timestamp("2026-06-10")}

def stage_label(d):
    d = pd.Timestamp(d)
    if d in FRIENDLY_DATES: return "Friendly"
    if d >= FINAL_DATE: return "Final"
    if d >= SF_START:   return "Semi-final"
    if d >= QF_START:   return "Quarter-final"
    if d >= R16_START:  return "Round of 16"
    if d >= R32_START:  return "Round of 32"
    return "Group"

def stage_filter_key(d):
    d = pd.Timestamp(d)
    if d in FRIENDLY_DATES: return "Friendly"
    if d >= R32_START: return "Knockout"
    return "Group"

graded["stage"]      = graded["date"].apply(stage_label)
graded["stage_key"]  = graded["date"].apply(stage_filter_key)
pending["stage"]     = pending["date"].apply(stage_label)
pending["stage_key"] = pending["date"].apply(stage_filter_key)

# ── Score (W·D·L %) ──────────────────────────────────────────────────────────
def wdl(row):
    return f"{round(row.p_home*100)}·{round(row.p_draw*100)}·{round(row.p_away*100)}"

graded["wdl"]  = graded.apply(wdl, axis=1)
pending["wdl"] = pending.apply(wdl, axis=1)

# ── Calibration data from backtest ───────────────────────────────────────────
CALIB_POINTS = [
    {"pred":3.8,"obs":3.1,"n":1115},{"pred":11.6,"obs":10.7,"n":1114},
    {"pred":18.4,"obs":17.0,"n":1114},{"pred":23.9,"obs":25.0,"n":1114},
    {"pred":28.3,"obs":29.0,"n":1115},{"pred":32.6,"obs":34.6,"n":1114},
    {"pred":41.6,"obs":40.1,"n":1114},{"pred":58.1,"obs":56.2,"n":1114},
    {"pred":81.6,"obs":84.3,"n":1115}
]

# ── Build JS match array ──────────────────────────────────────────────────────
def row_to_js(row, has_result=True):
    score = f"{int(row.home_score)}-{int(row.away_score)}" if has_result else "—"
    result = ("HIT" if getattr(row, 'hit', False) else "MISS") if has_result else "—"
    brier_val = round(row.brier, 2) if has_result and hasattr(row, 'brier') else None
    return {
        "date":   pd.Timestamp(row.date).strftime("%b %-d"),
        "stage":  row.stage,
        "skey":   row.stage_key,
        "home":   row.home_team,
        "away":   row.away_team,
        "wdl":    row.wdl,
        "score":  score,
        "result": result,
        "brier":  brier_val,
    }

matches_js = [row_to_js(r, True) for _, r in graded.iterrows()]
pending_js = [row_to_js(r, False) for _, r in pending.iterrows()]
all_matches = matches_js + pending_js
all_matches.sort(key=lambda m: m["date"])  # approximate; JS sorts fine

updated_str = datetime.now(timezone.utc).strftime("%b %-d, %Y %H:%M UTC")

# ── Model parameters (frozen) ─────────────────────────────────────────────────
MODEL_JSON = json.dumps({
    "intercept": -0.0073,
    "home_adv":  0.2377,
    "teams": {
        "Abkhazia":[-0.0135,-0.0297],"Afghanistan":[-0.9462,0.5849],"Albania":[0.3031,-0.7756],
        "Alderney":[-0.4398,0.9194],"Algeria":[0.883,-0.652],"Andorra":[-0.8948,-0.0327],
        "Angola":[0.1582,-0.5113],"Argentina":[1.1902,-1.4535],"Armenia":[0.3052,0.1031],
        "Australia":[0.7615,-0.8428],"Austria":[0.9384,-0.8581],"Azerbaijan":[0.0333,-0.0637],
        "Bahrain":[0.1026,-0.1545],"Bangladesh":[-0.8989,0.795],"Belarus":[0.19,-0.1983],
        "Belgium":[1.1606,-0.9307],"Bolivia":[0.5074,-0.2346],"Bosnia and Herzegovina":[0.4743,-0.3875],
        "Botswana":[-0.1215,-0.0384],"Brazil":[1.272,-1.0975],"Bulgaria":[0.2731,-0.1566],
        "Burkina Faso":[0.5515,-0.4083],"Cambodia":[-0.6837,1.0364],"Cameroon":[0.4572,-0.7305],
        "Canada":[0.6904,-0.7483],"Cape Verde":[0.3438,-0.4278],"Chile":[0.6885,-0.5835],
        "China PR":[0.0478,-0.146],"Colombia":[1.1589,-1.0137],"Congo":[-0.0699,0.235],
        "Costa Rica":[0.4216,-0.325],"Croatia":[1.0206,-0.9369],"Czech Republic":[0.7909,-0.5924],
        "DR Congo":[0.3969,-0.8251],"Denmark":[1.0682,-0.9317],"Ecuador":[0.6584,-1.2688],
        "Egypt":[0.5236,-0.8162],"El Salvador":[-0.3867,-0.039],"England":[1.21,-1.3399],
        "Estonia":[0.0639,-0.0684],"Finland":[0.423,-0.4089],"France":[1.2536,-1.1901],
        "Gabon":[0.3891,-0.0079],"Gambia":[0.454,-0.0111],"Georgia":[0.7042,-0.5023],
        "Germany":[1.345,-0.8623],"Ghana":[0.4781,-0.4668],"Greece":[0.7935,-0.8287],
        "Guinea":[0.2758,-0.3319],"Haiti":[0.3429,-0.0114],"Honduras":[0.1086,-0.1993],
        "Hungary":[0.6618,-0.6114],"Iceland":[0.7145,-0.2939],"India":[-0.686,0.175],
        "Indonesia":[-0.0438,0.1931],"Iran":[0.7559,-0.7284],"Iraq":[0.2629,-0.4892],
        "Israel":[0.8375,-0.2217],"Italy":[1.0427,-0.8704],"Ivory Coast":[0.5933,-0.8022],
        "Jamaica":[0.0535,-0.2416],"Japan":[0.9958,-0.9767],"Jordan":[0.6073,-0.3653],
        "Kazakhstan":[0.1629,-0.1434],"Kenya":[0.096,-0.0388],"Kosovo":[0.6516,-0.6006],
        "Kuwait":[0.0748,0.1011],"Latvia":[-0.0553,-0.0805],"Lebanon":[-0.3853,-0.1729],
        "Libya":[0.1116,-0.2648],"Luxembourg":[-0.027,-0.2293],"Mali":[0.442,-0.9621],
        "Malta":[-0.1961,0.0416],"Mexico":[0.65,-0.8673],"Moldova":[-0.0634,0.1582],
        "Montenegro":[0.2616,-0.1997],"Morocco":[0.8569,-1.3218],"Mozambique":[0.2605,-0.0025],
        "Namibia":[-0.2036,-0.1215],"Nepal":[-1.1013,0.6868],"Netherlands":[1.2684,-0.909],
        "New Zealand":[0.0431,-0.4112],"Nigeria":[0.7491,-0.6904],"North Korea":[0.1391,0.0342],
        "North Macedonia":[0.3956,-0.3845],"Northern Ireland":[0.3905,-0.616],
        "Norway":[1.1911,-0.8045],"Oman":[0.0667,-0.3969],"Pakistan":[-1.9039,0.9667],
        "Palestine":[0.0945,-0.2247],"Panama":[0.4936,-0.3108],"Paraguay":[0.6266,-0.877],
        "Peru":[0.3352,-0.8061],"Philippines":[-0.3243,0.506],"Poland":[0.8329,-0.5531],
        "Portugal":[1.3021,-1.0729],"Qatar":[0.4725,-0.0669],"Republic of Ireland":[0.4643,-0.7019],
        "Romania":[0.6159,-0.6492],"Russia":[0.7576,-0.7726],"Rwanda":[-0.0736,-0.4405],
        "Saudi Arabia":[0.2856,-0.5001],"Scotland":[0.8177,-0.669],"Senegal":[0.828,-0.9101],
        "Serbia":[0.7463,-0.7241],"Sierra Leone":[0.0448,-0.0393],"Slovakia":[0.577,-0.5947],
        "Slovenia":[0.467,-0.8238],"Somalia":[-0.9633,0.2379],"South Africa":[0.4514,-0.4743],
        "South Korea":[0.7654,-0.6573],"Spain":[1.4599,-1.2396],"Sudan":[-0.2304,-0.227],
        "Suriname":[0.0045,-0.0801],"Sweden":[0.9754,-0.5402],"Switzerland":[1.1166,-0.8733],
        "Syria":[0.114,-0.2789],"Tahiti":[-1.3914,0.9633],"Tanzania":[-0.2301,-0.3732],
        "Thailand":[0.0993,0.0958],"Togo":[0.0748,-0.2058],"Trinidad and Tobago":[-0.0383,0.2719],
        "Tunisia":[0.535,-0.8575],"Turkey":[1.0216,-0.6358],"Uganda":[0.1681,-0.2337],
        "Ukraine":[0.8087,-0.5556],"United Arab Emirates":[0.4027,-0.348],
        "United States":[0.7881,-0.5494],"Uruguay":[0.8279,-1.1663],
        "Uzbekistan":[0.4481,-0.7959],"Venezuela":[0.7245,-0.5574],"Vietnam":[-0.0263,0.0555],
        "Wales":[0.6507,-0.6382],"Yemen":[-0.1312,0.4525],"Zambia":[0.309,-0.1613],
        "Zimbabwe":[0.1078,-0.2736],"Curaçao":[0.0675,0.0074],
        "São Tomé and Príncipe":[-0.4316,0.762]
    }
}, ensure_ascii=False)

# ── Generate HTML ─────────────────────────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KO Forecast — World Cup 2026</title>
<meta name="description" content="World Cup 2026 prediction model scorecard. {n} predictions graded, +{rps_pct:.0f}% RPS vs baseline. All predictions made before kickoff, published in full.">
<meta property="og:title" content="KO Forecast — WC2026 Model Scorecard">
<meta property="og:description" content="{n} predictions graded · +{rps_pct:.0f}% vs baseline · ECE 0.013 on 3,343 backtest matches">
<meta property="og:type" content="website">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Lato:wght@900&family=Space+Grotesk:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
:root{{
  --bg:#f1ecdd;--dark:#1c1b17;--olive:#5d6e2c;--olive-lt:#9aad5a;
  --gray:#6f6f6f;--border:#d7d2c0;--alt:#f7f4ea;
}}
html{{scroll-behavior:smooth}}
body{{background:var(--bg);color:var(--dark);font-family:'Space Grotesk',system-ui,sans-serif;
  font-feature-settings:"tnum";line-height:1.65;-webkit-font-smoothing:antialiased}}
@keyframes pulseDot{{0%,100%{{opacity:1}}50%{{opacity:.3}}}}
@keyframes cellFadeIn{{
  from{{opacity:0;transform:perspective(400px) translateZ(-40px) scale(.85)}}to{{opacity:1;transform:none}}
}}
.reveal{{opacity:1}}
nav{{position:sticky;top:0;z-index:100;background:rgba(241,236,221,.95);backdrop-filter:blur(10px);border-bottom:1px solid var(--border)}}
.nav-i{{max-width:880px;margin:0 auto;padding:0 40px;display:flex;align-items:center;justify-content:space-between;height:50px}}
.nav-brand{{font:900 13px/1 Lato;color:var(--olive);letter-spacing:.1em}}
.nav-links{{display:flex;gap:28px}}
.nav-links a{{font:500 12px 'Space Grotesk';color:var(--gray);text-decoration:none;transition:color .2s}}
.nav-links a:hover{{color:var(--dark)}}
#hero{{position:relative;overflow:hidden}}
.hero-dots{{position:absolute;inset:-40px;background-image:radial-gradient(circle,rgba(93,110,44,.14) 1.5px,transparent 1.5px);background-size:28px 28px;pointer-events:none;z-index:0}}
.hero-i{{position:relative;z-index:1;max-width:880px;margin:0 auto;padding:80px 40px 60px}}
.eyebrow{{font:600 10px/1 'Space Grotesk';letter-spacing:.14em;color:var(--olive);text-transform:uppercase;margin-bottom:52px}}
.hero-body{{display:flex;align-items:flex-start;justify-content:space-between;gap:40px;flex-wrap:wrap}}
.hero-left{{flex:1 1 0;min-width:300px}}
.score-row{{display:flex;align-items:baseline;gap:4px}}
.big-num{{font:900 120px/1 Lato;color:var(--dark);letter-spacing:-4px;
  text-shadow:rgba(93,110,44,.1) 2px 2px 0,rgba(93,110,44,.06) 4px 4px 0,rgba(93,110,44,.03) 6px 6px 0}}
.slash{{font:900 48px/1 Lato;color:var(--border);margin:0 6px}}
.total{{font:900 72px/1 Lato;color:var(--gray)}}
.hero-sub{{font:400 18px/1.55 'Space Grotesk';color:var(--gray);margin-top:14px;max-width:360px}}
.hero-sub strong{{color:var(--dark);font-weight:600}}
.hero-stats{{display:flex;gap:36px;margin-top:44px;padding-top:22px;border-top:1px solid var(--border)}}
.sv{{font:900 30px/1 Lato;color:var(--olive)}}
.sl{{font:500 11px/1.4 'Space Grotesk';color:var(--gray);margin-top:5px}}
.live-row{{display:flex;align-items:center;gap:8px;margin-top:24px}}
.dot{{width:7px;height:7px;border-radius:50%;background:#2f7d3f;animation:pulseDot 2s ease infinite;flex-shrink:0}}
.live-txt{{font:500 11px/1 'Space Grotesk';color:var(--gray)}}
.hero-right{{flex:0 0 auto;display:flex;flex-direction:column;align-items:center;gap:6px}}
.calib-lbl{{font:600 10px/1 'Space Grotesk';letter-spacing:.1em;color:var(--gray);text-transform:uppercase;text-align:center;margin-bottom:4px}}
.calib-sub{{font:500 10px/1.3 'Space Grotesk';color:var(--gray);text-align:center;margin-top:3px}}
section{{border-top:1px solid var(--border)}}
.si{{max-width:880px;margin:0 auto;padding:64px 40px}}
.slabel{{font:600 10px/1 'Space Grotesk';letter-spacing:.14em;color:var(--olive);text-transform:uppercase;margin-bottom:8px}}
.ssub{{font:400 15px/1.5 'Space Grotesk';color:var(--gray)}}
.sb-header{{display:flex;align-items:center;justify-content:space-between;margin-bottom:20px;flex-wrap:wrap;gap:12px}}
.tabs{{display:flex;gap:4px}}
.tab{{font:500 11px/1 'Space Grotesk';color:var(--gray);padding:6px 12px;border-radius:20px;border:1px solid transparent;cursor:pointer;background:transparent;transition:all .2s}}
.tab.active{{background:var(--dark);color:var(--bg);border-color:var(--dark)}}
.tab:not(.active):hover{{border-color:var(--border)}}
table{{width:100%;border-collapse:collapse}}
thead th{{font:600 10px/1 'Space Grotesk';letter-spacing:.1em;color:var(--gray);text-transform:uppercase;padding:8px 10px 10px;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}}
thead th.r{{text-align:right}}
tr.row td{{padding:9px 10px;border-bottom:1px solid rgba(215,210,192,.5);font:400 13px/1.3 'Space Grotesk';color:var(--dark);vertical-align:middle}}
tr.row:last-child td{{border-bottom:none}}
.tdate{{color:var(--gray);font-size:12px;white-space:nowrap}}
.tstage{{font:600 10px/1 'Space Grotesk';color:var(--gray);letter-spacing:.06em;text-transform:uppercase;font-size:10px}}
.tteams{{font-weight:500}}
.tvs{{color:var(--gray);font-weight:400}}
.twdl{{font:600 12px/1 'Space Grotesk';color:var(--gray);white-space:nowrap}}
.tscore{{font:600 13px/1 'Space Grotesk';white-space:nowrap}}
.badge{{display:inline-flex;align-items:center;justify-content:center;font:700 9px/1 'Space Grotesk';letter-spacing:.06em;text-transform:uppercase;padding:3px 7px;border-radius:3px;min-width:36px}}
.badge.hit{{background:rgba(154,173,90,.2);color:var(--olive)}}
.badge.miss{{background:rgba(224,122,112,.2);color:#b04030}}
.badge.pending{{background:rgba(215,210,192,.4);color:var(--gray)}}
.tbrier{{font:600 13px/1 'Space Grotesk';color:var(--gray);text-align:right}}
#calibration{{background:var(--alt)}}
.calib-grid{{display:grid;grid-template-columns:1fr 1fr;gap:48px;align-items:start;margin-top:32px}}
.ece{{font:900 56px/1 Lato;color:var(--dark);margin-bottom:8px}}
.ece-lbl{{font:500 13px/1.4 'Space Grotesk';color:var(--gray)}}
.calib-cap{{font:400 12px/1.6 'Space Grotesk';color:var(--gray);margin-top:16px}}
#engine{{background:var(--dark);border-top:none}}
.ei{{max-width:880px;margin:0 auto;padding:64px 40px}}
.elabel{{font:600 10px/1 'Space Grotesk';letter-spacing:.14em;color:var(--olive-lt);text-transform:uppercase;margin-bottom:14px}}
.etitle{{font:900 32px/1.15 Lato;color:var(--bg);margin-bottom:8px}}
.esub{{font:400 16px/1.6 'Space Grotesk';color:rgba(241,236,221,.55);max-width:520px;margin-bottom:36px}}
.ebody{{display:grid;grid-template-columns:1fr 1fr;gap:40px;align-items:start}}
.eselects{{display:flex;flex-direction:column;gap:20px}}
.sel-lbl{{font:600 10px/1 'Space Grotesk';letter-spacing:.1em;color:rgba(241,236,221,.4);text-transform:uppercase;margin-bottom:8px}}
.evs{{font:900 18px/1 Lato;color:rgba(241,236,221,.25);padding-bottom:10px;text-align:center}}
select{{appearance:none;-webkit-appearance:none;border:1px solid rgba(255,255,255,.15);border-radius:6px;padding:11px 14px;background:rgba(255,255,255,.08);font:600 14px 'Space Grotesk';color:var(--bg);cursor:pointer;width:100%}}
select:focus{{outline:2px solid var(--olive-lt);outline-offset:2px}}
select option{{background:#1c1b17;color:var(--bg)}}
.xg-row{{display:flex;align-items:center;gap:20px;margin-bottom:20px}}
.xg-lbl{{font:600 10px/1 'Space Grotesk';letter-spacing:.06em;color:rgba(241,236,221,.35);margin-bottom:6px}}
.xg-val{{font:900 28px/1 Lato;color:var(--bg)}}
.xg-vs{{font:900 16px/1 Lato;color:rgba(241,236,221,.2)}}
.wprobs{{display:flex;gap:0;margin-bottom:24px;border-radius:6px;overflow:hidden}}
.wpb{{flex:1;padding:12px 10px;text-align:center}}
.wpb .wl{{font:500 10px/1 'Space Grotesk';letter-spacing:.06em;color:rgba(241,236,221,.5);text-transform:uppercase;margin-bottom:6px}}
.wpb .wv{{font:900 22px/1 Lato;color:var(--bg)}}
.wpb.hw{{background:rgba(154,173,90,.2)}}
.wpb.dw{{background:rgba(255,255,255,.06)}}
.wpb.aw{{background:rgba(224,122,112,.15)}}
.ga{{font:600 10px/1 'Space Grotesk';letter-spacing:.06em;color:rgba(241,236,221,.35);margin-bottom:8px;margin-left:26px}}
.gh{{writing-mode:vertical-lr;transform:rotate(180deg);font:600 10px/1 'Space Grotesk';letter-spacing:.06em;color:rgba(241,236,221,.35);white-space:nowrap;position:absolute;left:0;top:24px}}
.grid-wrap{{position:relative}}
.sgrid{{display:grid;grid-template-columns:20px repeat(7,1fr);grid-template-rows:20px repeat(7,1fr);gap:3px;margin-left:26px}}
.gh{{display:flex;align-items:center;justify-content:center;font:600 10px/1 Lato;color:rgba(241,236,221,.4);padding-bottom:2px}}
.gl{{display:flex;align-items:center;justify-content:flex-end;padding-right:5px;font:600 10px/1 Lato;color:rgba(241,236,221,.4)}}
.gc{{border-radius:2px;display:flex;align-items:center;justify-content:center;font:900 8px/1 Lato;color:#fff;min-height:28px;cursor:default;animation:cellFadeIn .22s ease both;border:1px solid rgba(255,255,255,.04)}}
.gc.gd{{border:1px solid rgba(212,183,120,.2)}}
.sm-btn{{font:500 12px 'Space Grotesk';color:rgba(241,236,221,.5);background:none;border:none;cursor:pointer;padding:0;display:flex;align-items:center;gap:6px;margin-top:4px}}
.sm-btn:hover{{color:var(--bg)}}
.math{{display:none;margin-top:12px;padding:12px 14px;background:rgba(255,255,255,.05);border-radius:6px}}
.math.open{{display:block}}
.math code{{font:400 11px/1.7 ui-monospace,monospace;color:rgba(241,236,221,.7)}}
#stack{{background:var(--alt)}}
.sblocks{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:32px}}
.sblock{{background:#fff;border-radius:10px;padding:20px;cursor:pointer;border:1px solid rgba(215,210,192,.6);transition:box-shadow .2s}}
.sblock:hover{{box-shadow:0 4px 20px rgba(28,27,23,.08)}}
.snum{{font:900 24px/1 Lato;color:var(--olive)}}
.stitle{{font:600 14px/1.3 'Space Grotesk';color:var(--dark);margin-bottom:4px}}
.shint{{font:400 11px/1.4 'Space Grotesk';color:var(--gray)}}
.sexpand{{font:400 12px/1.6 'Space Grotesk';color:var(--gray);margin-top:12px;display:none;padding-top:12px;border-top:1px solid var(--border)}}
.sblock.open .sexpand{{display:block}}
.scode{{grid-column:1/-1;background:var(--dark);border-radius:10px;padding:20px;border:1px solid rgba(255,255,255,.06)}}
.scode-lbl{{font:600 10px/1 'Space Grotesk';letter-spacing:.1em;color:var(--olive-lt);text-transform:uppercase;margin-bottom:12px}}
.scode pre{{font:400 12px/1.7 ui-monospace,monospace;color:rgba(241,236,221,.8);white-space:pre}}
.scode .cm{{color:rgba(154,173,90,.7)}}
.sfooter{{margin-top:24px;font:400 11px/1.5 'Space Grotesk';color:var(--gray)}}
.phil-grid{{display:grid;grid-template-columns:1fr 1fr;gap:48px;margin-top:36px}}
.ph{{font:900 15px/1.4 Lato;color:var(--dark);margin-bottom:12px}}
.pb{{font:400 14px/1.7 'Space Grotesk';color:var(--gray)}}
#misses{{background:var(--alt)}}
.mgrid{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:32px}}
.mcard{{background:#fff;border-radius:10px;padding:24px;border:1px solid rgba(215,210,192,.6)}}
.mnum{{font:600 10px/1 'Space Grotesk';letter-spacing:.1em;color:var(--olive);text-transform:uppercase;margin-bottom:4px}}
.mctx{{font:400 11px/1.4 'Space Grotesk';color:var(--gray);margin-bottom:14px}}
.mmatch{{font:900 16px/1.2 Lato;color:var(--dark);margin-bottom:16px}}
.mml{{font:500 10px/1 'Space Grotesk';letter-spacing:.06em;color:var(--gray);text-transform:uppercase;margin-bottom:4px}}
.mprob{{font:900 32px/1 Lato;color:var(--dark)}}
.mpsub{{font:400 11px/1.4 'Space Grotesk';color:var(--gray);margin-bottom:12px}}
.mreality{{display:flex;gap:8px;align-items:baseline}}
.mrl{{font:500 10px/1 'Space Grotesk';color:var(--gray);text-transform:uppercase;letter-spacing:.06em}}
.mrv{{font:900 14px/1 Lato;color:var(--dark)}}
.mnote{{font:400 12px/1.6 'Space Grotesk';color:var(--gray);margin-top:12px;padding-top:12px;border-top:1px solid var(--border)}}
.hbadge{{display:inline-block;font:600 9px/1 'Space Grotesk';letter-spacing:.08em;text-transform:uppercase;padding:2px 6px;border-radius:3px;background:rgba(212,183,120,.2);color:#7a6010;margin-bottom:8px}}
.mexact{{font:400 12px/1.5 'Space Grotesk';color:var(--gray);margin-top:8px}}
.mexact strong{{color:var(--dark);font-weight:600}}
footer{{border-top:1px solid var(--border);background:var(--bg)}}
.fi{{max-width:880px;margin:0 auto;padding:40px 40px 48px;display:flex;align-items:flex-start;justify-content:space-between;gap:32px;flex-wrap:wrap}}
.fn{{font:900 16px/1 Lato;color:var(--dark);margin-bottom:6px}}
.fbio{{font:400 13px/1.5 'Space Grotesk';color:var(--gray)}}
.flinks{{display:flex;gap:16px;margin-top:10px}}
.flink{{font:500 12px 'Space Grotesk';color:var(--olive);text-decoration:none}}
.flink:hover{{text-decoration:underline}}
.fsrc{{font:400 11px/1.5 'Space Grotesk';color:var(--gray)}}
@media(max-width:768px){{
  .nav-i,.hero-i,.si,.ei{{padding-left:20px;padding-right:20px}}
  .big-num{{font-size:72px}}.total{{font-size:48px}}.slash{{font-size:32px}}
  .calib-grid,.ebody,.phil-grid,.mgrid,.sblocks{{grid-template-columns:1fr}}
  .scode{{grid-column:1}}.nav-links{{gap:16px}}.hero-right{{display:none}}
}}
</style>
</head>
<body>

<nav>
  <div class="nav-i">
    <span class="nav-brand">KO FORECAST</span>
    <div class="nav-links">
      <a href="#scoreboard">Scoreboard</a>
      <a href="#calibration">Calibration</a>
      <a href="#engine">Engine</a>
      <a href="#misses">Misses</a>
    </div>
  </div>
</nav>

<div id="hero">
  <div class="hero-dots"></div>
  <div class="hero-i">
    <div class="eyebrow">World Cup 2026 · Model Scorecard</div>
    <div class="hero-body">
      <div class="hero-left">
        <div class="score-row">
          <span class="big-num">{n_hits}</span>
          <span class="slash">/</span>
          <span class="total">{n}</span>
        </div>
        <div class="hero-sub">correct picks <strong>made before kickoff.</strong></div>
        <div class="hero-stats">
          <div>
            <div class="sv">+{rps_pct:.0f}%</div>
            <div class="sl">RPS vs baseline</div>
          </div>
          <div>
            <div class="sv">0.013</div>
            <div class="sl">ECE (backtest)</div>
          </div>
          <div>
            <div class="sv">{n}</div>
            <div class="sl">predictions graded</div>
          </div>
        </div>
        <div class="live-row">
          <div class="dot"></div>
          <span class="live-txt">{n} predictions graded · updated {updated_str}</span>
        </div>
      </div>
      <div class="hero-right">
        <div class="calib-lbl">Calibration</div>
        <svg width="120" height="120" viewBox="0 0 120 120">
          <line x1="10" y1="110" x2="110" y2="10" stroke="#d7d2c0" stroke-width="1" stroke-dasharray="3 3"/>
          <polyline points="10,107 22,96 36,84 48,74 60,62 72,52 84,41 97,29 110,14"
            fill="none" stroke="#5d6e2c" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          <circle cx="10" cy="107" r="2.5" fill="#5d6e2c"/>
          <circle cx="36" cy="84" r="2.5" fill="#5d6e2c"/>
          <circle cx="60" cy="62" r="2.5" fill="#5d6e2c"/>
          <circle cx="84" cy="41" r="2.5" fill="#5d6e2c"/>
          <circle cx="110" cy="14" r="3" fill="#5d6e2c"/>
        </svg>
        <div class="calib-sub">predicted → observed</div>
      </div>
    </div>
  </div>
</div>

<section id="scoreboard">
  <div class="si">
    <div class="sb-header">
      <div class="slabel">Live Scoreboard</div>
      <div class="tabs">
        <button class="tab active" data-filter="all">All</button>
        <button class="tab" data-filter="Group">Group stage</button>
        <button class="tab" data-filter="Knockout">Knockouts</button>
        <button class="tab" data-filter="Friendly">Friendlies</button>
      </div>
    </div>
    <table>
      <thead><tr>
        <th>Date</th><th></th><th>Match</th><th>W·D·L</th><th>Result</th><th></th><th class="r">Brier</th>
      </tr></thead>
      <tbody id="sb-tbody"></tbody>
    </table>
  </div>
</section>

<section id="calibration">
  <div class="si">
    <div class="reveal"><div class="slabel">Calibration</div></div>
    <div class="calib-grid">
      <div class="reveal">
        <div class="ece">0.013</div>
        <div class="ece-lbl">ECE — Expected Calibration Error<br>Lower is better. Perfect model = 0.</div>
        <div class="calib-cap">Circle area ∝ bucket size (n ranges 257–2,400). Backtest: 3,343 out-of-sample matches, walk-forward splits, no data leakage.</div>
      </div>
      <div class="reveal" style="position:relative">
        <svg id="calib-svg" width="100%" viewBox="0 0 300 280" style="overflow:visible">
          <text x="150" y="276" font-family="Space Grotesk" font-size="9" fill="#6f6f6f" text-anchor="middle">Predicted probability</text>
          <text x="10" y="140" font-family="Space Grotesk" font-size="9" fill="#6f6f6f" text-anchor="middle" transform="rotate(-90,10,140)">Observed frequency</text>
          <line x1="30" y1="10" x2="30" y2="250" stroke="#d7d2c0" stroke-width=".5"/>
          <line x1="30" y1="250" x2="290" y2="250" stroke="#d7d2c0" stroke-width=".5"/>
          <text x="30" y="263" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="middle">0</text>
          <text x="97" y="263" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="middle">25%</text>
          <text x="160" y="263" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="middle">50%</text>
          <text x="225" y="263" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="middle">75%</text>
          <text x="290" y="263" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="middle">100%</text>
          <text x="22" y="253" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="end">0</text>
          <text x="22" y="130" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="end">50%</text>
          <text x="22" y="15" font-family="Space Grotesk" font-size="8" fill="#6f6f6f" text-anchor="end">100%</text>
          <line x1="30" y1="250" x2="290" y2="10" stroke="#d7d2c0" stroke-width="1" stroke-dasharray="4 3"/>
          <text x="240" y="62" font-family="Space Grotesk" font-size="8" fill="#d7d2c0" transform="rotate(-38,240,62)">Perfect calibration</text>
          <polyline id="calib-line" fill="none" stroke="#5d6e2c" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          <g id="calib-circles"></g>
          <circle cx="40" cy="16" r="5" fill="rgba(93,110,44,0.25)" stroke="#5d6e2c" stroke-width="1.5"/>
          <text x="49" y="20" font-family="Space Grotesk" font-size="8" fill="#5d6e2c">This model (ECE 0.013)</text>
        </svg>
      </div>
    </div>
  </div>
</section>

<section id="engine" style="background:var(--dark);border-top:none">
  <div class="ei">
    <div class="elabel">Prediction Engine</div>
    <div class="esub">Pick any two teams. The model runs a weighted Poisson GLM — expected goals, Dixon-Coles correction, full scoreline grid.</div>
    <div class="ebody">
      <div class="eselects">
        <div><div class="sel-lbl">Home / neutral</div><select id="sel-home"></select></div>
        <div class="evs">vs</div>
        <div><div class="sel-lbl">Away</div><select id="sel-away"></select></div>
        <div style="margin-top:8px">
          <div class="sel-lbl" style="margin-bottom:6px">Venue</div>
          <label style="display:flex;align-items:center;gap:8px;cursor:pointer">
            <input type="checkbox" id="chk-home" checked style="accent-color:var(--olive-lt)">
            <span style="font:500 12px 'Space Grotesk';color:rgba(241,236,221,.7)">Home advantage (×1.27)</span>
          </label>
        </div>
      </div>
      <div>
        <div class="xg-row">
          <div><div class="xg-lbl" id="xg-hl">France</div><div class="xg-val" id="xg-hv">—</div></div>
          <div class="xg-vs">xG</div>
          <div><div class="xg-lbl" id="xg-al">Brazil</div><div class="xg-val" id="xg-av">—</div></div>
        </div>
        <div class="wprobs">
          <div class="wpb hw"><div class="wl" id="wp-hl">France</div><div class="wv" id="wp-hv">—</div></div>
          <div class="wpb dw"><div class="wl">Draw</div><div class="wv" id="wp-dv">—</div></div>
          <div class="wpb aw"><div class="wl" id="wp-al">Brazil</div><div class="wv" id="wp-av">—</div></div>
        </div>
        <div class="grid-wrap">
          <div class="ga" id="ga">Away goals →</div>
          <div class="gh">↑ Home goals</div>
          <div class="sgrid" id="sgrid"></div>
        </div>
        <button class="sm-btn" id="sm-btn">↓ Show the math</button>
        <div class="math" id="math"><code id="math-code"></code></div>
      </div>
    </div>
  </div>
</section>

<section id="stack">
  <div class="si">
    <div class="reveal" style="margin-bottom:32px">
      <div class="slabel">Under the Hood</div>
      <div class="ssub">Tap each block to understand how it works.</div>
    </div>
    <div class="sblocks">
      <div class="sblock reveal" onclick="this.classList.toggle('open')">
        <div class="snum">49k</div>
        <div class="stitle">Trained on 49,000 real matches</div>
        <div class="shint">Every international game since 1872 — click to expand</div>
        <div class="sexpand">Football is high-variance. Even a great team loses to a worse one ~30% of the time. You need thousands of games to reliably separate skill from luck.</div>
      </div>
      <div class="sblock reveal" onclick="this.classList.toggle('open')">
        <div class="stitle">Recency half-life</div>
        <div class="shint">A match from 2019 counts half as much as one from 2021. Friendlies count less.</div>
        <div class="sexpand">Half-life = 2 years, friendly weight = 0.5. Model frozen before the tournament — no changes to hyperparameters once games started.</div>
      </div>
      <div class="scode reveal">
        <div class="scode-lbl">Poisson GLM + Dixon-Coles</div>
        <pre><span class="cm">// Expected goals per team</span>
λ_home = exp(intercept + home_adv + attack[home] + defense[away])
λ_away = exp(intercept            + attack[away] + defense[home])
<span class="cm">// Dixon-Coles ρ = −0.08 corrects 0-0, 0-1, 1-0, 1-1</span>
P(i,j) = Poisson(λ_home,i) × Poisson(λ_away,j) × τ(i,j)</pre>
      </div>
      <div class="sblock reveal" onclick="this.classList.toggle('open')">
        <div class="snum">3,343</div>
        <div class="stitle">Tested on 3,343 unseen matches</div>
        <div class="shint">Walk-forward, no leakage. Frozen before kickoff.</div>
        <div class="sexpand">ECE 0.013 on 3,343 out-of-sample matches. Walk-forward splits: each prediction used only data available at that point in time. Hyperparameters locked before Jun 11.</div>
      </div>
    </div>
    <div class="sfooter">Sources: FotMob match data · The Odds API · 1872–2026 · ~49k matches total</div>
  </div>
</section>

<section id="philosophy">
  <div class="si">
    <div class="reveal slabel" style="margin-bottom:36px">Philosophy</div>
    <div class="phil-grid">
      <div class="reveal">
        <div class="ph">Calibration over calling winners.</div>
        <div class="pb">When I say 80%, it should happen 80% of the time. Brier score and RPS measure this honestly. A model that says "70% Germany" on every match would look confident but grade poorly — I care more about the scoring rule than the headline.</div>
      </div>
      <div class="reveal">
        <div class="ph">Why the misses are published.</div>
        <div class="pb">Every prediction is timestamped before kickoff and locked. The full scoreboard — hits and misses — is public because that's the only way to hold the model accountable. If I only showed the hits, it wouldn't mean anything.</div>
      </div>
    </div>
  </div>
</section>

<section id="misses">
  <div class="si">
    <div class="reveal" style="margin-bottom:36px">
      <div class="slabel">The Misses Museum</div>
      <div class="ssub">Owned, not buried.</div>
    </div>
    <div class="mgrid">
      <div class="mcard reveal">
        <div class="mnum">Miss №1</div>
        <div class="mctx">friendly · day one</div>
        <div class="mmatch">France 1–2 Ivory Coast</div>
        <div class="mml">Model said</div>
        <div class="mprob">71%</div>
        <div class="mpsub">France win</div>
        <div class="mreality"><span class="mrl">Reality</span><span class="mrv">1–2 Ivory Coast</span></div>
        <div class="mnote">Tournament opener for the model, and it got humbled. A noisy warm-up friendly, but a miss is a miss and it goes on the board.</div>
      </div>
      <div class="mcard reveal">
        <div class="mnum">Miss №2</div>
        <div class="mctx">friendly</div>
        <div class="mmatch">Spain 1–1 Iraq</div>
        <div class="mml">Model said</div>
        <div class="mprob">92%</div>
        <div class="mpsub">Spain win</div>
        <div class="mreality"><span class="mrl">Reality</span><span class="mrv">1–1 Draw</span></div>
        <div class="mnote">The other day-one miss. Both early favourites failed; the back-test said this was noise, not a broken model, and it was right once the real games started.</div>
      </div>
      <div class="mcard reveal">
        <div class="mnum">Miss №3</div>
        <div class="mctx">group stage · qualification</div>
        <div class="mmatch">Uruguay &amp; South Korea — out</div>
        <div class="mml">Model said</div>
        <div class="mprob">90–95%</div>
        <div class="mpsub">to qualify</div>
        <div class="mreality"><span class="mrl">Reality</span><span class="mrv">Out. Cape Verde through.</span></div>
        <div class="mnote">The model's two most confident qualifiers both went out. Cape Verde, rated 30%, went through above two-time champions Uruguay. Football.</div>
      </div>
      <div class="mcard reveal">
        <div class="hbadge">Half-miss</div>
        <div class="mctx">round of 32</div>
        <div class="mmatch">South Africa 0–1 Canada</div>
        <div class="mexact"><strong>0–1 ✓ Exact scoreline</strong> but scorer pick <s>J. David</s> — Eustáquio scored.</div>
        <div class="mnote">Called the 0-1 to the goal and Canada at 73%, but the player-to-watch (Jonathan David) didn't score. Eustáquio nicked it in stoppage time. Right result, wrong man.</div>
      </div>
    </div>
  </div>
</section>

<footer>
  <div class="fi">
    <div>
      <div class="fn">Keshav Ojha</div>
      <div class="fbio">Building in public · open to roles in forecasting and prediction markets.</div>
      <div class="flinks">
        <a href="https://twitter.com/11_ojha" class="flink">@11_ojha</a>
        <a href="https://twitter.com/keshav0jha" class="flink">@keshav0jha</a>
        <a href="https://github.com/keshavojha" class="flink">GitHub</a>
      </div>
    </div>
    <div class="fsrc">
      Poisson GLM · Dixon-Coles ρ=−0.08 · ECE 0.013<br>
      Walk-forward backtest · 3,343 out-of-sample matches<br>
      Predictions locked before every kickoff
    </div>
  </div>
</footer>

<script>
const MATCHES = {json.dumps(all_matches, ensure_ascii=False)};
const CALIB   = {json.dumps(CALIB_POINTS)};
const MODEL   = {MODEL_JSON};
const RHO = -0.08, MAXG = 7;

// ── Scoreboard ──
const tbody = document.getElementById('sb-tbody');
function renderTable(f) {{
  const rows = f==='all' ? MATCHES : MATCHES.filter(m => m.skey===f);
  tbody.innerHTML = rows.map(m => `
    <tr class="row" data-skey="${{m.skey}}">
      <td class="tdate">${{m.date}}</td>
      <td class="tstage">${{m.stage}}</td>
      <td class="tteams">${{m.home}} <span class="tvs">vs</span> ${{m.away}}</td>
      <td class="twdl">${{m.wdl}}</td>
      <td class="tscore">${{m.score}}</td>
      <td>${{m.result==='—'?'<span class="badge pending">TBD</span>':
        `<span class="badge ${{m.result.toLowerCase()}}">${{m.result}}</span>`}}</td>
      <td class="tbrier">${{m.brier!==null?m.brier.toFixed(2):'—'}}</td>
    </tr>`).join('');
}}
renderTable('all');
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => {{
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  t.classList.add('active');
  renderTable(t.dataset.filter);
}}));

// ── Calibration chart ──
(function() {{
  const cx=p=>30+(p/100)*260, cy=p=>250-(p/100)*240;
  const ns = CALIB.map(d=>d.n), mn=Math.min(...ns), mx=Math.max(...ns);
  document.getElementById('calib-line').setAttribute('points',
    CALIB.map(d=>`${{cx(d.pred).toFixed(1)}},${{cy(d.obs).toFixed(1)}}`).join(' '));
  document.getElementById('calib-circles').innerHTML = CALIB.map(d=>
    `<circle cx="${{cx(d.pred).toFixed(1)}}" cy="${{cy(d.obs).toFixed(1)}}"
     r="${{(4+(d.n-mn)/(mx-mn)*8).toFixed(1)}}"
     fill="rgba(93,110,44,0.25)" stroke="#5d6e2c" stroke-width="1.5"
     title="${{d.pred}}% predicted, ${{d.obs}}% observed (n=${{d.n}})"/>`
  ).join('');
}})();

// ── Prediction engine ──
function poissonPMF(lam, k) {{
  let lp = -lam + k*Math.log(lam), lf=0;
  for(let i=2;i<=k;i++) lf+=Math.log(i);
  return Math.exp(lp-lf);
}}
function dcTau(i,j,lh,la,r) {{
  if(i===0&&j===0) return 1-lh*la*r;
  if(i===1&&j===0) return 1+la*r;
  if(i===0&&j===1) return 1+lh*r;
  if(i===1&&j===1) return 1-r;
  return 1;
}}
function compute(hT,aT,isHome) {{
  const ht=MODEL.teams[hT], at=MODEL.teams[aT];
  if(!ht||!at) return null;
  const lh=Math.exp(MODEL.intercept+(isHome?MODEL.home_adv:0)+ht[0]+at[1]);
  const la=Math.exp(MODEL.intercept+at[0]+ht[1]);
  const g=[]; let tp=0;
  for(let i=0;i<MAXG;i++) {{ g[i]=[];
    for(let j=0;j<MAXG;j++) {{ const p=poissonPMF(lh,i)*poissonPMF(la,j)*dcTau(i,j,lh,la,RHO); g[i][j]=p; tp+=p; }}
  }}
  let pw=0,pd=0,pl=0;
  for(let i=0;i<MAXG;i++) for(let j=0;j<MAXG;j++) {{
    g[i][j]/=tp;
    if(i>j)pw+=g[i][j]; else if(i===j)pd+=g[i][j]; else pl+=g[i][j];
  }}
  return {{g,lh,la,pw,pd,pl}};
}}
function cellColor(i,j,p,mx) {{
  const a=Math.min(0.9,p/mx*1.1).toFixed(3);
  if(i>j) return `rgba(154,173,90,${{a}})`;
  if(i===j) return `rgba(212,183,120,${{a}})`;
  return `rgba(224,122,112,${{a}})`;
}}
function renderEngine(hT,aT,isHome) {{
  const r=compute(hT,aT,isHome); if(!r) return;
  const {{g,lh,la,pw,pd,pl}}=r;
  document.getElementById('xg-hl').textContent=hT;
  document.getElementById('xg-al').textContent=aT;
  document.getElementById('xg-hv').textContent=lh.toFixed(2);
  document.getElementById('xg-av').textContent=la.toFixed(2);
  document.getElementById('wp-hl').textContent=hT;
  document.getElementById('wp-al').textContent=aT;
  document.getElementById('wp-hv').textContent=Math.round(pw*100)+'%';
  document.getElementById('wp-dv').textContent=Math.round(pd*100)+'%';
  document.getElementById('wp-av').textContent=Math.round(pl*100)+'%';
  document.getElementById('ga').textContent=aT+' goals →';
  const mx=Math.max(...g.flat());
  let html='<div class="gh"></div>';
  for(let j=0;j<MAXG;j++) html+=`<div class="gh" style="font:600 10px/1 Lato;color:rgba(241,236,221,.4)">${{j}}</div>`;
  for(let i=0;i<MAXG;i++) {{
    html+=`<div class="gl">${{i}}</div>`;
    for(let j=0;j<MAXG;j++) {{
      const p=g[i][j], pct=(p*100).toFixed(1);
      const col=cellColor(i,j,p,mx);
      const cls=i===j?' gd':'';
      const txt=p>0.04?pct+'%':'';
      html+=`<div class="gc${{cls}}" style="background:${{col}};animation-delay:${{(i*MAXG+j)*22}}ms" title="${{i}}–${{j}}: ${{pct}}%">${{txt}}</div>`;
    }}
  }}
  document.getElementById('sgrid').innerHTML=html;
  document.getElementById('math-code').innerHTML=
    `<span style="color:rgba(154,173,90,.7)">// λ_home = exp(intercept + home_adv + attack[${{hT}}] + defense[${{aT}}])</span>\\n`+
    `λ_home = exp(${{MODEL.intercept}} + ${{isHome?MODEL.home_adv.toFixed(4):'0'}} + ${{ht[0].toFixed(4)}} + ${{at[1].toFixed(4)}}) = <b>${{lh.toFixed(3)}}</b>\\n`+
    `<span style="color:rgba(154,173,90,.7)">// λ_away = exp(intercept + attack[${{aT}}] + defense[${{hT}}])</span>\\n`+
    `λ_away = exp(${{MODEL.intercept}} + ${{at[0].toFixed(4)}} + ${{ht[1].toFixed(4)}}) = <b>${{la.toFixed(3)}}</b>\\n`+
    `<span style="color:rgba(154,173,90,.7)">// Win ${{Math.round(pw*100)}}%  Draw ${{Math.round(pd*100)}}%  ${{aT}} ${{Math.round(pl*100)}}%</span>`;
}}
const tnames=Object.keys(MODEL.teams).sort();
const sh=document.getElementById('sel-home'), sa=document.getElementById('sel-away');
tnames.forEach(t=>{{
  sh.innerHTML+=`<option value="${{t}}"${{t==='France'?' selected':''}}>${{t}}</option>`;
  sa.innerHTML+=`<option value="${{t}}"${{t==='Brazil'?' selected':''}}>${{t}}</option>`;
}});
function upd(){{renderEngine(sh.value,sa.value,document.getElementById('chk-home').checked);}}
sh.addEventListener('change',upd); sa.addEventListener('change',upd);
document.getElementById('chk-home').addEventListener('change',upd);
upd();
document.getElementById('sm-btn').addEventListener('click',function(){{
  const d=document.getElementById('math'); d.classList.toggle('open');
  this.textContent=d.classList.contains('open')?'↑ Hide the math':'↓ Show the math';
}});

// ── Scroll reveal ──
</script>
</body>
</html>"""

OUT.write_text(html, encoding="utf-8")
print(f"Built: {OUT}")
print(f"  Graded: {n} | Hits: {n_hits} ({n_hits/n*100:.1f}%) | RPS +{rps_pct:.1f}%")
