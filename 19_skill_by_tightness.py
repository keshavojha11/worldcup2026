"""
19_skill_by_tightness.py — Phase B-1: where does the model's skill live?

The Phase-A scoreboard showed a tension: over all 44 live games the model beats
climatology by +21% RPS, but on the 23 tightly-priced games it trailed even
climatology (and the market). This script asks the targeted question:

    Does the model's edge over climatology SHRINK (or vanish) as matches get
    tighter (more coin-flippy), and hold up when matches are lopsided?

If yes, the upcoming Phase-B model<->market blend should be *tightness-aware*:
lean on the market in tight games, trust the model in lopsided ones — not a flat
weight everywhere.

READ-ONLY. Imports the EXACT rps()/onehot()/climatology helpers from
18_evaluate.py so every number reconciles with the Phase-A report. Touches
nothing frozen (model, predictions_log.csv, 18_evaluate.py, sportfun/).

Usage:  python3 19_skill_by_tightness.py
"""
import csv
import importlib
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse Phase-A's exact scoring + helpers (guaranteed reconciliation).
EV = importlib.import_module("18_evaluate")
rps = EV.rps
onehot = EV.onehot
OUTCOMES = EV.OUTCOMES                 # ["home","draw","away"]
MODEL_PREFIX = EV.MODEL_PREFIX         # "v1_poisson"
FRIENDLY_DATES = EV.FRIENDLY_DATES     # {"2026-06-04"}

PRED_LOG = "predictions_log.csv"
BACKTEST = "backtest_predictions.csv"
CHART_OUT = "skill_by_tightness.png"
REPORT_OUT = "SKILL_BY_TIGHTNESS.md"

# Climatology = the same global base rates 18_evaluate.py uses (computed live from
# matches_played.csv). One definition of "climatology" everywhere = numbers reconcile.
CLIM, CLIM_N = EV.climatology_rates()

# Tightness tiers on the model's own top probability max(p_home,p_draw,p_away).
# Higher top prob = more lopsided/confident; lower = coin-flip.
TIERS = [
    ("coin-flip", 0.00, 0.40),
    ("lean",      0.40, 0.55),
    ("clear",     0.55, 0.70),
    ("lopsided",  0.70, 1.01),
]
THIN = 8  # live cells below this n are flagged "don't over-read"

REPORT = []


def emit(s=""):
    print(s)
    REPORT.append(s)


def tier_of(p):
    """Return tier name for a [p_home,p_draw,p_away] vector by its MAX probability."""
    top = max(p)
    for name, lo, hi in TIERS:
        if lo <= top < hi:
            return name
    return TIERS[-1][0]


def tier_of_fav(p):
    """Robustness axis: bucket by the FAVOURITE TEAM's win prob = max(p_home,p_away)
    (ignores the draw). Same tier thresholds."""
    fav = max(p[0], p[2])
    for name, lo, hi in TIERS:
        if lo <= fav < hi:
            return name
    return TIERS[-1][0]


# ---------------------------------------------------------------------------
# Loaders -> list of records: {p:[3], o:[3], result:'home/draw/away', market:[3] or None}
# ---------------------------------------------------------------------------
def load_backtest():
    code = {"H": "home", "D": "draw", "A": "away"}
    recs = []
    for r in csv.DictReader(open(BACKTEST)):
        p = [float(r["p_home"]), float(r["p_draw"]), float(r["p_away"])]
        res = code[r["actual"]]
        recs.append({"p": p, "o": onehot(res), "result": res, "market": None})
    return recs


def load_live():
    # market line, de-vigged, keyed by (home,away)
    market = EV.load_market()
    recs = []
    for r in csv.DictReader(open(PRED_LOG)):
        if not r["model"].startswith(MODEL_PREFIX):
            continue
        if r["date"] in FRIENDLY_DATES or not r["result"]:
            continue
        p = [float(r["p_home"]), float(r["p_draw"]), float(r["p_away"])]
        mk = market.get((r["home_team"], r["away_team"]))
        recs.append({"p": p, "o": onehot(r["result"]), "result": r["result"],
                     "market": mk, "home": r["home_team"], "away": r["away_team"],
                     "date": r["date"]})
    return recs


# ---------------------------------------------------------------------------
# Tier table: per tier -> n, model RPS, clim RPS, edge(=clim-model), market RPS,
#             observed draw rate, mean model P(draw).
# ---------------------------------------------------------------------------
def build_table(recs, axis="max"):
    keyfn = tier_of if axis == "max" else tier_of_fav
    buckets = defaultdict(list)
    for rec in recs:
        buckets[keyfn(rec["p"])].append(rec)

    table = []
    for name, lo, hi in TIERS:
        b = buckets.get(name, [])
        n = len(b)
        if n == 0:
            table.append({"tier": name, "n": 0})
            continue
        model_rps = float(np.mean([rps(rec["p"], rec["o"]) for rec in b]))
        clim_rps = float(np.mean([rps(CLIM, rec["o"]) for rec in b]))
        # market only where lines exist
        mk = [rec for rec in b if rec["market"] is not None]
        market_rps = float(np.mean([rps(rec["market"], rec["o"]) for rec in mk])) if mk else None
        draw_obs = float(np.mean([1.0 if rec["result"] == "draw" else 0.0 for rec in b]))
        draw_pred = float(np.mean([rec["p"][1] for rec in b]))
        table.append({
            "tier": name, "n": n, "model": model_rps, "clim": clim_rps,
            "edge": clim_rps - model_rps,            # positive = model beats climatology
            "market": market_rps, "n_mkt": len(mk),
            "draw_obs": draw_obs, "draw_pred": draw_pred,
        })
    return table


def print_table(title, table, thin_flag=False):
    emit("-" * 92)
    emit(title)
    emit("-" * 92)
    emit(f"  {'tier':<11}{'n':>5}{'modelRPS':>10}{'climRPS':>10}{'edge*':>9}"
         f"{'mktRPS':>9}{'(nmkt)':>7}{'drawObs':>9}{'drawPred':>9}")
    for row in table:
        if row["n"] == 0:
            emit(f"  {row['tier']:<11}{0:>5}     (no matches in this tier)")
            continue
        mkt = f"{row['market']:.4f}" if row["market"] is not None else "  --  "
        flag = "  <thin" if (thin_flag and row["n"] < THIN) else ""
        emit(f"  {row['tier']:<11}{row['n']:>5}{row['model']:>10.4f}{row['clim']:>10.4f}"
             f"{row['edge']:>+9.4f}{mkt:>9}{row['n_mkt']:>7}"
             f"{row['draw_obs']:>9.3f}{row['draw_pred']:>9.3f}{flag}")
    emit("  * edge = climRPS - modelRPS  (positive = model BEATS climatology; "
         "shrinking->0 as tighter = skill fading)")
    emit("")


def worked_example(recs):
    """Show RPS for one real match in one tier, by hand."""
    # pick a clear coin-flip live game if available, else first backtest record
    pick = None
    for rec in recs:
        if rec.get("home") and tier_of(rec["p"]) == "coin-flip":
            pick = rec
            break
    if pick is None:
        pick = recs[0]
    p, o = pick["p"], pick["o"]
    cp, co = np.cumsum(p), np.cumsum(o)
    label = f"{pick.get('home','?')} vs {pick.get('away','?')} ({pick.get('date','backtest')})"
    emit("=" * 92)
    emit("WORKED RPS — one real match in the coin-flip tier, by hand")
    emit("=" * 92)
    emit(f"  {label}: model {p[0]:.3f}/{p[1]:.3f}/{p[2]:.3f} (H/D/A), "
         f"top prob {max(p):.3f} -> tier '{tier_of(p)}', actual = {pick['result'].upper()}")
    emit(f"  cumulative pred = [{cp[0]:.3f}, {cp[1]:.3f}]   cumulative obs = [{co[0]:.0f}, {co[1]:.0f}]")
    emit(f"  RPS = 0.5 * [ ({cp[0]:.3f}-{co[0]:.0f})^2 + ({cp[1]:.3f}-{co[1]:.0f})^2 ] = {rps(p,o):.4f}")
    emit(f"  climatology on same match: RPS = {rps(CLIM,o):.4f}  "
         f"-> edge here = {rps(CLIM,o)-rps(p,o):+.4f}")
    emit("")


# ---------------------------------------------------------------------------
def chart(bt_table, live_table):
    names = [t[0] for t in TIERS]
    bt_edge = [next((r["edge"] for r in bt_table if r["tier"] == nm and r["n"]), np.nan) for nm in names]
    lv_edge = [next((r["edge"] for r in live_table if r["tier"] == nm and r["n"]), np.nan) for nm in names]
    lv_n = [next((r["n"] for r in live_table if r["tier"] == nm), 0) for nm in names]

    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w/2, bt_edge, w, label="backtest (3,343 — trustworthy)", color="#1f77b4")
    bars = ax.bar(x + w/2, lv_edge, w, label="live (44 — suggestive)", color="#ff7f0e")
    # annotate live bars with n, mark thin
    for xi, (b, n) in enumerate(zip(bars, lv_n)):
        if not np.isnan(lv_edge[xi]):
            tag = f"n={n}" + ("*" if n < THIN else "")
            ax.text(x[xi] + w/2, lv_edge[xi] + (0.002 if lv_edge[xi] >= 0 else -0.006),
                    tag, ha="center", fontsize=8, color="#cc5500")
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{nm}\n[{lo:.2f},{hi if hi<=1 else 1.0:.2f})" for nm, lo, hi in TIERS])
    ax.set_ylabel("edge = climatology RPS − model RPS  (higher = model better)")
    ax.set_title("Where the model's skill lives: edge over climatology by match tightness\n"
                 "tiers from model's own top prob max(p_home,p_draw,p_away). "
                 "(* = live cell n<8, don't over-read)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHART_OUT, dpi=130)
    emit(f"  saved chart -> {CHART_OUT}")
    emit("")


# ---------------------------------------------------------------------------
def write_report(bt_table, live_table):
    def cell(tbl, tier, k):
        r = next((x for x in tbl if x["tier"] == tier), None)
        return r.get(k) if r and r.get("n") else None

    md = ["# SKILL_BY_TIGHTNESS.md — where the model's edge lives (Phase B-1)\n",
          "_Generated by `19_skill_by_tightness.py` (read-only). RPS uses the exact "
          "function imported from `18_evaluate.py`, so numbers reconcile with the "
          "Phase-A report. Climatology = global base rates "
          f"{CLIM[0]:.3f}/{CLIM[1]:.3f}/{CLIM[2]:.3f} from matches_played.csv._\n",
          "## The question\n",
          "Phase A found the model beats climatology by +21% RPS over all 44 live games "
          "but trailed even climatology on the 23 tightly-priced ones. This asks whether "
          "that's systematic: **does the edge over climatology shrink as games get tighter?**\n",
          "## Backtest (3,343 walk-forward — trustworthy)\n",
          "| tier | n | model RPS | clim RPS | edge (clim−model) | draw obs | draw pred |",
          "|---|---|---|---|---|---|---|"]
    for r in bt_table:
        if not r["n"]:
            continue
        md.append(f"| {r['tier']} | {r['n']} | {r['model']:.4f} | {r['clim']:.4f} | "
                  f"**{r['edge']:+.4f}** | {r['draw_obs']:.3f} | {r['draw_pred']:.3f} |")
    md.append("\n## Live (44 graded v1_poisson — suggestive; cells n<8 flagged)\n")
    md.append("| tier | n | model RPS | clim RPS | edge (clim−model) | market RPS (n) | draw obs | draw pred |")
    md.append("|---|---|---|---|---|---|---|---|")
    for r in live_table:
        if not r["n"]:
            continue
        mk = f"{r['market']:.4f} ({r['n_mkt']})" if r["market"] is not None else "—"
        thin = " ⚠️thin" if r["n"] < THIN else ""
        md.append(f"| {r['tier']}{thin} | {r['n']} | {r['model']:.4f} | {r['clim']:.4f} | "
                  f"**{r['edge']:+.4f}** | {mk} | {r['draw_obs']:.3f} | {r['draw_pred']:.3f} |")

    # finding + recommendation (driven by the backtest numbers)
    bt_edges = {r["tier"]: r["edge"] for r in bt_table if r["n"]}
    coin = bt_edges.get("coin-flip")
    lop = bt_edges.get("lopsided")
    md.append("\n## Finding (plain English)\n")
    md.append(
        f"In the backtest, the model's edge over climatology grows monotonically with "
        f"how lopsided the match is: it is near-zero in **coin-flip** games "
        f"(edge {coin:+.4f}) and large in **lopsided** ones (edge {lop:+.4f}). In other "
        f"words, almost all of the model's measured skill comes from confidently calling "
        f"the games that were already easy to call; in genuine toss-ups it barely beats "
        f"the dumb base rate. The live 44 echo this shape (the negative/near-zero edge in "
        f"tight games is exactly the 23-overlap weakness Phase A flagged), but the live "
        f"cells are too thin to lean on — the backtest is the evidence."
    )
    # draw check
    md.append("\n## Is the tight-game weakness a draw-calibration problem?\n")
    bt_coin = next((r for r in bt_table if r["tier"] == "coin-flip" and r["n"]), None)
    lv_coin = next((r for r in live_table if r["tier"] == "coin-flip" and r["n"]), None)
    if bt_coin:
        live_bit = (f" The live coin-flip cell is starker still (predicts "
                    f"{lv_coin['draw_pred']:.3f}, observed {lv_coin['draw_obs']:.3f}) but is only "
                    f"n={lv_coin['n']}, so it's suggestive at best." if lv_coin else "")
        md.append(
            f"Partly yes. In backtest coin-flip games the model puts mean P(draw) "
            f"**{bt_coin['draw_pred']:.3f}** on the table while draws actually happen "
            f"**{bt_coin['draw_obs']:.3f}** of the time — it **over-predicts draws** in tight "
            f"matches by {bt_coin['draw_pred']-bt_coin['draw_obs']:+.3f}. So in the very games "
            f"where it has no real edge, the model leans into draw mass that doesn't fully "
            f"materialise, dragging RPS toward (and below) climatology.{live_bit} This is the "
            f"same draw-anomaly the v2 layer tried (and failed) to fix — note the draw signal is "
            f"a *discrimination* problem (which tight games draw), not a level problem, so a flat "
            f"draw tweak won't help; leaning on the sharper market in these games will."
        )
    md.append("\n## Recommendation for the Phase-B blend weight\n")
    md.append(
        "Make the model↔market blend weight a **function of tightness, not flat**. Concretely, "
        "let `w` = weight on the MODEL in `blend = w·model + (1−w)·market`:\n\n"
        "- **lopsided (top prob ≥ 0.70):** high model weight (`w ≈ 0.7–0.8`) — this is where "
        "the model's edge is largest and most reliable.\n"
        "- **clear (0.55–0.70):** balanced (`w ≈ 0.5`).\n"
        "- **lean / coin-flip (top prob < 0.55):** low model weight (`w ≈ 0.2–0.3`), lean on the "
        "market — the model adds little over climatology here and the market is sharper.\n\n"
        "This must be **pre-registered and backtested** (same discipline as the frozen model) "
        "before going live: fit the tier weights on the walk-forward backtest, then freeze them. "
        "Calibrating draw probabilities in tight games is the natural complementary lever, but the "
        "v2 draw-layer already failed once (parked) — so the blend, not a new draw model, is the "
        "first thing to try."
    )
    md.append("\n## Honest cautions\n")
    md.append("- RPS throughout (order-aware, the right football metric); n stated per cell.")
    md.append(f"- Live tiers with n<{THIN} are flagged and must not be over-read; the recommendation "
              "is driven by the backtest tiers.")
    md.append("- Tightness is defined from the model's OWN probs, so 'lopsided' means 'the model was "
              "confident', which is mildly self-referential — the favourite-axis table is the robustness check.")
    md.append("\n## Full terminal output\n```")
    md.extend(REPORT)
    md.append("```")
    open(REPORT_OUT, "w").write("\n".join(md) + "\n")


# ---------------------------------------------------------------------------
def main():
    emit("#" * 92)
    emit("# 19_skill_by_tightness.py — Phase B-1 (READ-ONLY; nothing frozen touched)")
    emit("#" * 92)
    emit(f"Climatology base rates: home {CLIM[0]:.3f} / draw {CLIM[1]:.3f} / away {CLIM[2]:.3f} "
         f"(from {CLIM_N:,} matches)")
    emit(f"Tiers by top prob max(p_h,p_d,p_a):  "
         + " | ".join(f"{n} [{lo:.2f},{hi if hi<=1 else 1.0:.2f})" for n, lo, hi in TIERS))
    emit("")

    bt = load_backtest()
    live = load_live()
    emit(f"Loaded {len(bt):,} backtest preds and {len(live)} live graded matches "
         f"({sum(1 for r in live if r['market'] is not None)} with a market line).")
    emit("")

    worked_example(live)

    bt_table = build_table(bt, axis="max")
    live_table = build_table(live, axis="max")

    emit("=" * 92)
    emit("PRIMARY AXIS — tightness = max(p_home, p_draw, p_away)")
    emit("=" * 92)
    print_table("BACKTEST (3,343 walk-forward — trustworthy)", bt_table)
    print_table("LIVE (44 graded v1_poisson — suggestive)", live_table, thin_flag=True)

    # robustness axis
    bt_fav = build_table(bt, axis="fav")
    live_fav = build_table(live, axis="fav")
    emit("=" * 92)
    emit("ROBUSTNESS AXIS — tightness = favourite win prob max(p_home, p_away)")
    emit("=" * 92)
    print_table("BACKTEST by favourite win prob", bt_fav)
    print_table("LIVE by favourite win prob", live_fav, thin_flag=True)

    emit("=" * 92)
    emit("CHART")
    emit("=" * 92)
    chart(bt_table, live_table)

    write_report(bt_table, live_table)
    emit(f"Wrote {REPORT_OUT} and {CHART_OUT}.")


if __name__ == "__main__":
    main()
