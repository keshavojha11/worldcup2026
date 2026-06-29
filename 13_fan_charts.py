"""
13_fan_charts.py — two explainer visuals about Monte Carlo, for public content.

CHART 1  mc_stock_demo.png   — the generic intuition: one stock, 300 simulated
                               futures (geometric Brownian motion spaghetti).
CHART 2  mc_title_race.png   — OUR engine: the running title-probability estimate
                               for the top 6 contenders as simulations pile up.
                               Wobbles wildly at the left, converges flat at the
                               right — that convergence is *why 10,000 sims*.

Visualization only. The frozen model is untouched; Chart 2 imports the simulation
machinery from 11_simulate.py (run_tournament) rather than copy-pasting it.

System python3 (3.9) + matplotlib. Both PNGs are 1600x900 at 150 dpi, dark theme
matching predictions_viz.html.
"""
import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 11_simulate.py starts with a digit, so it can't be imported with a plain
# `import` statement — load it by file path instead. We REUSE its run_tournament
# (no copy-paste); the frozen model and its logic are untouched.
_spec = importlib.util.spec_from_file_location("sim11", "11_simulate.py")
_sim11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sim11)
run_tournament = _sim11.run_tournament

# ---- theme (from predictions_viz.html) --------------------------------------
BG = "#07090f"
GREEN = "#00e676"
TEXT = "#e8eaf0"
DIM = "#8090a8"
SEED = 20260611
WATERMARK = "@11_ojha · model frozen Jun 8"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": DIM, "ytick.color": DIM,
    "axes.edgecolor": "#2a3142", "font.family": "DejaVu Sans",
})
FIGSIZE = (1600 / 150, 900 / 150)        # -> exactly 1600x900 at 150 dpi


def style(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0, labelsize=13)


def watermark(fig):
    fig.text(0.99, 0.015, WATERMARK, ha="right", va="bottom", fontsize=10,
             color=DIM, alpha=0.9)
    fig.text(0.01, 0.015, f"seed = {SEED}", ha="left", va="bottom", fontsize=10,
             color=DIM, alpha=0.7)


# ============================================================================
# CHART 1 — geometric Brownian motion spaghetti
# ============================================================================
def chart_stock():
    rng = np.random.default_rng(SEED)
    S0, mu, sigma = 100.0, 0.08, 0.30
    n_paths, n_steps = 300, 252               # 1 trading year, daily steps
    dt = 1.0 / n_steps

    # GBM: S_{t+1} = S_t * exp((mu - sigma^2/2)dt + sigma*sqrt(dt)*Z)
    Z = rng.standard_normal((n_paths, n_steps))
    incr = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
    logpaths = np.cumsum(incr, axis=1)
    paths = S0 * np.exp(logpaths)
    paths = np.hstack([np.full((n_paths, 1), S0), paths])   # prepend start
    x = np.arange(n_steps + 1)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=150)
    colors = plt.cm.turbo(np.linspace(0.05, 0.95, n_paths))
    for i in range(n_paths):
        ax.plot(x, paths[i], color=colors[i], alpha=0.35, linewidth=0.7, zorder=2)

    p10 = np.percentile(paths, 10, axis=0)
    p90 = np.percentile(paths, 90, axis=0)
    median = np.median(paths, axis=0)
    ax.fill_between(x, p10, p90, color=GREEN, alpha=0.12, zorder=3,
                    label="10th–90th percentile")
    ax.plot(x, median, color="white", linewidth=3.0, zorder=4, label="median path")

    ax.set_title("1 stock, 300 simulated futures", fontsize=24, fontweight="bold",
                 color=TEXT, loc="left", pad=16)
    ax.text(0, 1.015, "geometric Brownian motion · start $100 · 8% drift · 30% volatility · 1 year",
            transform=ax.transAxes, fontsize=13, color=DIM)
    ax.set_xlabel("trading days", fontsize=15)
    ax.set_ylabel("price ($)", fontsize=15)
    ax.set_xlim(0, n_steps)
    style(ax)
    leg = ax.legend(loc="upper left", fontsize=13, frameon=False)
    for txt in leg.get_texts():
        txt.set_color(TEXT)
    watermark(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig("mc_stock_demo.png")
    plt.close(fig)
    print("saved mc_stock_demo.png")


# ============================================================================
# CHART 2 — running title-probability estimate from OUR engine
# ============================================================================
def chart_title_race():
    # reuse the exact simulation machinery; collect each sim's champion
    _, _, champions = run_tournament(n_sims=10_000, seed=SEED, write_csv=False,
                                     verbose=False, collect_champions=True)
    champions = np.array(champions)
    n = len(champions)
    x = np.arange(1, n + 1)

    teams = ["Spain", "Argentina", "England", "Brazil", "France", "Portugal"]
    palette = [GREEN, "#82b1ff", "#ffd740", "#ff8a65", "#69f0ae", "#ce93d8"]

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=150)
    finals = {}
    curves = {}
    for team, col in zip(teams, palette):
        running = np.cumsum(champions == team) / x      # running estimate
        ax.plot(x, running * 100, color=col, linewidth=2.0, zorder=3)
        finals[team] = running[-1] * 100
        curves[team] = col

    ax.set_xscale("log")
    ax.set_xlim(1, n)
    ax.set_ylim(0, max(finals.values()) * 1.9)

    # place right-edge labels, nudging apart any that would collide
    order = sorted(finals, key=finals.get, reverse=True)
    span = ax.get_ylim()[1]
    min_gap = span * 0.05
    label_y = {}
    prev = None
    for team in order:                                  # top-to-bottom
        y = finals[team]
        if prev is not None and prev - y < min_gap:
            y = prev - min_gap
        label_y[team] = y
        prev = y
    for team in order:
        ax.annotate(f"{team}  {finals[team]:.1f}%",
                    xy=(n, label_y[team]), xytext=(10, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=13, fontweight="bold", color=curves[team],
                    annotation_clip=False)
    ax.set_title("Why 10,000 simulations, not 100", fontsize=24, fontweight="bold",
                 color=TEXT, loc="left", pad=16)
    ax.text(0, 1.015, "running estimate of each contender's World Cup title probability as sims accumulate",
            transform=ax.transAxes, fontsize=13, color=DIM)
    ax.set_xlabel("number of simulated tournaments (log scale)", fontsize=15)
    ax.set_ylabel("estimated title probability (%)", fontsize=15)
    style(ax)
    ax.tick_params(labelsize=13)
    # right margin so labels fit
    fig.subplots_adjust(right=0.84)
    watermark(fig)
    fig.savefig("mc_title_race.png")
    plt.close(fig)
    print("saved mc_title_race.png")
    return finals


if __name__ == "__main__":
    chart_stock()
    finals = chart_title_race()
    print("final running estimates:", {k: round(v, 1) for k, v in finals.items()})
