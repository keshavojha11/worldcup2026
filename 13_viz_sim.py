"""
13_viz_sim.py — turn sim_results.csv into a publication-quality figure.

Two panels:
  (top)    Title-odds bar chart, top 16 teams — the headline number.
  (bottom) "Road to the final" heatmap: each top team's probability of REACHING
           each round (R16 -> QF -> SF -> Final -> Title). Reads left-to-right as
           a survival funnel; colour + % in every cell.

Output: wc2026_title_odds.png (dark football theme, 200 dpi — drop straight into
a report or a thread). Pure matplotlib, no extra deps.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

# ---- palette (matches the project's dark football aesthetic) ----------------
BG = "#0d1117"
PANEL = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
PITCH = "#2ea043"          # pitch green
GOLD = "#d4a017"           # trophy gold
GRID = "#21262d"

N_BARS = 16                # teams in the title-odds bar chart
N_HEAT = 12                # teams in the heatmap

df = pd.read_csv("sim_results.csv").sort_values("p_title", ascending=False).reset_index(drop=True)
SIMS, SEED = 10_000, 20260611

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": TEXT,
    "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
})

fig = plt.figure(figsize=(12.5, 12), dpi=200)
gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.22,
                      left=0.16, right=0.96, top=0.88, bottom=0.07)

# ============================================================================
# Panel 1 — title odds bar chart
# ============================================================================
ax1 = fig.add_subplot(gs[0])
top = df.head(N_BARS).iloc[::-1]                  # ascending so biggest is on top
y = np.arange(len(top))
vals = top["p_title"].values * 100

# gradient green->gold by magnitude
cmap = LinearSegmentedColormap.from_list("pg", [PITCH, GOLD])
norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
colors = [cmap(v) for v in norm]

ax1.barh(y, vals, color=colors, edgecolor="none", height=0.72, zorder=3)
ax1.set_yticks(y)
ax1.set_yticklabels(top["team"], fontsize=11)
for yi, v in zip(y, vals):
    ax1.text(v + 0.25, yi, f"{v:.1f}%", va="center", ha="left",
             fontsize=10, fontweight="bold", color=TEXT, zorder=4)
ax1.set_xlim(0, vals.max() * 1.18)
ax1.set_xlabel("Probability of winning the World Cup (%)", fontsize=11, color=MUTED)
ax1.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
ax1.set_axisbelow(True)
for spine in ["top", "right", "left"]:
    ax1.spines[spine].set_visible(False)
ax1.tick_params(length=0)
ax1.set_title("Who wins it?  —  title probability", fontsize=13,
              fontweight="bold", color=TEXT, loc="left", pad=10)

# ============================================================================
# Panel 2 — road-to-the-final heatmap
# ============================================================================
ax2 = fig.add_subplot(gs[1])
rounds = [("p_r16", "Round of 16"), ("p_qf", "Quarter-final"),
          ("p_sf", "Semi-final"), ("p_final", "Final"), ("p_title", "Champion")]
heat = df.head(N_HEAT)
M = heat[[r[0] for r in rounds]].values * 100

im = ax2.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=M.max())
ax2.set_xticks(range(len(rounds)))
ax2.set_xticklabels([r[1] for r in rounds], fontsize=10)
ax2.set_yticks(range(len(heat)))
ax2.set_yticklabels(heat["team"], fontsize=10.5)
ax2.tick_params(length=0)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax2.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                 color="#0d1117" if v > M.max() * 0.55 else TEXT,
                 fontweight="bold")
ax2.set_xticks(np.arange(-.5, len(rounds), 1), minor=True)
ax2.set_yticks(np.arange(-.5, len(heat), 1), minor=True)
ax2.grid(which="minor", color=BG, linewidth=2)
ax2.tick_params(which="minor", length=0)
for spine in ax2.spines.values():
    spine.set_visible(False)
ax2.set_title("Road to the final  —  probability of reaching each round",
              fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=10)

# ============================================================================
# titles + footer
# ============================================================================
fig.text(0.16, 0.945, "FIFA WORLD CUP 2026", fontsize=22, fontweight="bold",
         color=TEXT, ha="left")
fig.text(0.16, 0.915, "Model-driven tournament forecast", fontsize=13,
         color=PITCH, ha="left", fontweight="bold")
fig.text(0.96, 0.945, f"{SIMS:,} Monte Carlo simulations", fontsize=10,
         color=MUTED, ha="right")
fig.text(0.96, 0.927, "frozen v1_poisson  ·  Dixon-Coles  ·  pre-kickoff",
         fontsize=9, color=MUTED, ha="right")
fig.text(0.16, 0.025,
         "Weighted Poisson goals model (recency half-life 2y, learned home edge ×1.27, "
         f"Dixon-Coles ρ=−0.08).  Seed {SEED}.  Probabilities, not predictions — "
         "calibration over calling winners.",
         fontsize=8, color=MUTED, ha="left")

fig.savefig("wc2026_title_odds.png")
print("saved wc2026_title_odds.png")
