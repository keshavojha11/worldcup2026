"""
sf_02_board_card.py — render a shareable image of the v0 Sport.fun board.
Reads sf_player_board.csv + sf_team_board.csv, writes sf_board_card.png.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
pb = pd.read_csv(os.path.join(HERE, "sf_player_board.csv"))
tb = pd.read_csv(os.path.join(HERE, "sf_team_board.csv"))

INK, ACC, ACC2, MUT = "#10243e", "#1f7a5a", "#2d6cdf", "#6b7a8d"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#d7dee6"})

fig = plt.figure(figsize=(15.5, 9.2), dpi=120)
fig.patch.set_facecolor("white")
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], left=0.175, right=0.975,
                      top=0.80, bottom=0.085, wspace=0.46)

# ---- left: top attackers by tournament goal points --------------------------
p = pb.sort_values("tourn_goal_pts", ascending=False).head(14).iloc[::-1]
labels = [f"{r.scorer}  ·  {r.team}" for r in p.itertuples()]
ax1 = fig.add_subplot(gs[0, 0]); ax1.set_facecolor("white")
ax1.barh(labels, p["tourn_goal_pts"], color=ACC, height=0.74)
for y, v in enumerate(p["tourn_goal_pts"]):
    ax1.text(v + 2, y, f"{v:.0f}", va="center", ha="left", fontsize=10, color=INK)
ax1.set_title("Top attackers  ·  expected tournament goal points",
              loc="left", fontsize=13.5, color=INK, fontweight="bold", pad=10)
ax1.set_xlabel("goal share × team xG × survival depth  →  points", fontsize=9.5, color=MUT)
ax1.tick_params(labelsize=10.2, length=0); ax1.set_xlim(0, p["tourn_goal_pts"].max() * 1.16)
for s in ("top", "right", "left"): ax1.spines[s].set_visible(False)
ax1.spines["bottom"].set_color("#d7dee6")

# ---- right: best defensive sides by clean-sheet value -----------------------
t = tb.sort_values("cs_pts_DEF", ascending=False).head(10).iloc[::-1]
ax2 = fig.add_subplot(gs[0, 1]); ax2.set_facecolor("white")
ax2.barh(t["team"], t["cs_pts_DEF"], color=ACC2, height=0.72)
for y, v in enumerate(t["cs_pts_DEF"]):
    ax2.text(v + 1.2, y, f"{v:.0f}", va="center", ha="left", fontsize=10, color=INK)
ax2.set_title("Best defences  ·  clean-sheet points (DEF)",
              loc="left", fontsize=13.5, color=INK, fontweight="bold", pad=10)
ax2.set_xlabel("exp(−expected goals against) across the bracket", fontsize=9.5, color=MUT)
ax2.tick_params(labelsize=10.5, length=0); ax2.set_xlim(0, t["cs_pts_DEF"].max() * 1.17)
for s in ("top", "right", "left"): ax2.spines[s].set_visible(False)
ax2.spines["bottom"].set_color("#d7dee6")

# ---- headers ----------------------------------------------------------------
fig.text(0.05, 0.945, "Sport.fun · World Cup 2026 — model expected-points board",
         fontsize=20, color=INK, fontweight="bold")
fig.text(0.05, 0.895,
         "A frozen Poisson goals model, repurposed for fantasy. Clean sheet = exp(−xGA); "
         "win bonus = win/draw probability.",
         fontsize=12, color=MUT)
fig.text(0.05, 0.862, "v0 · team-strength layer only (player minutes, assists & "
         "defensive volume come next)", fontsize=10.5, color=ACC, style="italic")
fig.text(0.975, 0.022, "built in public · predictions before kickoff · calibration over hype",
         fontsize=9.5, color=MUT, ha="right")

out = os.path.join(HERE, "sf_board_card.png")
fig.savefig(out, facecolor="white"); print("wrote", out)
