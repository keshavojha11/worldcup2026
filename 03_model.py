"""
03_model.py — v1 Poisson goals model for World Cup 2026 predictions.

The idea
--------
v0 turned a FIFA-ranking-points gap into a win probability with hand-tuned
constants. This model instead LEARNS, from match history, how many goals each
team tends to score and concede. We assume:

    home_goals ~ Poisson(lambda_home)
    away_goals ~ Poisson(lambda_away)          (independent)

    log(lambda) = intercept
                + attack[scoring_team]          # how much a team lifts its own scoring
                + defense[conceding_team]        # how much the opponent leaks goals
                + home_field * (match is non-neutral, from scorer's home)

Fitting trick
-------------
Rather than optimise ~400 parameters by hand, we reshape every match into TWO
rows (each team's scoring perspective) and fit one Poisson GLM. The fitted
coefficients ARE the learned attack/defense strengths + home-field edge.

Weighting (answers Day 1's open question)
------------------------------------------
Not all matches are equally informative:
  * RECENCY  — a match decays with a half-life (form drifts over the years).
  * COMPETITION — friendlies are noisier (rotated squads, low intensity), so
    they get less weight than competitive games.
Both decay rates are still "magic numbers" (a smell) — flagged here as the next
thing to LEARN by optimising the Brier score, not to keep guessing.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import poisson

# ---- knobs (TODO: learn these by minimising Brier score, don't hand-tune forever) ----
TRAIN_SINCE      = "2010-01-01"   # older matches decay to ~0 weight anyway
HALF_LIFE_YEARS  = 2.0            # a match's weight halves every 2 years
FRIENDLY_WEIGHT  = 0.5            # friendlies count half as much as competitive games
MIN_MATCHES      = 30             # drop minnow teams (too few games -> separation, unreliable)
MAX_GOALS        = 10             # truncate the scoreline grid here
RHO              = -0.08          # Dixon-Coles low-score correction (LEARNED via tune_rho.py, not guessed)

# ---------------------------------------------------------------------------
# 1. Load + filter training history
# ---------------------------------------------------------------------------
df = pd.read_csv("matches_played.csv", parse_dates=["date"])
df = df[df["date"] >= TRAIN_SINCE].dropna(subset=["home_score", "away_score"]).copy()

# Drop minnow teams: too few matches makes their rate unidentifiable and triggers
# quasi-complete separation (one 0-scoring team can blow up the whole GLM intercept).
appearances = pd.concat([df["home_team"], df["away_team"]]).value_counts()
keep = set(appearances[appearances >= MIN_MATCHES].index)
df = df[df["home_team"].isin(keep) & df["away_team"].isin(keep)].copy()

ref_date = df["date"].max()                       # "now" for the recency calc
age_yrs  = (ref_date - df["date"]).dt.days / 365.25
df["w_time"] = 0.5 ** (age_yrs / HALF_LIFE_YEARS)
df["w_comp"] = np.where(df["tournament"].eq("Friendly"), FRIENDLY_WEIGHT, 1.0)
df["weight"] = df["w_time"] * df["w_comp"]

print(f"training on {len(df)} matches since {TRAIN_SINCE} "
      f"({len(keep)} teams w/ >={MIN_MATCHES} games, ref date {ref_date.date()})")

# ---------------------------------------------------------------------------
# 2. Reshape to long format: one row per (scoring) team perspective
# ---------------------------------------------------------------------------
home_rows = pd.DataFrame({
    "goals":   df["home_score"].values,
    "attack":  df["home_team"].values,
    "defense": df["away_team"].values,
    "is_home": np.where(df["neutral"].values, 0, 1),   # home edge only if not neutral
    "weight":  df["weight"].values,
})
away_rows = pd.DataFrame({
    "goals":   df["away_score"].values,
    "attack":  df["away_team"].values,
    "defense": df["home_team"].values,
    "is_home": 0,                                       # away side never gets the edge
    "weight":  df["weight"].values,
})
long = pd.concat([home_rows, away_rows], ignore_index=True)

# ---------------------------------------------------------------------------
# 3. Fit the weighted Poisson GLM
# ---------------------------------------------------------------------------
model = smf.glm(
    "goals ~ C(attack) + C(defense) + is_home",
    data=long,
    family=sm.families.Poisson(),
    freq_weights=long["weight"].values,
).fit()

TEAMS = set(long["attack"]) | set(long["defense"])
print(f"fitted {len(model.params)} params over {len(TEAMS)} teams | "
      f"home-field coef = {model.params['is_home']:+.3f} "
      f"(x{np.exp(model.params['is_home']):.2f} goals at home)")

# ---------------------------------------------------------------------------
# 4. Predict a fixture -> scoreline grid -> W/D/L + most likely score
# ---------------------------------------------------------------------------
def expected_goals(home, away, neutral):
    dh = pd.DataFrame({"attack": [home], "defense": [away], "is_home": [0 if neutral else 1]})
    da = pd.DataFrame({"attack": [away], "defense": [home], "is_home": [0]})
    return float(model.predict(dh).iloc[0]), float(model.predict(da).iloc[0])

def predict(home, away, neutral=False):
    for t in (home, away):
        if t not in TEAMS:
            raise KeyError(f"'{t}' not in training data since {TRAIN_SINCE}")
    lh, la = expected_goals(home, away, neutral)
    hp = poisson.pmf(np.arange(MAX_GOALS + 1), lh)
    ap = poisson.pmf(np.arange(MAX_GOALS + 1), la)
    grid = np.outer(hp, ap)                            # grid[i, j] = P(home i, away j)
    if RHO != 0.0:
        # Dixon-Coles tau: reweight the 4 lowest scorelines (RHO<0 -> more draws),
        # correcting the independent-Poisson under-prediction of 0-0 / 1-1.
        grid[0, 0] *= max(1.0 - lh * la * RHO, 1e-10)
        grid[0, 1] *= 1.0 + lh * RHO
        grid[1, 0] *= 1.0 + la * RHO
        grid[1, 1] *= max(1.0 - RHO, 1e-10)
    grid /= grid.sum()                                 # renormalise truncated tail
    p_home = np.tril(grid, -1).sum()                   # home_goals > away_goals
    p_away = np.triu(grid,  1).sum()                   # away_goals > home_goals
    p_draw = np.trace(grid)
    i, j = np.unravel_index(grid.argmax(), grid.shape)
    return {"p_home": p_home, "p_draw": p_draw, "p_away": p_away,
            "xg_home": lh, "xg_away": la, "ml_score": (int(i), int(j))}

# ---------------------------------------------------------------------------
# 5. Tonight's friendlies as a sanity check
# ---------------------------------------------------------------------------
demo = [
    ("France", "Ivory Coast", False),
    ("Spain",  "Iraq",        False),
]
print("\n=== v1 Poisson predictions ===")
for home, away, neutral in demo:
    r = predict(home, away, neutral)
    print(f"{home} vs {away}:  H {r['p_home']:.0%} | D {r['p_draw']:.0%} | A {r['p_away']:.0%}"
          f"   xG {r['xg_home']:.2f}-{r['xg_away']:.2f}"
          f"   most likely {r['ml_score'][0]}-{r['ml_score'][1]}")
