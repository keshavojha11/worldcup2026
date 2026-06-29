"""
show_model.py — a teaching peek at WHAT the model actually is.

Fits the same v1 Poisson model as 03_model.py, then prints the learned numbers
(the "model") in plain language: each team's attack/defense strength and the
shared home-field bonus. These numbers ARE the model.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

TRAIN_SINCE, HALF_LIFE, FRIENDLY_W, MIN_MATCHES = "2010-01-01", 2.0, 0.5, 30

df = pd.read_csv("matches_played.csv", parse_dates=["date"])
df = df[df["date"] >= TRAIN_SINCE].dropna(subset=["home_score", "away_score"]).copy()
apps = pd.concat([df["home_team"], df["away_team"]]).value_counts()
keep = set(apps[apps >= MIN_MATCHES].index)
df = df[df["home_team"].isin(keep) & df["away_team"].isin(keep)].copy()

ref = df["date"].max()
age = (ref - df["date"]).dt.days / 365.25
w = (0.5 ** (age / HALF_LIFE)) * np.where(df["tournament"].eq("Friendly"), FRIENDLY_W, 1.0)

home = pd.DataFrame({"goals": df["home_score"].values, "attack": df["home_team"].values,
                     "defense": df["away_team"].values,
                     "is_home": np.where(df["neutral"].values, 0, 1), "weight": w})
away = pd.DataFrame({"goals": df["away_score"].values, "attack": df["away_team"].values,
                     "defense": df["home_team"].values, "is_home": 0, "weight": w})
long = pd.concat([home, away], ignore_index=True)

m = smf.glm("goals ~ C(attack) + C(defense) + is_home", data=long,
            family=sm.families.Poisson(), freq_weights=long["weight"].values).fit()

# Pull the learned coefficients back out into per-team attack/defense strengths.
p = m.params
teams = sorted(set(long["attack"]))
ref_team = [t for t in teams if f"C(attack)[T.{t}]" not in p.index][0]  # alphabetical baseline

def attack(t):  return 0.0 if t == ref_team else p.get(f"C(attack)[T.{t}]", 0.0)
def defense(t): return 0.0 if t == ref_team else p.get(f"C(defense)[T.{t}]", 0.0)

print(f"\nThe MODEL = numbers learned from {len(df)} matches since {TRAIN_SINCE}.")
print(f"(baseline reference team = {ref_team}; strengths are relative to it)\n")
print(f"home-field bonus = +{p['is_home']:.3f}  ->  x{np.exp(p['is_home']):.2f} more goals at home\n")

show = ["France", "Spain", "Iraq", "Ivory Coast", "Brazil", "Argentina", "Germany"]
print(f"{'team':<14}{'attack':>9}{'defense':>9}   plain meaning")
print("-" * 64)
for t in show:
    if t not in teams:
        print(f"{t:<14}  (not in model)")
        continue
    a, d = attack(t), defense(t)
    # exp(attack) ~ goal-scoring multiplier vs the baseline team.
    atk_x, def_x = np.exp(a), np.exp(d)
    note = []
    note.append("scores a lot" if atk_x > 1.3 else "scores few" if atk_x < 0.9 else "average attack")
    note.append("leaks few" if def_x < 0.9 else "leaks a lot" if def_x > 1.3 else "average defense")
    print(f"{t:<14}{a:>+9.2f}{d:>+9.2f}   {', '.join(note)}")

print("\nReading it: higher attack = scores more; LOWER defense = concedes fewer.")
