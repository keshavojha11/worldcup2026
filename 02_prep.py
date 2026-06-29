import pandas as pd

df = pd.read_csv("results.csv", parse_dates=["date"])

# Split: played matches have scores, future fixtures are NaN
played   = df[df["home_score"].notna()].copy()
upcoming = df[df["home_score"].isna()].copy()

print("played:", played.shape[0], "| last played:", played["date"].max().date())
print("upcoming fixtures:", upcoming.shape[0],
      "| range:", upcoming["date"].min().date(), "→", upcoming["date"].max().date())

# This week's friendlies (the beta-test window)
mask = (upcoming["date"] >= "2026-06-04") & (upcoming["date"] <= "2026-06-10")
print("\n=== FRIENDLIES / FIXTURES Jun 4–10 ===")
print(upcoming[mask][["date","home_team","away_team","tournament","neutral"]].to_string(index=False))

# Save clean files for the rest of the project
played.to_csv("matches_played.csv", index=False)
upcoming.to_csv("fixtures_upcoming.csv", index=False)
print("\nsaved matches_played.csv and fixtures_upcoming.csv")