import pandas as pd

results = pd.read_csv("results.csv", parse_dates=["date"])
ranks   = pd.read_csv("fifaRank.csv", sep="\t", usecols=["Rank", "Country", "Points"]).dropna(subset=["Rank", "Country"])
ranks["Rank"] = ranks["Rank"].astype(int)

print("=== RESULTS ===")
print("shape:", results.shape)
print("columns:", list(results.columns))
print("date range:", results["date"].min().date(), "→", results["date"].max().date())
print("\nlast 8 matches:")
print(results.tail(8).to_string(index=False))
print("\ntournament types (top 10):")
print(results["tournament"].value_counts().head(10))

print("\n=== FIFA RANKINGS ===")
print("shape:", ranks.shape)
print("columns:", list(ranks.columns))
print(ranks.head(5).to_string(index=False))