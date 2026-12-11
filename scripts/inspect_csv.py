import pandas as pd

df = pd.read_csv("data/postings.csv", nrows=2000, on_bad_lines="skip")
print("Rows loaded:", len(df))
print()
print("COLUMNS:")
for col in df.columns:
    sample = str(df[col].dropna().iloc[0])[:70] if df[col].notna().any() else "(empty)"
    print(f" - {col} | {df[col].notna().mean():.0%} filled | e.g. {sample}")
