import pandas as pd

df = pd.read_csv("plo_dataset.csv")
print(f"Total rows: {len(df)}")
print(f"Columns: {list(df.columns)}")
print("\n--- First row ---")
for col in df.columns:
    val = str(df.iloc[0][col])
    print(f"{col}: {val[:120]}{'...' if len(val) > 120 else ''}")
