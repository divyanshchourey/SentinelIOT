from pathlib import Path
import pandas as pd

root = Path("ml/dataset/processed/model_ready/test")
files = sorted(root.rglob("*.parquet"))

print("=" * 65)
print("SENTINELOT TEST DATASET INSPECTION")
print("=" * 65)

print("Total Parquet files:", len(files))

sample = pd.read_parquet(files[0])

print("\nSample file:", files[0].name)
print("Shape:", sample.shape)

print("\nColumns:")
for col in sample.columns:
    print(col, ":", sample[col].dtype)

print("\nAttack distribution:")
for col in ["attack_type", "category", "label"]:
    if col in sample.columns:
        print(f"\n{col}:")
        print(sample[col].value_counts(dropna=False).head(20))

print("\nMissing values:")
print(sample.isna().sum().sort_values(ascending=False).head(15))

print("\nInfinite numeric values:")
numeric = sample.select_dtypes(include="number")
print(int((~numeric.map(lambda x: abs(x) != float("inf"))).sum().sum()))

