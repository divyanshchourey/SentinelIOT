from pathlib import Path
import pandas as pd
import json

ROOT = Path("ml/dataset/processed/model_ready/test")

files = sorted(ROOT.rglob("*.parquet"))

results = []
total_rows = 0
invalid_files = []

for index, file in enumerate(files, 1):

    try:
        df = pd.read_parquet(file)

        total_rows += len(df)

        results.append({
            "file": file.name,
            "rows": len(df),
            "category": (
                df["category"].value_counts().to_dict()
                if "category" in df else {}
            ),
            "attack_type": (
                df["attack_type"].value_counts().to_dict()
                if "attack_type" in df else {}
            ),
            "labels": (
                df["label"].value_counts().to_dict()
                if "label" in df else {}
            ),
            "missing_values": int(df.isna().sum().sum()),
            "infinite_values": int(
                df.select_dtypes(include="number")
                .isin([float("inf"), float("-inf")])
                .sum().sum()
            )
        })

    except Exception as error:
        invalid_files.append({
            "file": file.name,
            "error": str(error)
        })

    if index % 20 == 0:
        print(f"Inspected {index}/{len(files)} files")

summary = {
    "total_files": len(files),
    "total_rows": total_rows,
    "valid_files": len(results),
    "invalid_files": invalid_files,
    "file_details": results
}

output = Path("lab/performance/reports")
output.mkdir(parents=True, exist_ok=True)

with open(output / "test_dataset_inventory.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========================================")
print("TEST DATASET INVENTORY")
print("========================================")

print("Total files:", len(files))
print("Valid files:", len(results))
print("Invalid files:", len(invalid_files))
print("Total rows:", total_rows)

print("\nATTACK DISTRIBUTION")

for field in ["category", "attack_type", "labels"]:
    distribution = {}

    for item in results:
        for key, value in item[field].items():
            distribution[str(key)] = (
                distribution.get(str(key), 0) + value
            )

    print(f"\n{field}:")
    for key, value in sorted(distribution.items()):
        print(f"{key}: {value:,}")

print("\nInventory saved successfully.")