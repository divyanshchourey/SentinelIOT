from pathlib import Path
import pandas as pd

DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "dataset/raw/CICIoT2023"
)

files = sorted(DATA_DIR.rglob("*.csv"))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}"
    )

print("=" * 60)
print("SENTINELOT - DATASET INSPECTION")
print("=" * 60)

print("Total CSV files:", len(files))

reference_columns = None
total_size = 0

for file in files:
    size = file.stat().st_size
    total_size += size

    print("\nFolder:", file.parent.name)
    print("File:", file.name)
    print(f"Size: {size / 1024**2:.2f} MB")

    try:
        df = pd.read_csv(file, nrows=1000)

        columns = df.columns.tolist()

        if reference_columns is None:
            reference_columns = columns

        print("Columns:", len(columns))
        print("Schema matches:",
              columns == reference_columns)

        print("Label present:", "label" in columns)

        print("Missing values in sample:",
              df.isna().sum().sum())

        if "Number" in df.columns:
            print("Packet window distribution:")
            print(df["Number"].value_counts().head())

    except Exception as e:
        print("ERROR:", e)

print("\n" + "=" * 60)
print(f"Total dataset size: {total_size / 1024**3:.2f} GB")
print("Inspection completed.")