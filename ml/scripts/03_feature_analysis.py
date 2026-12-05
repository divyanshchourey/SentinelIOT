
from pathlib import Path
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset/processed/cleaned"
REPORT_DIR = BASE_DIR / "reports/feature_analysis"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLES_PER_CATEGORY = 20000

# Load original feature names
with open(
    BASE_DIR / "artifacts/raw_feature_schema.json"
) as f:
    FEATURES = json.load(f)

categories = sorted(
    p for p in DATA_DIR.iterdir() if p.is_dir()
)

samples = []

print("=" * 60)
print("SENTINELOT - FEATURE ANALYSIS")
print("=" * 60)

# Sample each category without loading entire dataset
for category in categories:

    files = sorted(category.glob("*.parquet"))

    if not files:
        continue

    rows_per_file = max(
        1,
        int(np.ceil(SAMPLES_PER_CATEGORY / len(files)))
    )

    category_samples = []

    for file in tqdm(files, desc=category.name):

        df = pd.read_parquet(
            file,
            columns=FEATURES + [
                "label",
                "category",
                "attack_type",
                "source_file"
            ]
        )

        sample = df.sample(
            n=min(rows_per_file, len(df)),
            random_state=RANDOM_STATE
        )

        category_samples.append(sample)

    category_df = pd.concat(
        category_samples,
        ignore_index=True
    )

    if len(category_df) > SAMPLES_PER_CATEGORY:
        category_df = category_df.sample(
            n=SAMPLES_PER_CATEGORY,
            random_state=RANDOM_STATE
        )

    samples.append(category_df)

    print(
        f"{category.name}: "
        f"{len(category_df):,} sampled rows"
    )

if not samples:
    raise RuntimeError("No processed samples found")

df = pd.concat(samples, ignore_index=True)

print("\nTotal sampled rows:", len(df))

# ==========================================
# FEATURE STATISTICS
# ==========================================

statistics = df[FEATURES].describe().T

statistics["unique_values"] = (
    df[FEATURES].nunique()
)

statistics["zero_percentage"] = (
    df[FEATURES].eq(0).mean() * 100
)

statistics["missing_values"] = (
    df[FEATURES].isna().sum()
)

statistics.to_csv(
    REPORT_DIR / "feature_statistics.csv"
)

# ==========================================
# CONSTANT FEATURES
# ==========================================

constant_features = [
    col for col in FEATURES
    if df[col].nunique() <= 1
]

print("\nConstant features in sample:")
print(constant_features)

# ==========================================
# CORRELATION ANALYSIS
# ==========================================

correlation = df[FEATURES].corr()

correlation.to_csv(
    REPORT_DIR / "correlation_matrix.csv"
)

high_correlations = []

for i in range(len(FEATURES)):
    for j in range(i + 1, len(FEATURES)):

        value = correlation.iloc[i, j]

        if pd.notna(value) and abs(value) >= 0.95:

            high_correlations.append({
                "feature_1": FEATURES[i],
                "feature_2": FEATURES[j],
                "correlation": float(value)
            })

pd.DataFrame(
    high_correlations,
    columns=[
        "feature_1",
        "feature_2",
        "correlation"
    ]
).to_csv(
    REPORT_DIR / "high_correlations.csv",
    index=False
)

# ==========================================
# CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(22, 18))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title(
    "SentinelOT - Feature Correlation Matrix"
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "correlation_heatmap.png",
    dpi=200
)

plt.close()

# ==========================================
# PACKET WINDOW ANALYSIS
# ==========================================

window_distribution = pd.crosstab(
    df["category"],
    df["Number"]
)

window_distribution.to_csv(
    REPORT_DIR / "window_distribution.csv"
)

window_summary = df.groupby("category")[
    "Number"
].agg(["min", "max", "mean", "median"])

window_summary.to_csv(
    REPORT_DIR / "window_summary.csv"
)

# Correlation with packet-window size
window_correlations = (
    correlation["Number"]
    .drop("Number")
    .sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )
)

window_correlations.to_csv(
    REPORT_DIR / "window_correlations.csv"
)

# ==========================================
# DUPLICATE ANALYSIS
# ==========================================

duplicate_summary = {}

for category, group in df.groupby("category"):

    duplicates = int(
        group.duplicated(subset=FEATURES).sum()
    )

    duplicate_summary[category] = {
        "sampled_rows": len(group),
        "duplicate_rows": duplicates,
        "duplicate_percentage": (
            duplicates / len(group) * 100
        )
    }

# ==========================================
# SAVE SUMMARY
# ==========================================

summary = {
    "sampled_rows": len(df),
    "raw_features": len(FEATURES),
    "constant_features": constant_features,
    "high_correlation_pairs": len(high_correlations),
    "sample_distribution": {
        str(k): int(v)
        for k, v in
        df["category"].value_counts().items()
    },
    "duplicate_summary": duplicate_summary,
    "window_correlations": {
        str(k): float(v)
        for k, v in
        window_correlations.dropna().items()
    }
}

with open(
    REPORT_DIR / "feature_analysis_report.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

print("\nPACKET WINDOW SUMMARY")
print(window_summary)

print("\nTOP WINDOW CORRELATIONS")
print(window_correlations.head(10))

print("\nDUPLICATE SUMMARY")

for category, stats in duplicate_summary.items():
    print(
        f"{category}: "
        f"{stats['duplicate_percentage']:.2f}%"
    )

print("\n" + "=" * 60)
print("FEATURE ANALYSIS COMPLETED")
print("Reports saved to:", REPORT_DIR)
print("=" * 60)
