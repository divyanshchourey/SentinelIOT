
from pathlib import Path
from collections import defaultdict
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyarrow import parquet as pq
from scipy.stats import ks_2samp

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset/processed"

VALIDATION_DIR = DATA_DIR / "model_ready/validation"
CLEANED_DIR = DATA_DIR / "cleaned"

MANIFEST_PATH = BASE_DIR / "artifacts/split_manifest.csv"
SCHEMA_PATH = BASE_DIR / "artifacts/candidate_feature_schema.json"

REPORT_DIR = BASE_DIR / "reports/feature_bias_analysis"
GRAPH_DIR = REPORT_DIR / "graphs"

SEED = 42

BATCH_SIZE = 25000
MAX_ROWS_PER_CATEGORY = 20000
MAX_ROWS_PER_SUBTYPE = 10000

TOP_FEATURES_TO_PLOT = 15

CLASS_NAMES = [
    "Benign",
    "DDoS",
    "DoS",
    "Mirai",
    "Reconnaissance",
    "Spoofing",
    "Web-based",
    "BruteForce"
]

PAIRS = [
    ("DDoS", "DoS"),
    ("Web-based", "Reconnaissance"),
    ("Benign", "DDoS"),
    ("Benign", "DoS"),
    ("Benign", "Web-based")
]

RNG = np.random.default_rng(SEED)

# ============================================================
# 2. CREATE OUTPUT DIRECTORIES
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

for path in [VALIDATION_DIR, MANIFEST_PATH, SCHEMA_PATH]:
    if not path.exists():
        raise FileNotFoundError(path)

with open(SCHEMA_PATH) as f:
    schema = json.load(f)

FEATURES = schema["candidate_features"]

if len(FEATURES) != 38:
    raise ValueError(
        f"Expected 38 candidate features, found {len(FEATURES)}"
    )

if "Number" in FEATURES:
    raise ValueError(
        "Number must remain excluded from model features"
    )

METADATA = [
    "label",
    "category",
    "attack_type",
    "source_file"
]

MODEL_COLUMNS = FEATURES + METADATA

manifest = pd.read_csv(MANIFEST_PATH)

if manifest["source_file"].duplicated().any():
    raise ValueError("Duplicate source files in manifest")

validation_sources = set(
    manifest.loc[
        manifest["split"] == "validation",
        "source_file"
    ].astype(str)
)

source_to_category = dict(
    zip(
        manifest["source_file"].astype(str),
        manifest["category"].astype(str)
    )
)

print("=" * 70)
print("SENTINELOT - FEATURE BIAS ANALYSIS")
print("=" * 70)

print("Candidate features:", len(FEATURES))
print("Validation source files:", len(validation_sources))

# ============================================================
# 3. RESERVOIR SAMPLING
# ============================================================

category_reservoirs = {}
subtype_reservoirs = {}

def add_reservoir(store, key, chunk, limit):

    if chunk.empty:
        return

    if key in store:

        combined = pd.concat(
            [store[key], chunk],
            ignore_index=True
        )

    else:
        combined = chunk.copy()

    if len(combined) > limit:

        combined = combined.sample(
            n=limit,
            random_state=SEED
        )

    store[key] = combined.reset_index(drop=True)


# ============================================================
# 4. READ VALIDATION DATA IN BATCHES
# ============================================================

print("\n[1/7] Sampling validation traffic...")

validation_files = sorted(
    VALIDATION_DIR.rglob("*.parquet")
)

if not validation_files:
    raise FileNotFoundError(
        "No validation Parquet files found"
    )

processed_rows = 0
processed_sources = set()

for file in validation_files:

    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=MODEL_COLUMNS
    ):

        df = batch.to_pandas()

        if df.empty:
            continue

        missing = set(MODEL_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {file}: {missing}"
            )

        if not set(df["category"].unique()).issubset(
            set(CLASS_NAMES)
        ):
            raise ValueError("Unexpected category found")

        if not set(df["source_file"].astype(str)).issubset(
            validation_sources
        ):
            raise ValueError(
                "Non-validation source found in validation dataset"
            )

        X = df[FEATURES].to_numpy(dtype=np.float32)

        if not np.isfinite(X).all():
            raise ValueError(
                f"Non-finite feature values in {file}"
            )

        processed_rows += len(df)

        processed_sources.update(
            df["source_file"].astype(str).unique()
        )

        for category, group in df.groupby("category"):

            selected = group[
                FEATURES + ["category", "attack_type"]
            ]

            add_reservoir(
                category_reservoirs,
                category,
                selected,
                MAX_ROWS_PER_CATEGORY
            )

            for attack_type, subtype_group in group.groupby(
                "attack_type"
            ):

                key = (category, str(attack_type))

                add_reservoir(
                    subtype_reservoirs,
                    key,
                    subtype_group[
                        FEATURES + ["category", "attack_type"]
                    ],
                    MAX_ROWS_PER_SUBTYPE
                )

print("Processed validation rows:", f"{processed_rows:,}")
print("Validation sources represented:", len(processed_sources))

# ============================================================
# 5. COMBINE SAMPLES
# ============================================================

if not category_reservoirs:
    raise RuntimeError("No category samples collected")

sampled_df = pd.concat(
    category_reservoirs.values(),
    ignore_index=True
)

sampled_df.to_parquet(
    REPORT_DIR / "validation_feature_sample.parquet",
    compression="snappy",
    index=False
)

# ============================================================
# 6. FEATURE QUALITY AUDIT
# ============================================================

print("\n[2/7] Auditing feature quality...")

quality_results = []

for feature in FEATURES:

    values = sampled_df[feature].to_numpy(
        dtype=np.float64
    )

    finite = values[np.isfinite(values)]

    quality_results.append({
        "feature": feature,
        "sample_count": len(values),
        "missing_count": int(
            sampled_df[feature].isna().sum()
        ),
        "infinite_count": int(
            np.isinf(values).sum()
        ),
        "unique_values": int(
            pd.Series(finite).nunique()
        ),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "minimum": float(np.min(finite)),
        "median": float(np.median(finite)),
        "maximum": float(np.max(finite))
    })

quality_df = pd.DataFrame(quality_results)

quality_df["constant_feature"] = (
    quality_df["unique_values"] <= 1
)

quality_df.to_csv(
    REPORT_DIR / "feature_quality_audit.csv",
    index=False
)

# ============================================================
# 7. FEATURE DISTRIBUTION COMPARISON
# ============================================================

print("\n[3/7] Comparing category feature distributions...")

def compare_distributions(df_a, df_b, category_a, category_b):

    results = []

    for feature in FEATURES:

        a = df_a[feature].to_numpy(dtype=np.float64)
        b = df_b[feature].to_numpy(dtype=np.float64)

        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]

        if len(a) < 2 or len(b) < 2:
            continue

        ks = ks_2samp(
            a,
            b,
            alternative="two-sided"
        )

        mean_a = np.mean(a)
        mean_b = np.mean(b)

        std_a = np.std(a)
        std_b = np.std(b)

        pooled_std = np.sqrt(
            (std_a ** 2 + std_b ** 2) / 2
        )

        effect_size = (
            abs(mean_a - mean_b) / pooled_std
            if pooled_std > 0 else 0
        )

        results.append({
            "category_a": category_a,
            "category_b": category_b,
            "feature": feature,
            "mean_a": float(mean_a),
            "mean_b": float(mean_b),
            "median_a": float(np.median(a)),
            "median_b": float(np.median(b)),
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "standardised_mean_difference": float(effect_size)
        })

    return pd.DataFrame(results)


pair_results = []

for category_a, category_b in PAIRS:

    if (
        category_a not in category_reservoirs
        or category_b not in category_reservoirs
    ):
        print(
            f"Skipping unavailable pair: "
            f"{category_a} vs {category_b}"
        )
        continue

    df_a = category_reservoirs[category_a]
    df_b = category_reservoirs[category_b]

    comparison = compare_distributions(
        df_a,
        df_b,
        category_a,
        category_b
    )

    pair_results.append(comparison)

if pair_results:

    pair_df = pd.concat(
        pair_results,
        ignore_index=True
    )

else:
    pair_df = pd.DataFrame()

pair_df.to_csv(
    REPORT_DIR / "category_feature_comparisons.csv",
    index=False
)

# ============================================================
# 8. TOP DISTINGUISHING FEATURES
# ============================================================

print("\n[4/7] Identifying distinguishing features...")

for (category_a, category_b), group in pair_df.groupby(
    ["category_a", "category_b"]
):

    ranked = group.sort_values(
        "standardised_mean_difference",
        ascending=False
    )

    filename = (
        f"top_features_{category_a}_vs_{category_b}.csv"
    )

    ranked.head(20).to_csv(
        REPORT_DIR / filename,
        index=False
    )

    print(
        f"\n{category_a} vs {category_b}"
    )

    print(
        ranked[
            [
                "feature",
                "ks_statistic",
                "standardised_mean_difference"
            ]
        ].head(10).to_string(index=False)
    )

# ============================================================
# 9. CORRELATION ANALYSIS
# ============================================================

print("\n[5/7] Analysing feature redundancy...")

feature_matrix = sampled_df[FEATURES]

correlation = feature_matrix.corr(
    method="spearman"
)

correlation.to_csv(
    REPORT_DIR / "feature_correlation_matrix.csv"
)

high_correlations = []

for i in range(len(FEATURES)):

    for j in range(i + 1, len(FEATURES)):

        value = correlation.iloc[i, j]

        if abs(value) >= 0.95:

            high_correlations.append({
                "feature_a": FEATURES[i],
                "feature_b": FEATURES[j],
                "correlation": float(value)
            })

pd.DataFrame(high_correlations).to_csv(
    REPORT_DIR / "highly_correlated_features.csv",
    index=False
)

plt.figure(figsize=(17, 14))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    xticklabels=True,
    yticklabels=True
)

plt.title("SentinelOT - Spearman Feature Correlation")
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "feature_correlation_heatmap.png",
    dpi=180
)

plt.close()

# ============================================================
# 10. PACKET-WINDOW BIAS INVESTIGATION
# ============================================================

print("\n[6/7] Investigating packet-window feature...")

window_results = []

# First check model-ready validation files.
# Number is excluded from model-ready files.
# We inspect the original cleaned source files separately.

window_available = False

if CLEANED_DIR.exists():

    cleaned_files = sorted(
        CLEANED_DIR.rglob("*.parquet")
    )

    for file in cleaned_files:

        parquet = pq.ParquetFile(file)

        available_columns = parquet.schema_arrow.names

        if (
            "Number" not in available_columns
            or "source_file" not in available_columns
        ):
            continue

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["Number", "source_file"]
        ):

            df = batch.to_pandas()

            if df.empty:
                continue

            df["source_file"] = (
                df["source_file"].astype(str)
            )

            df = df[
                df["source_file"].isin(validation_sources)
            ]

            if df.empty:
                continue

            window_available = True

            for source, group in df.groupby("source_file"):

                category = source_to_category.get(source)

                if category is None:
                    continue

                values = group["Number"].dropna()

                if values.empty:
                    continue

                window_results.append({
                    "source_file": source,
                    "category": category,
                    "rows": len(values),
                    "mean_window_number": float(values.mean()),
                    "median_window_number": float(values.median()),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "unique_window_values": int(values.nunique())
                })

if window_available:

    window_df = pd.DataFrame(window_results)

    window_df.to_csv(
        REPORT_DIR / "packet_window_analysis.csv",
        index=False
    )

    window_summary = (
        window_df.groupby("category")
        .agg(
            source_files=("source_file", "nunique"),
            total_rows=("rows", "sum"),
            average_window=("mean_window_number", "mean"),
            median_window=("median_window_number", "median")
        )
        .reset_index()
    )

    window_summary.to_csv(
        REPORT_DIR / "packet_window_category_summary.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    sns.boxplot(
        data=window_df,
        x="category",
        y="mean_window_number"
    )

    plt.title(
        "Packet Window Distribution by Category"
    )

    plt.xticks(rotation=35)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "packet_window_by_category.png",
        dpi=180
    )

    plt.close()

else:

    print(
        "Number column unavailable in original cleaned Parquet files."
    )

# ============================================================
# 11. ATTACK SUBTYPE DISTRIBUTION
# ============================================================

print("\n[7/7] Generating attack subtype coverage...")

subtype_results = []

for (category, attack_type), df in subtype_reservoirs.items():

    subtype_results.append({
        "category": category,
        "attack_type": attack_type,
        "sampled_rows": len(df),
        "distinct_feature_values": {
            feature: int(df[feature].nunique())
            for feature in FEATURES
        }
    })

subtype_df = pd.DataFrame([
    {
        "category": row["category"],
        "attack_type": row["attack_type"],
        "sampled_rows": row["sampled_rows"]
    }
    for row in subtype_results
])

subtype_df.to_csv(
    REPORT_DIR / "attack_subtype_sample_coverage.csv",
    index=False
)

# ============================================================
# 12. FEATURE DISTRIBUTION GRAPHS
# ============================================================

print("\nGenerating feature distribution graphs...")

for category_a, category_b in [
    ("DDoS", "DoS"),
    ("Web-based", "Reconnaissance"),
    ("Benign", "DDoS")
]:

    if (
        category_a not in category_reservoirs
        or category_b not in category_reservoirs
    ):
        continue

    a = category_reservoirs[category_a].copy()
    b = category_reservoirs[category_b].copy()

    combined = pd.concat(
        [a, b],
        ignore_index=True
    )

    for feature in FEATURES[:]:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=combined,
            x="category",
            y=feature
        )

        plt.title(
            f"{feature}: {category_a} vs {category_b}"
        )

        plt.tight_layout()

        safe = (
            feature.replace("/", "_")
            .replace(" ", "_")
        )

        plt.savefig(
            GRAPH_DIR /
            f"{category_a}_vs_{category_b}_{safe}.png",
            dpi=120
        )

        plt.close()

# ============================================================
# 13. SAVE SUMMARY
# ============================================================

summary = {
    "dataset": "CICIoT2023",
    "analysis_partition": "validation",
    "test_set_used_for_feature_selection": False,
    "features_analysed": len(FEATURES),
    "validation_rows_processed": processed_rows,
    "validation_sources_represented": len(processed_sources),
    "sampled_rows_per_category": {
        category: len(df)
        for category, df in category_reservoirs.items()
    },
    "constant_features": quality_df.loc[
        quality_df["constant_feature"],
        "feature"
    ].tolist(),
    "high_correlation_pairs": len(high_correlations),
    "packet_window_number_available": window_available,
    "comparison_pairs_completed": len(pair_results),
    "attack_subtypes_analysed": len(subtype_df)
}

with open(
    REPORT_DIR / "feature_bias_summary.json",
    "w"
) as f:

    json.dump(summary, f, indent=4)

# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("SENTINELOT FEATURE BIAS ANALYSIS COMPLETED")
print("=" * 70)

print("\nFEATURES:", len(FEATURES))
print("VALIDATION ROWS:", processed_rows)

print("\nSAMPLED CATEGORY DISTRIBUTION")

for category, df in category_reservoirs.items():
    print(f"{category:20s}: {len(df):,}")

print("\nCONSTANT FEATURES:")

print(
    quality_df.loc[
        quality_df["constant_feature"],
        "feature"
    ].tolist()
)

print("\nHIGH CORRELATION PAIRS:", len(high_correlations))

print("PACKET WINDOW AVAILABLE:", window_available)

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nSUCCESS")
