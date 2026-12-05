
from pathlib import Path
from collections import defaultdict
import json
import shutil

import numpy as np
import pandas as pd
from tqdm import tqdm

# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

CLEANED_DIR = BASE_DIR / "dataset/processed/cleaned"
OUTPUT_DIR = BASE_DIR / "dataset/processed/model_ready"

MANIFEST_PATH = BASE_DIR / "artifacts/split_manifest.csv"
FEATURE_SCHEMA_PATH = (
    BASE_DIR / "artifacts/candidate_feature_schema.json"
)

REPORT_DIR = BASE_DIR / "reports/training_data"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
MAX_SAMPLES_PER_CATEGORY = 200_000

METADATA_COLUMNS = [
    "label",
    "category",
    "attack_type",
    "source_file"
]

# ==================================================
# VALIDATE INPUTS
# ==================================================

for path in [
    CLEANED_DIR,
    MANIFEST_PATH,
    FEATURE_SCHEMA_PATH
]:
    if not path.exists():
        raise FileNotFoundError(path)

with open(FEATURE_SCHEMA_PATH) as f:
    feature_config = json.load(f)

FEATURES = feature_config["candidate_features"]

if "Number" in FEATURES:
    raise ValueError(
        "Number must not be included in model features"
    )

if len(FEATURES) != 38:
    raise ValueError(
        f"Expected 38 candidate features, got {len(FEATURES)}"
    )

REQUIRED_COLUMNS = FEATURES + METADATA_COLUMNS

manifest = pd.read_csv(MANIFEST_PATH)

required_manifest_columns = [
    "source_file",
    "attack_type",
    "category",
    "split"
]

for col in required_manifest_columns:
    if col not in manifest.columns:
        raise ValueError(
            f"Missing manifest column: {col}"
        )

if manifest["source_file"].duplicated().any():
    raise ValueError("Duplicate source files in manifest")

# ==================================================
# VERIFY SOURCE SEPARATION
# ==================================================

split_sets = {
    split: set(
        manifest.loc[
            manifest["split"] == split,
            "source_file"
        ]
    )
    for split in ["train", "validation", "test"]
}

assert not (
    split_sets["train"] & split_sets["validation"]
)

assert not (
    split_sets["train"] & split_sets["test"]
)

assert not (
    split_sets["validation"] & split_sets["test"]
)

# ==================================================
# PREPARE OUTPUT DIRECTORIES
# ==================================================

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise RuntimeError(
        f"Output directory is not empty: {OUTPUT_DIR}\n"
        "Move or rename the previous output before rerunning."
    )

for split in ["train", "validation", "test"]:
    (OUTPUT_DIR / split).mkdir(
        parents=True,
        exist_ok=True
    )

IF_DIR = OUTPUT_DIR / "isolation_forest"
IF_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# BUILD SOURCE LOOKUP
# ==================================================

source_to_split = dict(
    zip(manifest["source_file"], manifest["split"])
)

source_to_category = dict(
    zip(manifest["source_file"], manifest["category"])
)

source_to_attack = dict(
    zip(manifest["source_file"], manifest["attack_type"])
)

# ==================================================
# DISCOVER CLEANED PARQUET FILES
# ==================================================

parquet_files = sorted(CLEANED_DIR.rglob("*.parquet"))

if not parquet_files:
    raise FileNotFoundError(
        "No cleaned Parquet files found"
    )

print("=" * 65)
print("SENTINELOT - TRAINING DATA BUILDER")
print("=" * 65)

print("Cleaned Parquet files:", len(parquet_files))

# ==================================================
# COUNT ATTACK TYPES PER CATEGORY
# ==================================================

attack_types_per_category = defaultdict(set)

for _, row in manifest.iterrows():
    if row["split"] == "train":
        attack_types_per_category[
            row["category"]
        ].add(row["attack_type"])

# Equal initial subtype quotas within each category
subtype_quotas = {}

for category, attack_types in attack_types_per_category.items():

    subtype_quotas[category] = max(
        1,
        int(np.ceil(
            MAX_SAMPLES_PER_CATEGORY /
            len(attack_types)
        ))
    )

# ==================================================
# RESERVOIR SAMPLING
# ==================================================

rng = np.random.default_rng(RANDOM_SEED)

reservoirs = {}

def update_reservoir(key, chunk, quota):

    if quota <= 0 or chunk.empty:
        return

    # Random priorities provide uniform row sampling
    chunk = chunk.copy()

    chunk["_random_key"] = rng.random(len(chunk))

    if key in reservoirs:
        combined = pd.concat(
            [reservoirs[key], chunk],
            ignore_index=True
        )
    else:
        combined = chunk

    if len(combined) > quota:

        combined = combined.nsmallest(
            quota,
            "_random_key"
        )

    reservoirs[key] = combined


# ==================================================
# TRACKING
# ==================================================

processed_rows = defaultdict(int)
saved_rows = defaultdict(int)

processed_files = defaultdict(int)

validation_test_files = defaultdict(int)

seen_source_files = set()

# ==================================================
# MAIN PROCESSING
# ==================================================

for parquet_file in tqdm(
    parquet_files,
    desc="Processing cleaned datasets"
):

    try:
        relative_source = parquet_file.relative_to(
            CLEANED_DIR
        ).parts

        category_folder = relative_source[0]

    except Exception:
        raise ValueError(
            f"Unexpected cleaned path: {parquet_file}"
        )

    # Each Parquet file contains one original source_file.
    # Read a small metadata column to identify it.
    source_series = pd.read_parquet(
        parquet_file,
        columns=["source_file"]
    )["source_file"].dropna().unique()

    if len(source_series) != 1:
        raise ValueError(
            f"Expected one source file in {parquet_file}"
        )

    source_file = str(source_series[0])

    if source_file not in source_to_split:
        raise ValueError(
            f"Source missing from manifest: {source_file}"
        )

    split = source_to_split[source_file]
    category = source_to_category[source_file]
    attack_type = source_to_attack[source_file]

    if category != category_folder:
        raise ValueError(
            f"Category mismatch for {source_file}"
        )

    seen_source_files.add(source_file)

    # Read only required model and metadata columns.
    df = pd.read_parquet(
        parquet_file,
        columns=REQUIRED_COLUMNS
    )

    if df.empty:
        continue

    if not set(df["category"].unique()).issubset({category}):
        raise ValueError("Category mismatch inside Parquet")

    if not set(df["attack_type"].unique()).issubset({attack_type}):
        raise ValueError("Attack type mismatch inside Parquet")

    if not set(df["source_file"].unique()).issubset({source_file}):
        raise ValueError("Source file mismatch inside Parquet")

    if not set(df["label"].unique()).issubset(
        set(range(8))
    ):
        raise ValueError("Unexpected label encountered")

    processed_rows[(split, category)] += len(df)

    processed_files[split] += 1

    # ------------------------------------------------
    # TRAINING: BALANCED SUBTYPE-AWARE SAMPLING
    # ------------------------------------------------

    if split == "train":

        quota = subtype_quotas[category]

        update_reservoir(
            (category, attack_type),
            df,
            quota
        )

    # ------------------------------------------------
    # VALIDATION AND TEST: KEEP ALL ORIGINAL ROWS
    # ------------------------------------------------

    else:

        destination = (
            OUTPUT_DIR /
            split /
            category
        )

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            destination / parquet_file.name
        )

        df.to_parquet(
            output_file,
            compression="snappy",
            index=False
        )

        saved_rows[(split, category)] += len(df)

        validation_test_files[split] += 1


# ==================================================
# FINALISE TRAINING DATASETS
# ==================================================

print("\nBuilding training datasets...")

training_distribution = defaultdict(int)
training_attack_distribution = defaultdict(int)

for (category, attack_type), reservoir in reservoirs.items():

    reservoir = reservoir.drop(
        columns=["_random_key"]
    )

    training_distribution[category] += len(reservoir)

    training_attack_distribution[attack_type] += len(reservoir)

    destination = OUTPUT_DIR / "train" / category

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        destination /
        f"{attack_type}_train.parquet"
    )

    reservoir.to_parquet(
        output_file,
        compression="snappy",
        index=False
    )

    saved_rows[("train", category)] += len(reservoir)

    # Use the same benign training samples for
    # Isolation Forest's initial training dataset.
    if category == "Benign":

        if_file = IF_DIR / "benign_train.parquet"

        reservoir.to_parquet(
            if_file,
            compression="snappy",
            index=False
        )

# ==================================================
# VERIFY SOURCE COVERAGE
# ==================================================

missing_sources = (
    set(source_to_split.keys()) - seen_source_files
)

if missing_sources:
    raise RuntimeError(
        f"Missing {len(missing_sources)} manifest sources"
    )

# ==================================================
# BUILD DISTRIBUTION REPORT
# ==================================================

categories = sorted(
    set(manifest["category"])
)

distribution = []

for category in categories:

    row = {"category": category}

    for split in ["train", "validation", "test"]:

        row[f"{split}_original"] = int(
            processed_rows[(split, category)]
        )

        row[f"{split}_saved"] = int(
            saved_rows[(split, category)]
        )

    distribution.append(row)

distribution_df = pd.DataFrame(distribution)

distribution_df.to_csv(
    REPORT_DIR / "dataset_distribution.csv",
    index=False
)

pd.DataFrame(
    training_attack_distribution.items(),
    columns=["attack_type", "training_samples"]
).to_csv(
    REPORT_DIR / "training_attack_distribution.csv",
    index=False
)

# ==================================================
# FINAL SUMMARY
# ==================================================

summary = {
    "dataset": "CICIoT2023",
    "random_seed": RANDOM_SEED,
    "feature_count": len(FEATURES),
    "excluded_features": ["Number"],
    "training_cap_per_category": MAX_SAMPLES_PER_CATEGORY,
    "source_files_in_manifest": len(manifest),
    "source_files_processed": len(seen_source_files),
    "source_overlap": False,
    "processed_rows": {
        f"{split}_{category}": int(count)
        for (split, category), count
        in processed_rows.items()
    },
    "saved_rows": {
        f"{split}_{category}": int(count)
        for (split, category), count
        in saved_rows.items()
    },
    "training_attack_distribution": dict(
        training_attack_distribution
    ),
    "isolation_forest_training_samples": int(
        training_distribution.get("Benign", 0)
    )
}

with open(
    REPORT_DIR / "training_data_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

# ==================================================
# DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 65)
print("TRAINING DATA PREPARATION COMPLETED")
print("=" * 65)

print("\nTRAINING DISTRIBUTION")

for category in categories:
    print(
        f"{category:20s}: "
        f"{training_distribution.get(category, 0):,}"
    )

print("\nVALIDATION AND TEST")

print(
    distribution_df[
        ["category", "validation_saved", "test_saved"]
    ].to_string(index=False)
)

print("\nFEATURES:", len(FEATURES))
print("SOURCE FILES:", len(seen_source_files))
print("SOURCE OVERLAP: NONE")

print("\nOUTPUT:", OUTPUT_DIR)
print("REPORTS:", REPORT_DIR)

print("\nSUCCESS")
