
from pathlib import Path
import json
import random

import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports"
ARTIFACT_DIR = BASE_DIR / "artifacts"

INPUT_REPORT = (
    REPORT_DIR / "file_preprocessing_report.csv"
)

RAW_SCHEMA = (
    ARTIFACT_DIR / "raw_feature_schema.json"
)

OUTPUT_MANIFEST = (
    ARTIFACT_DIR / "split_manifest.csv"
)

OUTPUT_REPORT = (
    REPORT_DIR / "split_summary.json"
)

SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(SEED)

# ==========================================
# LOAD SOURCE FILE INFORMATION
# ==========================================

if not INPUT_REPORT.exists():
    raise FileNotFoundError(INPUT_REPORT)

df = pd.read_csv(INPUT_REPORT)

required_columns = [
    "source_file",
    "attack_type",
    "category",
    "cleaned_rows"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

df = df[df["cleaned_rows"] > 0].copy()

if df["source_file"].duplicated().any():
    raise ValueError(
        "Duplicate source_file entries found. "
        "Check the preprocessing report."
    )

print("=" * 65)
print("SENTINELOT - SOURCE-AWARE DATASET SPLITTING")
print("=" * 65)

# ==========================================
# GROUP SOURCE FILES BY CATEGORY
# ==========================================

manifest = []
coverage = []

for category, group in df.groupby("category"):

    records = group.to_dict("records")

    random.shuffle(records)

    n = len(records)

    if n >= 3:

        n_test = max(
            1,
            round(n * TEST_RATIO)
        )

        n_val = max(
            1,
            round(n * VALIDATION_RATIO)
        )

        # Always retain at least one training source
        while n_test + n_val >= n:
            if n_test >= n_val:
                n_test -= 1
            else:
                n_val -= 1

        n_train = n - n_val - n_test

        assignments = (
            ["train"] * n_train
            + ["validation"] * n_val
            + ["test"] * n_test
        )

        random.shuffle(assignments)

    elif n == 2:

        assignments = ["train", "test"]
        random.shuffle(assignments)

    else:

        assignments = ["train"]

    for record, split in zip(records, assignments):

        manifest.append({
            "source_file": record["source_file"],
            "attack_type": record["attack_type"],
            "category": category,
            "cleaned_rows": int(record["cleaned_rows"]),
            "split": split
        })

    coverage.append({
        "category": category,
        "source_files": n,
        "train_files": assignments.count("train"),
        "validation_files": assignments.count("validation"),
        "test_files": assignments.count("test"),
        "evaluation_limitation": (
            "Training only; no independent test source"
            if n == 1 else
            "No validation source"
            if n == 2 else
            "All three partitions represented"
        )
    })

# ==========================================
# SAVE MANIFEST
# ==========================================

manifest_df = pd.DataFrame(manifest)

if manifest_df["source_file"].duplicated().any():
    raise RuntimeError("Source leakage detected in manifest")

if set(manifest_df["split"]) - {
    "train", "validation", "test"
}:
    raise RuntimeError("Invalid split assignment")

manifest_df.to_csv(
    OUTPUT_MANIFEST,
    index=False
)

# ==========================================
# VERIFY SOURCE SEPARATION
# ==========================================

split_sources = {
    split: set(
        manifest_df.loc[
            manifest_df["split"] == split,
            "source_file"
        ]
    )
    for split in ["train", "validation", "test"]
}

assert not (
    split_sources["train"] &
    split_sources["validation"]
)

assert not (
    split_sources["train"] &
    split_sources["test"]
)

assert not (
    split_sources["validation"] &
    split_sources["test"]
)

# ==========================================
# FEATURE SCHEMA
# ==========================================

with open(RAW_SCHEMA) as f:
    original_features = json.load(f)

excluded_features = ["Number"]

candidate_features = [
    feature
    for feature in original_features
    if feature not in excluded_features
]

feature_config = {
    "dataset": "CICIoT2023",
    "feature_count": len(candidate_features),
    "excluded_features": excluded_features,
    "candidate_features": candidate_features,
    "metadata_columns": [
        "attack_type",
        "category",
        "label",
        "source_file"
    ],
    "random_seed": SEED
}

with open(
    ARTIFACT_DIR / "candidate_feature_schema.json",
    "w"
) as f:
    json.dump(feature_config, f, indent=4)

# ==========================================
# ROW DISTRIBUTION
# ==========================================

row_distribution = (
    manifest_df.groupby(
        ["category", "split"]
    )["cleaned_rows"]
    .sum()
    .unstack(fill_value=0)
)

summary = {
    "total_source_files": len(manifest_df),
    "total_rows": int(manifest_df["cleaned_rows"].sum()),
    "random_seed": SEED,
    "source_overlap": False,
    "feature_count": len(candidate_features),
    "excluded_features": excluded_features,
    "source_coverage": coverage,
    "row_distribution": (
        row_distribution.astype(int).to_dict()
    )
}

with open(OUTPUT_REPORT, "w") as f:
    json.dump(summary, f, indent=4)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\nSOURCE FILE DISTRIBUTION")

print(
    manifest_df.groupby(
        ["category", "split"]
    ).size().unstack(fill_value=0)
)

print("\nROW DISTRIBUTION")

print(row_distribution)

print("\nFEATURE COUNT:", len(candidate_features))

print("EXCLUDED FEATURES:", excluded_features)

print("\nSOURCE FILE OVERLAP: NONE")

print("\nSaved files:")
print(OUTPUT_MANIFEST)
print(OUTPUT_REPORT)

print("\nSUCCESS")
