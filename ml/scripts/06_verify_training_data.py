
from pathlib import Path
from collections import defaultdict
import json
import shutil

import pandas as pd
import numpy as np

# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset/processed/model_ready"
TRAIN_DIR = DATA_DIR / "train"
VALIDATION_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"
IF_DIR = DATA_DIR / "isolation_forest"

MANIFEST_PATH = BASE_DIR / "artifacts/split_manifest.csv"
SCHEMA_PATH = BASE_DIR / "artifacts/candidate_feature_schema.json"

REPORT_DIR = BASE_DIR / "reports/training_data"

CAP = 200_000
SEED = 42

REQUIRED_METADATA = [
    "label",
    "category",
    "attack_type",
    "source_file"
]

# ==================================================
# INITIAL VALIDATION
# ==================================================

for path in [
    TRAIN_DIR,
    VALIDATION_DIR,
    TEST_DIR,
    MANIFEST_PATH,
    SCHEMA_PATH
]:
    if not path.exists():
        raise FileNotFoundError(path)

with open(SCHEMA_PATH) as f:
    schema = json.load(f)

FEATURES = schema["candidate_features"]

if len(FEATURES) != 38:
    raise ValueError(
        f"Expected 38 features, found {len(FEATURES)}"
    )

if "Number" in FEATURES:
    raise ValueError(
        "Number must be excluded from model inputs"
    )

manifest = pd.read_csv(MANIFEST_PATH)

required_manifest = [
    "source_file",
    "attack_type",
    "category",
    "split"
]

for col in required_manifest:
    if col not in manifest.columns:
        raise ValueError(f"Missing manifest column: {col}")

if manifest["source_file"].duplicated().any():
    raise ValueError("Duplicate source files in manifest")

# ==================================================
# SOURCE SPLIT VERIFICATION
# ==================================================

source_sets = {
    split: set(
        manifest.loc[
            manifest["split"] == split,
            "source_file"
        ].astype(str)
    )
    for split in ["train", "validation", "test"]
}

overlap = {
    "train_validation": sorted(
        source_sets["train"] & source_sets["validation"]
    ),
    "train_test": sorted(
        source_sets["train"] & source_sets["test"]
    ),
    "validation_test": sorted(
        source_sets["validation"] & source_sets["test"]
    )
}

if any(overlap.values()):
    raise RuntimeError(
        "Source leakage detected: " + str(overlap)
    )

print("=" * 65)
print("SENTINELOT - TRAINING DATA VERIFICATION")
print("=" * 65)

# ==================================================
# READ CURRENT TRAINING DATA
# ==================================================

category_data = defaultdict(list)
observed_train_sources = set()

train_files = sorted(TRAIN_DIR.rglob("*.parquet"))

if not train_files:
    raise FileNotFoundError("No training Parquet files found")

for file in train_files:

    df = pd.read_parquet(file)

    required = FEATURES + REQUIRED_METADATA

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {file}: {missing}"
        )

    if df.empty:
        continue

    if df[FEATURES].isna().any().any():
        raise ValueError(f"Missing feature values: {file}")

    if not np.isfinite(
        df[FEATURES].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(f"Invalid feature values: {file}")

    category = str(df["category"].iloc[0])

    if not set(df["category"].astype(str).unique()).issubset(
        {category}
    ):
        raise ValueError(f"Mixed categories in {file}")

    category_data[category].append(df)

    observed_train_sources.update(
        df["source_file"].astype(str).unique()
    )

# ==================================================
# VERIFY SOURCE MEMBERSHIP
# ==================================================

expected_train_sources = source_sets["train"]

unexpected_sources = (
    observed_train_sources - expected_train_sources
)

missing_train_sources = (
    expected_train_sources - observed_train_sources
)

if unexpected_sources:
    raise RuntimeError(
        f"Unexpected training sources: {unexpected_sources}"
    )

print("\nSOURCE VERIFICATION")
print("Manifest training sources:", len(expected_train_sources))
print("Observed training sources:", len(observed_train_sources))
print("Missing source representation:", len(missing_train_sources))
print("Source overlap:", sum(len(v) for v in overlap.values()))

# ==================================================
# EXACT CATEGORY CAP
# ==================================================

corrected_data = {}
training_summary = []

for category, frames in category_data.items():

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    original_count = len(combined)

    if combined["category"].nunique() != 1:
        raise ValueError("Category mismatch")

    if combined["label"].nunique() != 1:
        raise ValueError(
            f"Inconsistent labels for {category}"
        )

    # Retain every attack subtype when possible.
    # If over the cap, remove excess rows from the
    # largest subtype groups first.

    groups = {
        name: group.copy()
        for name, group in combined.groupby("attack_type")
    }

    counts = {
        name: len(group)
        for name, group in groups.items()
    }

    if original_count > CAP:

        excess = original_count - CAP

        while excess > 0:

            candidates = [
                name for name, count in counts.items()
                if count > 1
            ]

            if not candidates:
                raise RuntimeError(
                    f"Cannot enforce cap for {category}"
                )

            largest = max(
                candidates,
                key=lambda name: counts[name]
            )

            removal = min(excess, counts[largest] - 1)

            counts[largest] -= removal
            excess -= removal

    sampled_groups = []

    for attack_type, group in groups.items():

        target = counts[attack_type]

        if target < len(group):

            group = group.sample(
                n=target,
                random_state=SEED
            )

        sampled_groups.append(group)

    result = pd.concat(
        sampled_groups,
        ignore_index=True
    )

    result = result.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    if len(result) > CAP:
        raise RuntimeError(
            f"Category cap exceeded: {category}"
        )

    if result["attack_type"].nunique() != combined[
        "attack_type"
    ].nunique():
        raise RuntimeError(
            f"Attack subtype lost in {category}"
        )

    corrected_data[category] = result

    training_summary.append({
        "category": category,
        "original_samples": original_count,
        "corrected_samples": len(result),
        "removed_samples": original_count - len(result),
        "attack_types_before": combined[
            "attack_type"
        ].nunique(),
        "attack_types_after": result[
            "attack_type"
        ].nunique()
    })

# ==================================================
# VALIDATE CLASS LABEL MAPPING
# ==================================================

category_labels = {}

for category, df in corrected_data.items():

    labels = df["label"].unique()

    if len(labels) != 1:
        raise ValueError(
            f"Multiple labels in category {category}"
        )

    category_labels[category] = int(labels[0])

if len(set(category_labels.values())) != len(category_labels):
    raise ValueError("Category label mapping is not unique")

# ==================================================
# PREPARE TEMPORARY OUTPUT
# ==================================================

TEMP_DIR = DATA_DIR / "train_corrected_temp"
TEMP_IF_DIR = DATA_DIR / "isolation_forest_corrected_temp"

for directory in [TEMP_DIR, TEMP_IF_DIR]:
    if directory.exists():
        shutil.rmtree(directory)

TEMP_DIR.mkdir(parents=True)
TEMP_IF_DIR.mkdir(parents=True)

# ==================================================
# SAVE CORRECTED TRAINING DATA
# ==================================================

for category, df in corrected_data.items():

    destination = TEMP_DIR / category
    destination.mkdir(parents=True, exist_ok=True)

    for attack_type, group in df.groupby("attack_type"):

        output = destination / (
            str(attack_type) + "_train.parquet"
        )

        group.to_parquet(
            output,
            compression="snappy",
            index=False
        )

# ==================================================
# CREATE BENIGN-ONLY ISOLATION FOREST DATA
# ==================================================

if "Benign" not in corrected_data:
    raise RuntimeError("Benign training data missing")

benign = corrected_data["Benign"].copy()

if set(benign["category"].unique()) != {"Benign"}:
    raise RuntimeError("Isolation Forest received non-benign data")

if not set(benign["label"].unique()).issubset({0}):
    raise RuntimeError("Benign label must be 0")

benign.to_parquet(
    TEMP_IF_DIR / "benign_train.parquet",
    compression="snappy",
    index=False
)

# ==================================================
# ATOMIC DIRECTORY REPLACEMENT
# ==================================================

BACKUP_DIR = DATA_DIR / "train_previous_backup"
IF_BACKUP_DIR = DATA_DIR / "isolation_forest_previous_backup"

for backup in [BACKUP_DIR, IF_BACKUP_DIR]:
    if backup.exists():
        raise RuntimeError(
            f"Backup already exists: {backup}. "
            "Inspect it before continuing."
        )

TRAIN_DIR.rename(BACKUP_DIR)
IF_DIR.rename(IF_BACKUP_DIR)

try:
    TEMP_DIR.rename(TRAIN_DIR)
    TEMP_IF_DIR.rename(IF_DIR)

except Exception:
    if TRAIN_DIR.exists():
        shutil.rmtree(TRAIN_DIR)

    if IF_DIR.exists():
        shutil.rmtree(IF_DIR)

    BACKUP_DIR.rename(TRAIN_DIR)
    IF_BACKUP_DIR.rename(IF_DIR)

    raise

# ==================================================
# ATTACK-TYPE COVERAGE
# ==================================================

coverage = []

for attack_type, group in manifest.groupby("attack_type"):

    category = str(group["category"].iloc[0])

    split_counts = {}

    for split in ["train", "validation", "test"]:

        split_counts[split] = int(
            (group["split"] == split).sum()
        )

    train_samples = 0

    if category in corrected_data:

        train_samples = int(
            (
                corrected_data[category]["attack_type"]
                == attack_type
            ).sum()
        )

    coverage.append({
        "attack_type": attack_type,
        "category": category,
        "train_source_files": split_counts["train"],
        "validation_source_files": split_counts["validation"],
        "test_source_files": split_counts["test"],
        "corrected_train_samples": train_samples,
        "coverage_status": (
            "All three partitions"
            if all(split_counts[s] > 0 for s in [
                "train", "validation", "test"
            ])
            else "Training only"
            if split_counts["train"] > 0
            and split_counts["validation"] == 0
            and split_counts["test"] == 0
            else "Partial coverage"
        )
    })

# ==================================================
# SAVE REPORTS
# ==================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

summary_df = pd.DataFrame(training_summary)
coverage_df = pd.DataFrame(coverage)

summary_df.to_csv(
    REPORT_DIR / "corrected_training_distribution.csv",
    index=False
)

coverage_df.to_csv(
    REPORT_DIR / "attack_type_coverage.csv",
    index=False
)

summary = {
    "dataset": "CICIoT2023",
    "feature_count": len(FEATURES),
    "excluded_features": ["Number"],
    "category_cap": CAP,
    "source_files_in_manifest": len(manifest),
    "source_files_processed": len(observed_train_sources),
    "missing_source_representations": len(missing_train_sources),
    "source_overlap": False,
    "training_distribution": summary_df.to_dict(
        orient="records"
    ),
    "isolation_forest_samples": len(benign),
    "isolation_forest_only_benign": True,
    "validation_and_test_modified": False,
    "attack_type_coverage_file": "attack_type_coverage.csv"
}

with open(
    REPORT_DIR / "verification_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

# ==================================================
# FINAL CHECKS
# ==================================================

for category, df in corrected_data.items():

    assert len(df) <= CAP

    assert df["category"].nunique() == 1

assert len(benign) <= CAP
assert set(benign["category"].unique()) == {"Benign"}

print("\n" + "=" * 65)
print("SENTINELOT VERIFICATION COMPLETED")
print("=" * 65)

print("\nCORRECTED TRAINING DISTRIBUTION")
print(summary_df.to_string(index=False))

print("\nISOLATION FOREST SAMPLES:", len(benign))

print("\nMISSING SOURCE REPRESENTATIONS:",
      len(missing_train_sources))

print("SOURCE OVERLAP: NONE")
print("VALIDATION/TEST: UNCHANGED")

print("\nREPORTS:", REPORT_DIR)
print("\nSUCCESS")
