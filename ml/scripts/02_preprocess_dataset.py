
from pathlib import Path
from collections import Counter
import json

import pandas as pd
import numpy as np
from tqdm import tqdm

# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "dataset/raw/CICIoT2023"
OUTPUT_DIR = BASE_DIR / "dataset/processed/cleaned"
REPORT_DIR = BASE_DIR / "reports"
ARTIFACT_DIR = BASE_DIR / "artifacts"

CHUNK_SIZE = 50000

for directory in [OUTPUT_DIR, REPORT_DIR, ARTIFACT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==========================================
# LABEL CONFIGURATION
# ==========================================

LABEL_MAPPING = {
    "Benign": 0,
    "DDoS": 1,
    "DoS": 2,
    "Mirai": 3,
    "Reconnaissance": 4,
    "Spoofing": 5,
    "Web-based": 6,
    "BruteForce": 7
}

WEB_ATTACKS = {
    "Backdoor_Malware",
    "BrowserHijacking",
    "CommandInjection",
    "SqlInjection",
    "Uploading_Attack",
    "XSS"
}


def get_category(folder):

    if folder == "Benign_Final":
        return "Benign"

    if folder.startswith("DDoS-"):
        return "DDoS"

    if folder.startswith("DoS-"):
        return "DoS"

    if folder.startswith("Mirai-"):
        return "Mirai"

    if folder.startswith("Recon-") or folder == "VulnerabilityScan":
        return "Reconnaissance"

    if folder in {"DNS_Spoofing", "MITM-ArpSpoofing"}:
        return "Spoofing"

    if folder in WEB_ATTACKS:
        return "Web-based"

    if folder == "DictionaryBruteForce":
        return "BruteForce"

    raise ValueError(f"Unknown attack folder: {folder}")


# ==========================================
# DISCOVER AND VALIDATE CSV FILES
# ==========================================

files = sorted(RAW_DIR.rglob("*.csv"))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {RAW_DIR}"
    )

print("=" * 65)
print("SENTINELOT - DATASET PREPROCESSING")
print("=" * 65)
print(f"Total CSV files: {len(files)}")

reference_columns = pd.read_csv(
    files[0], nrows=0
).columns.tolist()

if len(reference_columns) != 39:
    raise ValueError("Expected 39 feature columns")

for file in files:
    columns = pd.read_csv(file, nrows=0).columns.tolist()

    if columns != reference_columns:
        raise ValueError(f"Schema mismatch: {file}")

    get_category(file.parent.name)

# Prevent accidental mixing with previous runs
if any(OUTPUT_DIR.iterdir()):
    raise RuntimeError(
        f"Output directory is not empty: {OUTPUT_DIR}"
    )

# ==========================================
# STATISTICS
# ==========================================

total_rows = 0
cleaned_rows = 0
removed_rows = 0

category_counts = Counter()
attack_counts = Counter()
file_reports = []

# ==========================================
# PROCESS DATASET
# ==========================================

for file in tqdm(files, desc="Processing CSV files"):

    attack_type = file.parent.name
    category = get_category(attack_type)
    label = LABEL_MAPPING[category]

    category_dir = OUTPUT_DIR / category
    category_dir.mkdir(parents=True, exist_ok=True)

    source_file = file.relative_to(RAW_DIR).as_posix()

    file_total = 0
    file_cleaned = 0
    file_removed = 0

    reader = pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_id, chunk in enumerate(reader):

        original_count = len(chunk)

        total_rows += original_count
        file_total += original_count

        # Convert all features to numerical values
        chunk = chunk.apply(
            pd.to_numeric,
            errors="coerce"
        ).astype("float64")

        # Replace infinite values
        chunk.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        # Remove invalid records
        chunk.dropna(inplace=True)

        valid_count = len(chunk)
        dropped = original_count - valid_count

        removed_rows += dropped
        file_removed += dropped

        if chunk.empty:
            continue

        # Add metadata and labels
        chunk["attack_type"] = attack_type
        chunk["category"] = category
        chunk["label"] = label
        chunk["source_file"] = source_file

        # Save compressed Parquet
        output_file = category_dir / (
            f"{attack_type}_{file.stem}"
            f"_part_{chunk_id:04d}.parquet"
        )

        chunk.to_parquet(
            output_file,
            engine="pyarrow",
            compression="snappy",
            index=False
        )

        cleaned_rows += valid_count
        file_cleaned += valid_count

        category_counts[category] += valid_count
        attack_counts[attack_type] += valid_count

    file_reports.append({
        "source_file": source_file,
        "attack_type": attack_type,
        "category": category,
        "original_rows": file_total,
        "cleaned_rows": file_cleaned,
        "removed_rows": file_removed
    })

# ==========================================
# SAVE LABEL MAPPING AND RAW FEATURE SCHEMA
# ==========================================

with open(
    ARTIFACT_DIR / "label_mapping.json", "w"
) as f:
    json.dump(LABEL_MAPPING, f, indent=4)

with open(
    ARTIFACT_DIR / "raw_feature_schema.json", "w"
) as f:
    json.dump(reference_columns, f, indent=4)

# ==========================================
# SAVE REPORTS
# ==========================================

summary = {
    "total_csv_files": len(files),
    "original_rows": total_rows,
    "cleaned_rows": cleaned_rows,
    "removed_rows": removed_rows,
    "raw_feature_count": len(reference_columns),
    "category_distribution": dict(category_counts),
    "attack_distribution": dict(attack_counts)
}

with open(
    REPORT_DIR / "preprocessing_report.json", "w"
) as f:
    json.dump(summary, f, indent=4)

pd.DataFrame(file_reports).to_csv(
    REPORT_DIR / "file_preprocessing_report.csv",
    index=False
)

pd.DataFrame(
    category_counts.items(),
    columns=["Category", "Samples"]
).to_csv(
    REPORT_DIR / "category_distribution.csv",
    index=False
)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETED")
print("=" * 65)

print(f"Total CSV files   : {len(files):,}")
print(f"Original rows     : {total_rows:,}")
print(f"Cleaned rows      : {cleaned_rows:,}")
print(f"Removed rows      : {removed_rows:,}")
print(f"Raw features      : {len(reference_columns)}")

print("\nCATEGORY DISTRIBUTION")
print("-" * 45)

for category, label in LABEL_MAPPING.items():

    count = category_counts[category]

    percentage = (
        count / cleaned_rows * 100
        if cleaned_rows else 0
    )

    print(
        f"{category:18s}: "
        f"{count:12,} ({percentage:.2f}%)"
    )

print("\nATTACK DISTRIBUTION")
print("-" * 45)

for attack, count in sorted(attack_counts.items()):
    print(f"{attack:30s}: {count:,}")

print("\nProcessed dataset:", OUTPUT_DIR)
print("Reports:", REPORT_DIR)
print("Artifacts:", ARTIFACT_DIR)
print("\nSUCCESS")
