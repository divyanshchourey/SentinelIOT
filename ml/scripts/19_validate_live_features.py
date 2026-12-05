
from pathlib import Path
import json
import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ML_DIR = PROJECT_ROOT / "ml"

FEATURE_DIR = PROJECT_ROOT / "lab" / "features"

SCHEMA_PATH = (
    ML_DIR / "artifacts"
    / "candidate_feature_schema.json"
)

TRAIN_PATH = (
    ML_DIR / "dataset" / "processed"
    / "model_ready" / "isolation_forest"
    / "benign_train.parquet"
)

REPORT_DIR = (
    ML_DIR / "reports" / "live_validation"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MAX_TRAIN_ROWS = 100_000

SEED = 42

# =====================================================
# LOAD FEATURE SCHEMA
# =====================================================

with SCHEMA_PATH.open("r", encoding="utf-8") as f:
    schema = json.load(f)

FEATURES = schema["candidate_features"]

assert len(FEATURES) == 38
assert len(set(FEATURES)) == 38

# =====================================================
# SELECT LIVE FEATURE FILE
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument("--input", type=Path)

args = parser.parse_args()

if args.input:
    live_path = args.input
else:
    files = list(
        FEATURE_DIR.glob("experimental_features_*.csv")
    )

    if not files:
        raise FileNotFoundError(
            "No experimental feature CSV found"
        )

    live_path = max(
        files,
        key=lambda p: p.stat().st_mtime
    )

print("=" * 70)
print("SENTINELOT - LIVE FEATURE COMPATIBILITY VALIDATION")
print("=" * 70)

print("Training file:", TRAIN_PATH)
print("Live file    :", live_path)

# =====================================================
# LOAD TRAINING DATA
# =====================================================

if not TRAIN_PATH.is_file():
    raise FileNotFoundError(TRAIN_PATH)

parquet = pq.ParquetFile(TRAIN_PATH)

missing_train = (
    set(FEATURES) - set(parquet.schema_arrow.names)
)

if missing_train:
    raise ValueError(
        f"Missing training features: {missing_train}"
    )

# Bounded sample from across the training file.
# Sampling is for exploratory comparison only.

rng = np.random.default_rng(SEED)

samples = []
priorities = np.empty(0)

for batch in parquet.iter_batches(
    batch_size=50_000,
    columns=FEATURES
):
    chunk = batch.to_pandas()

    keys = rng.random(len(chunk))

    samples.append(chunk)

    combined = pd.concat(
        samples,
        ignore_index=True
    )

    priorities = np.concatenate([
        priorities, keys
    ])

    if len(combined) > MAX_TRAIN_ROWS:

        selected = np.argpartition(
            priorities,
            MAX_TRAIN_ROWS - 1
        )[:MAX_TRAIN_ROWS]

        combined = combined.iloc[
            selected
        ].reset_index(drop=True)

        priorities = priorities[selected]

    samples = [combined]

if not samples:
    raise ValueError("Training dataset is empty")

train_df = samples[0]

live_df = pd.read_csv(live_path)

print("\nTraining sample rows:", len(train_df))
print("Live feature rows   :", len(live_df))

# =====================================================
# STRUCTURAL VALIDATION
# =====================================================

print("\n[STRUCTURAL VALIDATION]")

missing = set(FEATURES) - set(live_df.columns)
extra = set(live_df.columns) - set(FEATURES)

if missing:
    raise ValueError(
        f"Missing live features: {sorted(missing)}"
    )

if extra:
    raise ValueError(
        f"Unexpected live columns: {sorted(extra)}"
    )

if list(live_df.columns) != FEATURES:
    raise ValueError("Feature ordering mismatch")

if live_df.empty:
    raise ValueError("Live feature file is empty")

for name, df in [
    ("Training", train_df),
    ("Live", live_df)
]:
    for col in FEATURES:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{name} contains missing or infinite values"
        )

print("PASS: Feature count")
print("PASS: Feature names")
print("PASS: Feature order")
print("PASS: Numeric data types")
print("PASS: No missing or infinite values")

# =====================================================
# STATISTICAL SUMMARY
# =====================================================

def summarize(values):

    values = np.asarray(values, dtype=float)

    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "p01": float(np.percentile(values, 1)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p99": float(np.percentile(values, 99)),
        "zero_pct": float(
            np.mean(values == 0) * 100
        )
    }

# =====================================================
# COMPARE TRAINING AND LIVE FEATURES
# =====================================================

records = []

for feature in FEATURES:

    train_values = train_df[feature].to_numpy(
        dtype=float
    )

    live_values = live_df[feature].to_numpy(
        dtype=float
    )

    train_stats = summarize(train_values)
    live_stats = summarize(live_values)

    outside_range = float(
        np.mean(
            (live_values < train_stats["min"])
            | (live_values > train_stats["max"])
        ) * 100
    )

    outside_percentiles = float(
        np.mean(
            (live_values < train_stats["p01"])
            | (live_values > train_stats["p99"])
        ) * 100
    )

    zero_difference = abs(
        train_stats["zero_pct"]
        - live_stats["zero_pct"]
    )

    mean_shift = abs(
        live_stats["mean"] - train_stats["mean"]
    )

    if train_stats["std"] > 0:
        standardized_shift = (
            mean_shift / train_stats["std"]
        )
    else:
        standardized_shift = None

    # Exploratory thresholds, not acceptance criteria.
    reasons = []

    if outside_range > 20:
        reasons.append("Outside training sample range")

    if outside_percentiles > 50:
        reasons.append("Outside central percentile range")

    if zero_difference > 50:
        reasons.append("Large zero-frequency difference")

    if (
        standardized_shift is not None
        and standardized_shift > 3
    ):
        reasons.append("Large standardized mean shift")

    if (
        train_stats["std"] == 0
        and mean_shift > 0
    ):
        reasons.append("Constant training feature changed")

    if outside_range > 50:
        status = "HIGH_SHIFT"

    elif reasons:
        status = "REVIEW"

    else:
        status = "NO_LARGE_SHIFT"

    record = {
        "feature": feature,
        "status": status,
        "outside_range_pct": outside_range,
        "outside_percentile_pct": outside_percentiles,
        "zero_difference_pct": zero_difference,
        "standardized_mean_shift": standardized_shift,
        "reason": "; ".join(reasons)
    }

    for key, value in train_stats.items():
        record[f"train_{key}"] = value

    for key, value in live_stats.items():
        record[f"live_{key}"] = value

    records.append(record)

report = pd.DataFrame(records)

# =====================================================
# SAVE REPORTS
# =====================================================

csv_path = (
    REPORT_DIR / "feature_compatibility_report.csv"
)

json_path = (
    REPORT_DIR / "feature_compatibility_summary.json"
)

report.to_csv(csv_path, index=False)

counts = report["status"].value_counts().to_dict()

summary = {
    "training_file": str(TRAIN_PATH),
    "live_file": str(live_path),
    "training_sample_rows": len(train_df),
    "live_rows": len(live_df),
    "feature_count": len(FEATURES),
    "structural_validation": "PASS",
    "no_large_shift": int(
        counts.get("NO_LARGE_SHIFT", 0)
    ),
    "review": int(
        counts.get("REVIEW", 0)
    ),
    "high_shift": int(
        counts.get("HIGH_SHIFT", 0)
    ),
    "semantic_compatibility_verified": False,
    "automatic_ml_alerts_allowed": False,
    "high_shift_features": report.loc[
        report["status"] == "HIGH_SHIFT",
        "feature"
    ].tolist(),
    "review_features": report.loc[
        report["status"] == "REVIEW",
        "feature"
    ].tolist()
}

with json_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

# =====================================================
# DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 70)
print("FEATURE COMPARISON RESULTS")
print("=" * 70)

display_columns = [
    "feature",
    "train_mean",
    "live_mean",
    "outside_range_pct",
    "status"
]

print(
    report[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n[VALIDATION SUMMARY]")

print("Total features :", len(FEATURES))
print("No large shift :", summary["no_large_shift"])
print("Review         :", summary["review"])
print("High shift     :", summary["high_shift"])

print("\nCSV report :", csv_path)
print("JSON report:", json_path)

print("\nStructural compatibility: PASS")
print("Semantic compatibility  : NOT VERIFIED")
print("Automatic ML alerts     : DISABLED")

print("\nVALIDATION COMPLETE")
