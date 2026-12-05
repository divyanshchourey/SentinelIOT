"""
SentinelOT - SHAP Explainability
--------------------------------
Loads the already-trained 38-feature baseline XGBoost model and explains it
using a bounded, category-stratified sample from the validation partition.

Important:
- Does NOT retrain or modify the model.
- Does NOT read the untouched test partition.
- Produces global mean-absolute-SHAP importance.
- Produces separate, correctly signed beeswarm plots for all eight classes.
- Produces class-specific importance tables and local waterfall explanations.

Expected project structure:
ml/
  artifacts/
    ablation_models/A_baseline.json
    candidate_feature_schema.json
    split_manifest.csv
  dataset/processed/model_ready/validation/*.parquet
  scripts/12_shap_explainability.py
"""

from pathlib import Path
import json
import warnings
import time

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyarrow import parquet as pq

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset" / "processed" / "model_ready"
VALIDATION_DIR = DATA_DIR / "validation"

ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "ablation_models" / "A_baseline.json"
SCHEMA_PATH = ARTIFACT_DIR / "candidate_feature_schema.json"
MANIFEST_PATH = ARTIFACT_DIR / "split_manifest.csv"

OUTPUT_DIR = BASE_DIR / "reports" / "shap_explainability"
GRAPH_DIR = OUTPUT_DIR / "graphs"
LOCAL_DIR = OUTPUT_DIR / "local_explanations"

SEED = 42
BATCH_SIZE = 25_000

# At most this many rows are retained per class before final sampling.
MAX_ROWS_PER_CLASS = 500

# Final SHAP sample cap. 3,000 x 38 x 8 is manageable on a 16 GB machine.
MAX_SHAP_ROWS = 3_000

TOP_FEATURES = 20
LOCAL_EXAMPLES_PER_CLASS = 2  # one correct + one misclassified, where available

CLASS_NAMES = [
    "Benign",
    "DDoS",
    "DoS",
    "Mirai",
    "Reconnaissance",
    "Spoofing",
    "Web-based",
    "BruteForce",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

RNG = np.random.default_rng(SEED)

METADATA_COLUMNS = ["label", "category", "attack_type", "source_file"]


# ============================================================
# 2. HELPERS
# ============================================================

def require_paths(paths):
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Required path does not exist: {path}")


def validate_feature_schema(features):
    if len(features) != 38:
        raise ValueError(
            f"Expected 38 baseline features, found {len(features)}."
        )
    if len(features) != len(set(features)):
        raise ValueError("Duplicate feature names found in feature schema.")
    if "Number" in features:
        raise ValueError("'Number' must not be part of the model feature list.")
    return features


def update_reservoir(reservoir, category, chunk, limit):
    """Keep a reproducible random reservoir of at most `limit` rows/category."""
    if category not in reservoir:
        reservoir[category] = chunk.copy()
        if len(reservoir[category]) > limit:
            reservoir[category] = reservoir[category].sample(
                n=limit, random_state=SEED
            )
        return

    combined = pd.concat(
        [reservoir[category], chunk],
        ignore_index=True,
    )

    if len(combined) > limit:
        combined = combined.sample(n=limit, random_state=SEED)

    reservoir[category] = combined.reset_index(drop=True)


def normalise_multiclass_shap(raw_values, n_rows, n_features, n_classes):
    """
    Convert SHAP output into shape:
        (samples, features, classes)

    SHAP versions differ:
      - list of n_classes arrays, each (samples, features)
      - ndarray (samples, features, classes)
      - occasionally ndarray (classes, samples, features)
    """
    if isinstance(raw_values, list):
        if len(raw_values) != n_classes:
            raise ValueError(
                f"SHAP returned {len(raw_values)} class arrays; "
                f"expected {n_classes}."
            )
        values = np.stack(
            [np.asarray(v) for v in raw_values],
            axis=-1,
        )
    else:
        values = np.asarray(raw_values)

    if values.ndim == 2:
        # Single-output model; this project expects multiclass.
        if n_classes != 1:
            raise ValueError(
                f"Received 2-D SHAP array {values.shape} for "
                f"{n_classes} classes."
            )
        values = values[:, :, np.newaxis]

    elif values.ndim == 3:
        if values.shape == (n_rows, n_features, n_classes):
            pass
        elif values.shape == (n_classes, n_rows, n_features):
            values = np.transpose(values, (1, 2, 0))
        elif values.shape == (n_rows, n_classes, n_features):
            values = np.transpose(values, (0, 2, 1))
        else:
            raise ValueError(
                "Unrecognised SHAP array dimensions: "
                f"{values.shape}; expected "
                f"({n_rows}, {n_features}, {n_classes})."
            )
    else:
        raise ValueError(f"Unexpected SHAP output dimensions: {values.shape}")

    expected_shape = (n_rows, n_features, n_classes)
    if values.shape != expected_shape:
        raise ValueError(
            f"SHAP shape mismatch: got {values.shape}, expected {expected_shape}."
        )

    if not np.isfinite(values).all():
        raise ValueError("SHAP values contain NaN or infinite values.")

    return values.astype(np.float32, copy=False)


def get_expected_value_for_class(expected_values, class_index, n_classes):
    """Return the raw-margin baseline value for a specific output class."""
    values = np.asarray(expected_values)

    if values.ndim == 0:
        return float(values)

    values = values.reshape(-1)

    if len(values) == n_classes:
        return float(values[class_index])

    if len(values) == 1:
        return float(values[0])

    raise ValueError(
        f"Unexpected explainer.expected_value shape: {np.asarray(expected_values).shape}"
    )


def save_beeswarm(values, X_values, feature_names, class_name, output_path):
    """Create a beeswarm using signed SHAP values for ONE class only."""
    explanation = shap.Explanation(
        values=values,
        data=X_values,
        feature_names=feature_names,
    )

    plt.figure(figsize=(13, 10))
    shap.plots.beeswarm(
        explanation,
        max_display=TOP_FEATURES,
        show=False,
    )
    plt.title(f"SentinelOT - {class_name} SHAP Beeswarm")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_class_bar(class_df, class_name, output_path):
    top = class_df.head(TOP_FEATURES).sort_values(
        "mean_abs_shap", ascending=True
    )

    plt.figure(figsize=(11, 8))
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("Feature")
    plt.title(f"SentinelOT - {class_name} Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


# ============================================================
# 3. DIRECTORIES AND INPUT VALIDATION
# ============================================================

for directory in [OUTPUT_DIR, GRAPH_DIR, LOCAL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

require_paths([
    VALIDATION_DIR,
    MODEL_PATH,
    SCHEMA_PATH,
    MANIFEST_PATH,
])

print("=" * 76)
print("SENTINELOT - SHAP EXPLAINABILITY")
print("=" * 76)

# ============================================================
# 4. LOAD AND VALIDATE FEATURE SCHEMA / SPLIT MANIFEST
# ============================================================

print("\n[1/8] Loading feature schema and verifying data partitions...")

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

FEATURES = validate_feature_schema(schema["candidate_features"])
REQUIRED_COLUMNS = FEATURES + METADATA_COLUMNS

manifest = pd.read_csv(MANIFEST_PATH)

if not {"source_file", "split"}.issubset(manifest.columns):
    raise ValueError(
        "split_manifest.csv must contain 'source_file' and 'split' columns."
    )

if manifest["source_file"].duplicated().any():
    raise ValueError("Duplicate source_file entries found in split manifest.")

manifest["source_file"] = manifest["source_file"].astype(str)
manifest["split"] = manifest["split"].astype(str).str.lower()

validation_sources = set(
    manifest.loc[
        manifest["split"] == "validation", "source_file"
    ]
)
test_sources = set(
    manifest.loc[
        manifest["split"] == "test", "source_file"
    ]
)

if not validation_sources:
    raise ValueError("No validation sources found in split_manifest.csv.")

overlap = validation_sources & test_sources
if overlap:
    raise RuntimeError(
        f"Validation/test source leakage detected ({len(overlap)} overlapping sources)."
    )

print(f"Baseline features: {len(FEATURES)}")
print(f"Validation source files in manifest: {len(validation_sources)}")
print(f"Test source files in manifest: {len(test_sources)}")
print("Validation/test source separation: PASSED")

# ============================================================
# 5. LOAD THE SELECTED BASELINE MODEL
# ============================================================

print("\n[2/8] Loading the existing A_baseline XGBoost model...")

model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

# Use CPU for predictable memory use and compatibility.
model.set_params(device="cpu")

booster = model.get_booster()
if booster.num_features() != len(FEATURES):
    raise ValueError(
        f"Model expects {booster.num_features()} features, "
        f"but schema contains {len(FEATURES)}."
    )

if getattr(booster, "feature_names", None):
    model_feature_names = list(booster.feature_names)
    if model_feature_names != FEATURES:
        raise ValueError(
            "Feature order mismatch between saved XGBoost model and schema.\n"
            f"Model: {model_feature_names}\nSchema: {FEATURES}"
        )

print(f"Model loaded: {MODEL_PATH.name}")
print(f"Model feature count: {booster.num_features()}")

# ============================================================
# 6. READ VALIDATION DATA IN BATCHES AND BUILD STRATIFIED SAMPLE
# ============================================================

print("\n[3/8] Reading validation Parquet files in batches...")

validation_files = sorted(VALIDATION_DIR.rglob("*.parquet"))
if not validation_files:
    raise FileNotFoundError(
        f"No Parquet files found under {VALIDATION_DIR}"
    )

reservoirs = {}
processed_rows = 0
seen_validation_sources = set()

for file_number, file_path in enumerate(validation_files, start=1):
    parquet_file = pq.ParquetFile(file_path)
    available_columns = set(parquet_file.schema_arrow.names)

    missing_columns = set(REQUIRED_COLUMNS) - available_columns
    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing columns: {sorted(missing_columns)}"
        )

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=REQUIRED_COLUMNS,
    ):
        df = batch.to_pandas()
        if df.empty:
            continue

        if df[REQUIRED_COLUMNS].isna().any().any():
            raise ValueError(
                f"Null values found in required columns in {file_path.name}."
            )

        df["source_file"] = df["source_file"].astype(str)
        batch_sources = set(df["source_file"])

        if not batch_sources.issubset(validation_sources):
            unexpected = batch_sources - validation_sources
            raise RuntimeError(
                "A source not assigned to validation was found in validation "
                f"Parquet data: {list(unexpected)[:5]}"
            )

        seen_validation_sources.update(batch_sources)

        feature_values = df[FEATURES].to_numpy(dtype=np.float32)
        if not np.isfinite(feature_values).all():
            raise ValueError(
                f"NaN/inf feature values found in {file_path.name}."
            )

        labels = pd.to_numeric(df["label"], errors="raise").to_numpy(
            dtype=np.int32
        )
        if not np.isin(labels, np.arange(NUM_CLASSES)).all():
            raise ValueError("Unexpected numeric label found.")

        categories = df["category"].astype(str)

        # Verify the category-to-label mapping for rows in this batch.
        for class_id, class_name in enumerate(CLASS_NAMES):
            mask = categories == class_name
            if mask.any() and not np.all(labels[mask.to_numpy()] == class_id):
                raise ValueError(
                    f"Category/label mismatch for {class_name}."
                )

        processed_rows += len(df)

        # Keep a bounded sample for every category.
        for category, group in df.groupby("category", sort=False):
            category = str(category)
            if category not in CLASS_INDEX:
                raise ValueError(f"Unknown category in validation data: {category}")
            update_reservoir(
                reservoirs,
                category,
                group,
                MAX_ROWS_PER_CLASS,
            )

    print(
        f"  Read file {file_number}/{len(validation_files)}: "
        f"{file_path.name}"
    )

if not seen_validation_sources:
    raise RuntimeError("No validation source files were represented in Parquet data.")

sample_parts = [
    reservoirs[name]
    for name in CLASS_NAMES
    if name in reservoirs and not reservoirs[name].empty
]

if not sample_parts:
    raise RuntimeError("No validation rows were sampled.")

sample_df = pd.concat(sample_parts, ignore_index=True)

# If the balanced sample exceeds the cap, allocate the cap evenly by class.
if len(sample_df) > MAX_SHAP_ROWS:
    available_classes = [
        name for name in CLASS_NAMES
        if name in reservoirs and not reservoirs[name].empty
    ]
    per_class_cap = max(1, MAX_SHAP_ROWS // len(available_classes))

    capped_parts = []
    for name in available_classes:
        group = reservoirs[name]
        take = min(len(group), per_class_cap)
        capped_parts.append(
            group.sample(n=take, random_state=SEED)
            if len(group) > take else group
        )

    sample_df = pd.concat(capped_parts, ignore_index=True)

    # Fill any remaining capacity from rows not already selected.
    if len(sample_df) < MAX_SHAP_ROWS:
        remaining = MAX_SHAP_ROWS - len(sample_df)
        leftovers = []
        for name in available_classes:
            group = reservoirs[name]
            selected_index = set(
                sample_df.loc[
                    sample_df["category"].astype(str) == name
                ].index
            )
            # Use a fresh sample from the class reservoir; duplicates are
            # avoided by dropping duplicate source/row records where possible.
            leftovers.append(group)

        pool = pd.concat(leftovers, ignore_index=True)
        pool = pool.drop_duplicates(
            subset=["source_file", "attack_type"] + FEATURES,
            keep="first",
        )
        if len(pool) > remaining:
            pool = pool.sample(n=remaining, random_state=SEED)
        sample_df = pd.concat([sample_df, pool], ignore_index=True)
        sample_df = sample_df.drop_duplicates(
            subset=["source_file", "attack_type"] + FEATURES,
            keep="first",
        ).head(MAX_SHAP_ROWS)

sample_df = sample_df.reset_index(drop=True)

# Ensure numeric feature matrix and integer labels.
X = sample_df[FEATURES].astype(np.float32)
y_true = sample_df["label"].to_numpy(dtype=np.int32)

sample_df.to_parquet(
    OUTPUT_DIR / "shap_validation_sample.parquet",
    index=False,
    compression="snappy",
)

sample_counts = (
    sample_df["category"].astype(str)
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)

print(f"\nValidation rows scanned: {processed_rows:,}")
print(f"SHAP sample rows: {len(sample_df):,}")
print("Sample rows per class:")
print(sample_counts.to_string())

# ============================================================
# 7. CALCULATE MULTICLASS SHAP VALUES
# ============================================================

print("\n[4/8] Calculating multiclass SHAP values...")

explainer = shap.TreeExplainer(
    model,
    feature_perturbation="tree_path_dependent",
    model_output="raw",
)

start_time = time.perf_counter()

raw_shap_values = explainer.shap_values(
    X,
    check_additivity=False,
)

shap_seconds = time.perf_counter() - start_time

shap_values = normalise_multiclass_shap(
    raw_shap_values,
    n_rows=len(X),
    n_features=len(FEATURES),
    n_classes=NUM_CLASSES,
)

print(f"SHAP array shape: {shap_values.shape}")
print(f"SHAP calculation time: {shap_seconds:.3f} seconds")

# Save compressed numeric SHAP values so plots can be regenerated
# without recalculating SHAP.
np.savez_compressed(
    OUTPUT_DIR / "shap_values_multiclass.npz",
    shap_values=shap_values,
    feature_names=np.asarray(FEATURES, dtype=str),
    class_names=np.asarray(CLASS_NAMES, dtype=str),
)

# ============================================================
# 8. GLOBAL AND CLASS-SPECIFIC FEATURE IMPORTANCE
# ============================================================

print("\n[5/8] Calculating global and per-class importance...")

# Correct aggregate global importance:
# average absolute SHAP over rows AND class outputs.
global_importance = np.mean(
    np.abs(shap_values),
    axis=(0, 2),
)

global_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_abs_shap": global_importance,
}).sort_values(
    "mean_abs_shap",
    ascending=False,
).reset_index(drop=True)

global_df["rank"] = np.arange(1, len(global_df) + 1)

global_df.to_csv(
    OUTPUT_DIR / "shap_global_importance.csv",
    index=False,
)

class_importance_rows = []
class_importance_tables = {}

for class_index, class_name in enumerate(CLASS_NAMES):
    class_values = shap_values[:, :, class_index]

    importance = np.mean(np.abs(class_values), axis=0)
    mean_signed = np.mean(class_values, axis=0)

    class_df = pd.DataFrame({
        "category": class_name,
        "feature": FEATURES,
        "mean_abs_shap": importance,
        "mean_shap": mean_signed,
    }).sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)

    class_df["rank"] = np.arange(1, len(class_df) + 1)
    class_importance_tables[class_name] = class_df

    class_importance_rows.extend(
        class_df.to_dict(orient="records")
    )

    safe_name = class_name.lower().replace("-", "_")
    class_df.to_csv(
        OUTPUT_DIR / f"shap_{safe_name}_importance.csv",
        index=False,
    )

class_importance_df = pd.DataFrame(class_importance_rows)
class_importance_df.to_csv(
    OUTPUT_DIR / "shap_class_feature_importance.csv",
    index=False,
)

print("\nTOP 20 GLOBAL FEATURES")
print(
    global_df.head(TOP_FEATURES)[
        ["rank", "feature", "mean_abs_shap"]
    ].to_string(index=False)
)

# Global mean-absolute-SHAP bar chart.
top_global = global_df.head(TOP_FEATURES).sort_values(
    "mean_abs_shap",
    ascending=True,
)

plt.figure(figsize=(12, 9))
plt.barh(
    top_global["feature"],
    top_global["mean_abs_shap"],
)
plt.xlabel("Mean absolute SHAP value")
plt.ylabel("Feature")
plt.title("SentinelOT - Global SHAP Feature Importance")
plt.tight_layout()
plt.savefig(
    GRAPH_DIR / "shap_summary_bar.png",
    dpi=200,
    bbox_inches="tight",
)
plt.close()

# ============================================================
# 9. CORRECTED BEESWARMS: ONE SIGNED PLOT PER CLASS
# ============================================================

print("\n[6/8] Creating eight class-specific beeswarm plots...")

X_numpy = X.to_numpy(dtype=np.float32)

beeswarm_files = {}

for class_index, class_name in enumerate(CLASS_NAMES):
    # IMPORTANT:
    # Do NOT average signed SHAP values across classes.
    # Each plot uses the signed SHAP values for that class output only.
    class_values = shap_values[:, :, class_index]

    safe_name = class_name.lower().replace("-", "_")
    beeswarm_path = (
        GRAPH_DIR / f"shap_{safe_name}_beeswarm.png"
    )

    save_beeswarm(
        values=class_values,
        X_values=X_numpy,
        feature_names=FEATURES,
        class_name=class_name,
        output_path=beeswarm_path,
    )

    beeswarm_files[class_name] = str(beeswarm_path)

    # Also create class-specific bar chart.
    save_class_bar(
        class_importance_tables[class_name],
        class_name,
        GRAPH_DIR / f"shap_{safe_name}_bar.png",
    )

    print(f"  Created {class_name} beeswarm and bar chart.")

# Keep a clearly named convenience copy for the Web-based class.
# The canonical plot is shap_web_based_beeswarm.png.
web_beeswarm = GRAPH_DIR / "shap_web_based_beeswarm.png"
if web_beeswarm.exists():
    import shutil
    shutil.copy2(
        web_beeswarm,
        GRAPH_DIR / "shap_web-based_analysis.png",
    )

# ============================================================
# 10. MODEL PREDICTIONS ON VALIDATION SAMPLE
# ============================================================

print("\n[7/8] Generating validation predictions and local explanations...")

predictions = model.predict(X).astype(np.int32)
probabilities = model.predict_proba(X)

if probabilities.shape != (len(X), NUM_CLASSES):
    raise ValueError(
        f"Unexpected predict_proba shape: {probabilities.shape}"
    )

sample_df["predicted_label"] = predictions
sample_df["predicted_category"] = [
    CLASS_NAMES[int(i)] for i in predictions
]
sample_df["prediction_confidence"] = probabilities.max(axis=1)
sample_df["correct_prediction"] = predictions == y_true

sample_df.to_csv(
    OUTPUT_DIR / "shap_prediction_sample.csv",
    index=False,
)

expected_values = explainer.expected_value
local_records = []

def create_local_explanation(row_index, prefix):
    actual_class = int(y_true[row_index])
    predicted_class = int(predictions[row_index])

    actual_name = CLASS_NAMES[actual_class]
    predicted_name = CLASS_NAMES[predicted_class]

    # Explain the predicted output class for this row.
    class_index = predicted_class
    row_shap = shap_values[row_index, :, class_index]
    base_value = get_expected_value_for_class(
        expected_values,
        class_index,
        NUM_CLASSES,
    )

    row_features = X.iloc[row_index]

    local_df = pd.DataFrame({
        "feature": FEATURES,
        "feature_value": row_features.to_numpy(),
        "shap_value": row_shap,
        "absolute_shap": np.abs(row_shap),
    }).sort_values(
        "absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    local_df["rank"] = np.arange(1, len(local_df) + 1)
    local_df.insert(0, "actual_category", actual_name)
    local_df.insert(1, "predicted_category", predicted_name)
    local_df.insert(
        2,
        "prediction_confidence",
        float(probabilities[row_index, predicted_class]),
    )
    local_df.insert(3, "base_value_raw_margin", base_value)

    csv_path = LOCAL_DIR / f"{prefix}_{row_index}.csv"
    local_df.to_csv(csv_path, index=False)

    waterfall_explanation = shap.Explanation(
        values=row_shap,
        base_values=base_value,
        data=row_features.to_numpy(),
        feature_names=FEATURES,
    )

    plt.figure(figsize=(12, 9))
    shap.plots.waterfall(
        waterfall_explanation,
        max_display=15,
        show=False,
    )
    plt.title(
        f"Actual: {actual_name} | Predicted: {predicted_name}"
    )
    plt.tight_layout()

    waterfall_path = LOCAL_DIR / f"{prefix}_{row_index}_waterfall.png"
    plt.savefig(
        waterfall_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    local_records.append({
        "sample_index": int(row_index),
        "actual_category": actual_name,
        "predicted_category": predicted_name,
        "confidence": float(probabilities[row_index, predicted_class]),
        "correct": bool(actual_class == predicted_class),
        "explained_output_class": predicted_name,
        "csv_file": csv_path.name,
        "waterfall_file": waterfall_path.name,
    })


# One correct and one misclassified example per target class, if available.
TARGET_CLASSES = ["DDoS", "DoS", "Web-based"]

for category in TARGET_CLASSES:
    class_id = CLASS_INDEX[category]

    actual_mask = y_true == class_id
    correct_indices = np.flatnonzero(
        actual_mask & (predictions == class_id)
    )
    incorrect_indices = np.flatnonzero(
        actual_mask & (predictions != class_id)
    )

    if len(correct_indices):
        create_local_explanation(
            int(correct_indices[0]),
            f"{category.lower().replace('-', '_')}_correct",
        )

    if len(incorrect_indices):
        create_local_explanation(
            int(incorrect_indices[0]),
            f"{category.lower().replace('-', '_')}_misclassified",
        )

pd.DataFrame(local_records).to_csv(
    OUTPUT_DIR / "local_explanation_index.csv",
    index=False,
)

# ============================================================
# 11. CATEGORY SUMMARY AND FINAL REPORT
# ============================================================

print("\n[8/8] Writing final SHAP report...")

category_summary_rows = []

for category in TARGET_CLASSES:
    class_id = CLASS_INDEX[category]
    class_values = shap_values[:, :, class_id]

    category_summary_rows.append({
        "category": category,
        "sample_count": int(np.sum(y_true == class_id)),
        "mean_absolute_shap": float(np.mean(np.abs(class_values))),
        "calculation_time_seconds": float(shap_seconds),
    })

category_summary_df = pd.DataFrame(category_summary_rows)
category_summary_df.to_csv(
    OUTPUT_DIR / "shap_category_summary.csv",
    index=False,
)

summary = {
    "project": "SentinelOT",
    "model": "A_baseline",
    "model_type": "XGBoost",
    "feature_count": len(FEATURES),
    "analysis_partition": "validation",
    "test_partition_used": False,
    "validation_rows_processed": int(processed_rows),
    "validation_sources_represented": int(len(seen_validation_sources)),
    "shap_sample_count": int(len(sample_df)),
    "sample_count_per_class": {
        str(k): int(v) for k, v in sample_counts.items()
    },
    "shap_output_shape": list(shap_values.shape),
    "shap_calculation_seconds": float(shap_seconds),
    "global_importance_method": (
        "mean absolute SHAP over samples and all class outputs"
    ),
    "beeswarm_method": (
        "separate signed SHAP values for each class; "
        "no averaging of signed values across classes"
    ),
    "beeswarm_files": {
        name: Path(path).name
        for name, path in beeswarm_files.items()
    },
    "top_20_global_features": (
        global_df.head(TOP_FEATURES).to_dict(orient="records")
    ),
    "explained_target_classes": TARGET_CLASSES,
    "local_explanations_generated": int(len(local_records)),
    "output_directory": str(OUTPUT_DIR),
    "test_data_used": False,
    "model_modified": False,
}

with open(
    OUTPUT_DIR / "shap_explanation_report.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 76)
print("SENTINELOT SHAP EXPLAINABILITY COMPLETED")
print("=" * 76)
print(f"Validation rows scanned : {processed_rows:,}")
print(f"SHAP sample rows        : {len(sample_df):,}")
print(f"SHAP array shape        : {shap_values.shape}")
print(f"SHAP calculation time   : {shap_seconds:.3f} seconds")
print(f"Local explanations      : {len(local_records)}")
print(f"Output directory        : {OUTPUT_DIR}")
print("\nEight class-specific beeswarms were generated.")
print("Untouched test partition was not used.")
print("Original XGBoost model was not modified.")
print("\nSUCCESS")
