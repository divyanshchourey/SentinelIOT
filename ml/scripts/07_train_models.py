"""
SentinelOT - Model Training
---------------------------
Trains:
1. XGBoost multiclass classifier for the eight CICIoT2023 categories.
2. Isolation Forest using benign-only training traffic.

The script uses the existing project layout:
ml/
  artifacts/
  dataset/processed/model_ready/
  reports/model_training/
  scripts/07_train_models.py

Run from any working directory:
    python scripts/07_train_models.py
"""

from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

# Do not suppress all warnings: XGBoost and pandas warnings can be important.
warnings.filterwarnings("default", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset" / "processed" / "model_ready"
TRAIN_DIR = DATA_DIR / "train"
VALIDATION_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"
IF_DIR = DATA_DIR / "isolation_forest"

ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "model_training"
SCHEMA_PATH = ARTIFACT_DIR / "candidate_feature_schema.json"

SEED = 42
EXPECTED_NUM_CLASSES = 8

# Validation sampling limits.
VALIDATION_SAMPLES_PER_CATEGORY = 25_000
VALIDATION_ROWS_PER_SOURCE = 10_000
VALIDATION_READ_BATCH_SIZE = 50_000

# Test processing is streamed from Parquet; the complete test file is
# never loaded into memory.
TEST_BATCH_SIZE = 50_000

# XGBoost.
MAX_BOOST_ROUNDS = 1_200
EARLY_STOPPING_ROUNDS = 60
XGB_DEVICE = "cuda"
ALLOW_CPU_FALLBACK = True

# Isolation Forest.
IF_N_ESTIMATORS = 300
IF_CONTAMINATION = "auto"
IF_RANDOM_STATE = SEED
TARGET_BENIGN_FPR = 0.01

# Expected categories in the prepared CICIoT2023 dataset.
EXPECTED_CATEGORIES = {
    "Benign",
    "BruteForce",
    "DDoS",
    "DoS",
    "Mirai",
    "Reconnaissance",
    "Spoofing",
    "Web-based",
}

METADATA_COLUMNS = [
    "label",
    "category",
    "attack_type",
    "source_file",
]

# ============================================================
# 2. OUTPUT DIRECTORIES AND FEATURE SCHEMA
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

if not SCHEMA_PATH.exists():
    raise FileNotFoundError(
        f"Feature schema not found: {SCHEMA_PATH}\n"
        "Run the preprocessing/schema preparation steps first."
    )

with SCHEMA_PATH.open("r", encoding="utf-8") as file:
    feature_config = json.load(file)

FEATURES = feature_config.get("candidate_features")

if not isinstance(FEATURES, list) or not FEATURES:
    raise ValueError(
        "candidate_feature_schema.json must contain a non-empty "
        "'candidate_features' list."
    )

if len(FEATURES) != 38:
    raise ValueError(
        f"Expected 38 candidate features, found {len(FEATURES)}."
    )

if len(FEATURES) != len(set(FEATURES)):
    raise ValueError("Duplicate feature names found in candidate_feature_schema.json.")

if "Number" in FEATURES:
    raise ValueError("'Number' is an identifier and must not be used as a model feature.")

REQUIRED_COLUMNS = FEATURES + METADATA_COLUMNS

print("=" * 76)
print("SENTINELOT - ML MODEL TRAINING")
print("=" * 76)
print("XGBoost version:", xgb.__version__)
print("Candidate features:", len(FEATURES))
print("Requested XGBoost device:", XGB_DEVICE)
print("Dataset directory:", DATA_DIR)

# ============================================================
# 3. VALIDATION AND PARQUET HELPERS
# ============================================================

def get_parquet_files(directory: Path) -> list[Path]:
    """Return all Parquet files below a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Required directory does not exist: {directory}")

    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found in: {directory}")

    return files


def validate_dataframe(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Validate required columns, feature values and class labels."""
    missing = set(REQUIRED_COLUMNS).difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns in {source}: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError(f"Empty dataset/batch encountered: {source}")

    if df[FEATURES].isna().any().any():
        raise ValueError(f"Missing feature values found in {source}")

    values = df[FEATURES].to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"NaN or infinite feature values found in {source}")

    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any():
        raise ValueError(f"Non-numeric or missing labels found in {source}")

    label_values = labels.to_numpy()
    if not np.equal(label_values, np.floor(label_values)).all():
        raise ValueError(f"Non-integer labels found in {source}")

    if not np.isin(label_values, np.arange(EXPECTED_NUM_CLASSES)).all():
        raise ValueError(
            f"Labels outside 0-{EXPECTED_NUM_CLASSES - 1} found in {source}: "
            f"{sorted(pd.unique(label_values).tolist())}"
        )

    if df["category"].isna().any():
        raise ValueError(f"Missing category values found in {source}")

    return df


def read_training_files(files: list[Path]) -> pd.DataFrame:
    """Load the training split. Training data is intentionally concatenated."""
    frames = []

    for index, file in enumerate(files, start=1):
        print(f"  Reading training file {index}/{len(files)}: {file.name}")
        frame = pd.read_parquet(file, columns=REQUIRED_COLUMNS)
        validate_dataframe(frame, str(file))
        frames.append(frame)

    if not frames:
        raise RuntimeError("No training data was loaded.")

    result = pd.concat(frames, ignore_index=True, copy=False)
    del frames
    return result


def sample_parquet_file(
    file: Path,
    max_rows: int,
    rng: np.random.Generator,
    batch_size: int = VALIDATION_READ_BATCH_SIZE,
) -> pd.DataFrame:
    """
    Uniformly sample up to max_rows from a Parquet file without loading
    the complete file into memory.
    """
    parquet_file = pq.ParquetFile(file)
    total_rows = parquet_file.metadata.num_rows

    if total_rows == 0:
        raise ValueError(f"Empty Parquet file: {file}")

    sample_count = min(max_rows, total_rows)

    if sample_count == total_rows:
        return pd.read_parquet(file, columns=REQUIRED_COLUMNS)

    selected_positions = np.sort(
        rng.choice(total_rows, size=sample_count, replace=False)
    )

    sampled_frames = []
    global_offset = 0
    selected_cursor = 0

    for record_batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=REQUIRED_COLUMNS,
    ):
        batch_rows = record_batch.num_rows
        batch_end = global_offset + batch_rows

        left = np.searchsorted(
            selected_positions, global_offset, side="left"
        )
        right = np.searchsorted(
            selected_positions, batch_end, side="left"
        )

        if right > left:
            local_positions = (
                selected_positions[left:right] - global_offset
            )
            batch_df = record_batch.to_pandas()
            sampled_frames.append(
                batch_df.iloc[local_positions].copy()
            )

        global_offset = batch_end
        selected_cursor = right

    if selected_cursor != sample_count:
        raise RuntimeError(
            f"Could not collect the requested validation sample from {file}."
        )

    if not sampled_frames:
        raise RuntimeError(f"Validation sampling returned no rows for {file}.")

    return pd.concat(sampled_frames, ignore_index=True, copy=False)


def iter_parquet_batches(
    file: Path,
    batch_size: int = TEST_BATCH_SIZE,
):
    """Yield validated-size pandas batches from a Parquet file."""
    parquet_file = pq.ParquetFile(file)

    for record_batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=REQUIRED_COLUMNS,
    ):
        yield record_batch.to_pandas()


def validate_category_label_mapping(
    df: pd.DataFrame,
    split_name: str,
    expected_mapping: dict[str, int] | None = None,
) -> dict[str, int]:
    """
    Verify that each category maps to exactly one integer label.
    The mapping is derived from the training data, not guessed from
    alphabetical order or a manually maintained class-name list.
    """
    mapping = {}

    for category, group in df.groupby("category", sort=False):
        labels = group["label"].astype(int).unique()

        if len(labels) != 1:
            raise ValueError(
                f"{split_name}: category '{category}' maps to multiple "
                f"labels: {labels.tolist()}"
            )

        mapping[str(category)] = int(labels[0])

    if expected_mapping is not None:
        for category, label in mapping.items():
            if category not in expected_mapping:
                raise ValueError(
                    f"{split_name}: unexpected category '{category}'."
                )

            if expected_mapping[category] != label:
                raise ValueError(
                    f"{split_name}: label mismatch for '{category}'. "
                    f"Expected {expected_mapping[category]}, found {label}."
                )

    return mapping


def write_json(path: Path, payload: dict) -> None:
    """Write JSON while rejecting NaN/Infinity values."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, allow_nan=False)


# ============================================================
# 4. LOAD AND VALIDATE TRAINING DATA
# ============================================================

print("\n[1/9] Loading XGBoost training data...")

train_files = get_parquet_files(TRAIN_DIR)
train_df = read_training_files(train_files)

train_mapping = validate_category_label_mapping(
    train_df,
    split_name="Training",
)

observed_labels = sorted(train_df["label"].astype(int).unique().tolist())
expected_labels = list(range(EXPECTED_NUM_CLASSES))

if observed_labels != expected_labels:
    raise ValueError(
        f"Expected training labels {expected_labels}, found {observed_labels}."
    )

if set(train_mapping) != EXPECTED_CATEGORIES:
    raise ValueError(
        "Training categories do not match the expected eight categories.\n"
        f"Missing: {sorted(EXPECTED_CATEGORIES - set(train_mapping))}\n"
        f"Unexpected: {sorted(set(train_mapping) - EXPECTED_CATEGORIES)}"
    )

# Derive the exact class-name order from the labels actually stored in
# the training data. This prevents a silent class-name/label mismatch.
CLASS_NAMES = [
    category
    for category, label in sorted(
        train_mapping.items(),
        key=lambda item: item[1],
    )
]

NUM_CLASSES = len(CLASS_NAMES)

if NUM_CLASSES != EXPECTED_NUM_CLASSES:
    raise ValueError(
        f"Expected {EXPECTED_NUM_CLASSES} categories, found {NUM_CLASSES}."
    )

print("\nVerified category-to-label mapping:")
for label, category in enumerate(CLASS_NAMES):
    print(f"  {label}: {category}")

X_train = train_df[FEATURES].astype(np.float32)
y_train = train_df["label"].astype(np.int32)

print("\nTraining rows:", len(train_df))
print("Training class distribution:")
print(
    train_df.groupby("category").size()
    .reindex(CLASS_NAMES)
    .to_string()
)

# ============================================================
# 5. CLASS WEIGHTING
# ============================================================

print("\n[2/9] Calculating class weights...")

class_counts = (
    y_train.value_counts()
    .reindex(range(NUM_CLASSES), fill_value=0)
    .sort_index()
)

if (class_counts == 0).any():
    raise ValueError("At least one training class has zero samples.")

# Square-root inverse-frequency weighting is less aggressive than
# conventional inverse-frequency weighting.
class_weights = np.sqrt(
    len(y_train) / (NUM_CLASSES * class_counts)
)
class_weights = class_weights / class_weights.mean()

sample_weights = (
    y_train.map(class_weights.to_dict())
    .to_numpy(dtype=np.float32)
)

print("\nClass weights:")
for class_id, weight in class_weights.items():
    print(f"  {CLASS_NAMES[int(class_id)]:20s}: {weight:.4f}")

# ============================================================
# 6. PREPARE A MEMORY-CONTROLLED VALIDATION SAMPLE
# ============================================================

print("\n[3/9] Preparing validation sample...")

validation_files = get_parquet_files(VALIDATION_DIR)
rng = np.random.default_rng(SEED)
validation_frames = []

for index, file in enumerate(validation_files, start=1):
    print(f"  Sampling validation file {index}/{len(validation_files)}: {file.name}")

    sampled = sample_parquet_file(
        file=file,
        max_rows=VALIDATION_ROWS_PER_SOURCE,
        rng=rng,
    )
    validate_dataframe(sampled, str(file))
    validation_frames.append(sampled)

if not validation_frames:
    raise RuntimeError("No validation data was loaded.")

validation_df = pd.concat(
    validation_frames,
    ignore_index=True,
    copy=False,
)
del validation_frames

# Enforce a category-wise cap after source-level sampling.
balanced_validation = []

for category, group in validation_df.groupby("category", sort=False):
    if len(group) > VALIDATION_SAMPLES_PER_CATEGORY:
        group = group.sample(
            n=VALIDATION_SAMPLES_PER_CATEGORY,
            random_state=SEED,
        )
    balanced_validation.append(group)

validation_df = pd.concat(
    balanced_validation,
    ignore_index=True,
    copy=False,
)

validate_dataframe(validation_df, "validation sample")
validate_category_label_mapping(
    validation_df,
    split_name="Validation",
    expected_mapping=train_mapping,
)

X_val = validation_df[FEATURES].astype(np.float32)
y_val = validation_df["label"].astype(np.int32)

validation_category_counts = (
    validation_df.groupby("category").size().to_dict()
)

print("Validation rows:", len(validation_df))
print("Validation class distribution:")
print(
    validation_df.groupby("category").size()
    .reindex(CLASS_NAMES, fill_value=0)
    .to_string()
)

missing_validation_categories = [
    category
    for category in CLASS_NAMES
    if validation_category_counts.get(category, 0) == 0
]

if missing_validation_categories:
    print(
        "\nWARNING: These categories have no validation samples:",
        missing_validation_categories,
    )
    print(
        "Early stopping and validation metrics cannot assess these "
        "categories directly."
    )

# ============================================================
# 7. TRAIN XGBOOST
# ============================================================

print("\n[4/9] Training XGBoost...")


def create_xgb_model(device: str) -> xgb.XGBClassifier:
    """Create the multiclass XGBoost classifier."""
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=NUM_CLASSES,
        n_estimators=MAX_BOOST_ROUNDS,
        max_depth=8,
        learning_rate=0.08,
        min_child_weight=5,
        gamma=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=5.0,
        tree_method="hist",
        device=device,
        max_bin=256,
        eval_metric="mlogloss",
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=SEED,
        n_jobs=4,
    )


def is_gpu_runtime_error(error: Exception) -> bool:
    """Only allow CPU retry for errors that plausibly concern CUDA/GPU."""
    message = str(error).lower()
    gpu_terms = (
        "cuda",
        "gpu",
        "device ordinal",
        "no visible device",
        "not compiled with gpu",
        "out of memory",
        "cudaerror",
    )
    return any(term in message for term in gpu_terms)


xgb_model = create_xgb_model(XGB_DEVICE)
training_start = time.perf_counter()
actual_device = XGB_DEVICE

try:
    xgb_model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

except Exception as error:
    if (
        XGB_DEVICE != "cuda"
        or not ALLOW_CPU_FALLBACK
        or not is_gpu_runtime_error(error)
    ):
        raise

    print("\nGPU training failed with a GPU-related error.")
    print("Reason:", str(error)[:1200])
    print("Retrying with CPU histogram training...")

    actual_device = "cpu"
    xgb_model = create_xgb_model(actual_device)

    xgb_model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

training_seconds = time.perf_counter() - training_start
best_iteration = getattr(xgb_model, "best_iteration", None)

print("\nXGBoost training completed.")
print("Training time:", round(training_seconds, 2), "seconds")
print("Best iteration:", best_iteration)
print("Actual device:", actual_device)

xgb_model_path = MODEL_DIR / "sentinelot_xgboost.json"
xgb_model.save_model(xgb_model_path)

xgb_schema = {
    "features": FEATURES,
    "class_names": CLASS_NAMES,
    "label_mapping": {
        category: int(label)
        for category, label in train_mapping.items()
    },
    "number_of_features": len(FEATURES),
    "number_of_classes": NUM_CLASSES,
    "excluded_features": ["Number"],
}
write_json(ARTIFACT_DIR / "xgboost_feature_schema.json", xgb_schema)

# ============================================================
# 8. STREAMED XGBOOST TEST EVALUATION
# ============================================================

print("\n[5/9] Evaluating XGBoost on test data (streamed batches)...")

test_files = get_parquet_files(TEST_DIR)

xgb_confusion = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.int64,
)

total_test_rows = 0
xgb_batch_times = []
test_category_counts = {category: 0 for category in CLASS_NAMES}

for file_index, file in enumerate(test_files, start=1):
    print(f"  Evaluating test file {file_index}/{len(test_files)}: {file.name}")

    for batch in iter_parquet_batches(file):
        validate_dataframe(batch, str(file))
        validate_category_label_mapping(
            batch,
            split_name=f"Test batch ({file.name})",
            expected_mapping=train_mapping,
        )

        X_batch = batch[FEATURES].astype(np.float32)
        y_batch = batch["label"].to_numpy(dtype=np.int32)

        inference_start = time.perf_counter()
        probabilities = xgb_model.predict_proba(X_batch)
        predictions = np.argmax(probabilities, axis=1)
        xgb_batch_times.append(time.perf_counter() - inference_start)

        xgb_confusion += confusion_matrix(
            y_batch,
            predictions,
            labels=np.arange(NUM_CLASSES),
        )

        batch_counts = batch["category"].value_counts()
        for category, count in batch_counts.items():
            test_category_counts[str(category)] += int(count)

        total_test_rows += len(batch)

if total_test_rows == 0:
    raise RuntimeError("No test rows were evaluated.")

def metrics_from_confusion(
    cm: np.ndarray,
    names: list[str],
) -> dict:
    """Calculate per-class metrics from an accumulated confusion matrix."""
    results = {}

    for index, name in enumerate(names):
        tp = int(cm[index, index])
        fp = int(cm[:, index].sum() - tp)
        fn = int(cm[index, :].sum() - tp)
        support = int(cm[index, :].sum())

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        results[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "support": support,
            "evaluated": support > 0,
        }

    return results


xgb_class_metrics = metrics_from_confusion(
    xgb_confusion,
    CLASS_NAMES,
)

total_correct = int(np.trace(xgb_confusion))
xgb_accuracy = total_correct / total_test_rows

class_f1_values = [
    metrics["f1_score"]
    for metrics in xgb_class_metrics.values()
]
supported_f1_values = [
    metrics["f1_score"]
    for metrics in xgb_class_metrics.values()
    if metrics["support"] > 0
]

macro_f1_all_classes = float(np.mean(class_f1_values))
macro_f1_supported_classes = (
    float(np.mean(supported_f1_values))
    if supported_f1_values
    else 0.0
)

xgb_weighted_f1 = float(
    sum(
        item["f1_score"] * item["support"]
        for item in xgb_class_metrics.values()
    ) / total_test_rows
)

pd.DataFrame(
    xgb_confusion,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
).to_csv(REPORT_DIR / "xgboost_confusion_matrix.csv")

# ============================================================
# 9. TRAIN ISOLATION FOREST ON BENIGN-ONLY DATA
# ============================================================

print("\n[6/9] Training Isolation Forest...")

if_files = get_parquet_files(IF_DIR)
if_frames = []

for file in if_files:
    print("  Reading Isolation Forest training file:", file.name)
    frame = pd.read_parquet(file, columns=REQUIRED_COLUMNS)
    validate_dataframe(frame, str(file))

    categories = set(frame["category"].astype(str).unique())
    labels = set(frame["label"].astype(int).unique())

    if categories != {"Benign"}:
        raise ValueError(
            f"Isolation Forest training must contain only Benign rows. "
            f"Found categories: {sorted(categories)}"
        )

    if labels != {train_mapping["Benign"]}:
        raise ValueError(
            "Isolation Forest training labels do not match the "
            "verified Benign label."
        )

    if_frames.append(frame)

if not if_frames:
    raise RuntimeError("No Isolation Forest training data was loaded.")

if_train_df = pd.concat(if_frames, ignore_index=True, copy=False)
del if_frames

X_if_train = if_train_df[FEATURES].astype(np.float32)

isolation_forest = IsolationForest(
    n_estimators=IF_N_ESTIMATORS,
    max_samples="auto",
    contamination=IF_CONTAMINATION,
    max_features=1.0,
    bootstrap=False,
    n_jobs=-1,
    random_state=IF_RANDOM_STATE,
)

if_training_start = time.perf_counter()
isolation_forest.fit(X_if_train)
if_training_seconds = time.perf_counter() - if_training_start

if_model_path = MODEL_DIR / "sentinelot_isolation_forest.joblib"
joblib.dump(isolation_forest, if_model_path)

print("Isolation Forest training completed.")
print("Benign training samples:", len(X_if_train))
print("Training time:", round(if_training_seconds, 2), "seconds")

# ============================================================
# 10. CALIBRATE ISOLATION FOREST THRESHOLD
# ============================================================

print("\n[7/9] Calibrating Isolation Forest threshold...")

benign_validation = validation_df[
    validation_df["category"].astype(str) == "Benign"
]

if benign_validation.empty:
    raise RuntimeError(
        "No benign validation observations are available for "
        "Isolation Forest threshold calibration."
    )

benign_scores = []

for start in range(0, len(benign_validation), TEST_BATCH_SIZE):
    batch = benign_validation.iloc[start:start + TEST_BATCH_SIZE]
    scores = isolation_forest.score_samples(
        batch[FEATURES].astype(np.float32)
    )
    benign_scores.append(np.asarray(scores, dtype=np.float32))

benign_scores = np.concatenate(benign_scores)

# Isolation Forest score_samples: lower scores indicate more anomalous
# observations. The 1st percentile of benign scores targets approximately
# 1% false positives on the benign validation sample.
anomaly_threshold = float(
    np.quantile(benign_scores, TARGET_BENIGN_FPR)
)

if_bundle_path = MODEL_DIR / "sentinelot_isolation_forest_bundle.joblib"
joblib.dump(
    {
        "model": isolation_forest,
        "anomaly_threshold": anomaly_threshold,
        "features": FEATURES,
        "target_validation_benign_fpr": TARGET_BENIGN_FPR,
        "class_names": ["Benign", "Attack"],
        "score_rule": "score_samples < anomaly_threshold => Attack",
    },
    if_bundle_path,
)

print("Calibrated anomaly threshold:", anomaly_threshold)
print("Target benign validation FPR:", TARGET_BENIGN_FPR)

# ============================================================
# 11. STREAMED ISOLATION FOREST TEST EVALUATION
# ============================================================

print("\n[8/9] Evaluating Isolation Forest on test data...")

# Confusion matrix order: true/predicted [Benign, Attack].
if_confusion = np.zeros((2, 2), dtype=np.int64)

if_score_chunks = []
if_label_chunks = []
if_batch_times = []
if_test_rows = 0

for file_index, file in enumerate(test_files, start=1):
    print(f"  Evaluating anomaly batches {file_index}/{len(test_files)}: {file.name}")

    for batch in iter_parquet_batches(file):
        validate_dataframe(batch, str(file))

        X_batch = batch[FEATURES].astype(np.float32)

        # Binary ground truth: 0 = Benign, 1 = any attack category.
        y_true = (
            batch["category"].astype(str).to_numpy() != "Benign"
        ).astype(np.int8)

        inference_start = time.perf_counter()
        scores = isolation_forest.score_samples(X_batch)
        predictions = (scores < anomaly_threshold).astype(np.int8)
        if_batch_times.append(time.perf_counter() - inference_start)

        if_confusion += confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        )

        # Store NumPy chunks, not Python lists of millions of scalar objects.
        if_score_chunks.append(np.asarray(scores, dtype=np.float32))
        if_label_chunks.append(y_true)
        if_test_rows += len(batch)

if if_test_rows == 0:
    raise RuntimeError("No test rows were evaluated by Isolation Forest.")

if_true_scores = np.concatenate(if_score_chunks)
if_true_labels = np.concatenate(if_label_chunks)
if_predictions = (if_true_scores < anomaly_threshold).astype(np.int8)

if_precision, if_recall, if_f1, _ = precision_recall_fscore_support(
    if_true_labels,
    if_predictions,
    average="binary",
    zero_division=0,
)

if_accuracy = accuracy_score(if_true_labels, if_predictions)

# ROC-AUC and average precision require both classes in the test set.
if len(np.unique(if_true_labels)) == 2:
    if_auc = float(roc_auc_score(if_true_labels, -if_true_scores))
    if_ap = float(average_precision_score(if_true_labels, -if_true_scores))
else:
    if_auc = None
    if_ap = None
    print(
        "WARNING: Isolation Forest test data contains only one ground-truth "
        "class; ROC-AUC and average precision are undefined."
    )

if_tn, if_fp, if_fn, if_tp = if_confusion.ravel()
if_fpr = (
    float(if_fp / (if_fp + if_tn))
    if (if_fp + if_tn)
    else 0.0
)

pd.DataFrame(
    if_confusion,
    index=["Benign", "Attack"],
    columns=["Predicted_Benign", "Predicted_Attack"],
).to_csv(REPORT_DIR / "isolation_forest_confusion_matrix.csv")

# ============================================================
# 12. INFERENCE LATENCY SUMMARY
# ============================================================

def latency_summary(times: list[float]) -> dict:
    """Summarize measured inference time per processed batch."""
    values = np.asarray(times, dtype=np.float64)

    if values.size == 0:
        return {}

    return {
        "batch_count": int(values.size),
        "mean_batch_seconds": float(values.mean()),
        "median_batch_seconds": float(np.median(values)),
        "p95_batch_seconds": float(np.percentile(values, 95)),
        "total_measured_seconds": float(values.sum()),
    }


# ============================================================
# 13. FINAL REPORTS
# ============================================================

print("\n[9/9] Writing model reports...")

xgb_report = {
    "model": "XGBoost",
    "objective": "eight-category multiclass classification",
    "classes_in_label_order": CLASS_NAMES,
    "label_mapping": train_mapping,
    "features": len(FEATURES),
    "training_samples": int(len(train_df)),
    "validation_samples": int(len(validation_df)),
    "test_samples": int(total_test_rows),
    "training_class_distribution": {
        str(key): int(value)
        for key, value in train_df["category"].value_counts().items()
    },
    "validation_class_distribution": {
        str(key): int(value)
        for key, value in validation_category_counts.items()
    },
    "test_class_distribution": {
        str(key): int(value)
        for key, value in test_category_counts.items()
    },
    "categories_without_validation_samples": missing_validation_categories,
    "categories_without_test_samples": [
        category
        for category in CLASS_NAMES
        if test_category_counts.get(category, 0) == 0
    ],
    "device": actual_device,
    "training_seconds": float(training_seconds),
    "best_iteration": (
        int(best_iteration)
        if best_iteration is not None
        else None
    ),
    "accuracy": float(xgb_accuracy),
    "macro_f1_all_eight_classes": macro_f1_all_classes,
    "macro_f1_classes_with_test_support": macro_f1_supported_classes,
    "weighted_f1": xgb_weighted_f1,
    "class_metrics": xgb_class_metrics,
    "confusion_matrix": xgb_confusion.tolist(),
    "inference_latency": latency_summary(xgb_batch_times),
    "evaluation_note": (
        "A class with zero test support cannot be evaluated on this test split. "
        "Its per-class metrics are marked evaluated=false and must not be "
        "interpreted as measured performance."
    ),
}

if_report = {
    "model": "Isolation Forest",
    "objective": "benign-versus-attack anomaly detection",
    "features": len(FEATURES),
    "training_samples": int(len(X_if_train)),
    "training_data_category": "Benign only",
    "training_seconds": float(if_training_seconds),
    "anomaly_threshold": anomaly_threshold,
    "threshold_calibration": {
        "method": "benign validation score percentile",
        "target_benign_false_positive_rate": TARGET_BENIGN_FPR,
        "benign_validation_samples": int(len(benign_validation)),
    },
    "test_samples": int(len(if_true_labels)),
    "accuracy": float(if_accuracy),
    "precision": float(if_precision),
    "recall": float(if_recall),
    "f1_score": float(if_f1),
    "roc_auc": if_auc,
    "average_precision": if_ap,
    "false_positive_rate": float(if_fpr),
    "confusion_matrix": if_confusion.tolist(),
    "inference_latency": latency_summary(if_batch_times),
}

write_json(REPORT_DIR / "xgboost_report.json", xgb_report)
write_json(REPORT_DIR / "isolation_forest_report.json", if_report)

training_summary = {
    "dataset": "CICIoT2023",
    "features": FEATURES,
    "class_names_in_label_order": CLASS_NAMES,
    "label_mapping": train_mapping,
    "xgboost": xgb_report,
    "isolation_forest": if_report,
}

write_json(REPORT_DIR / "training_summary.json", training_summary)

# ============================================================
# 14. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 76)
print("SENTINELOT MODEL TRAINING COMPLETED")
print("=" * 76)

print("\nXGBOOST RESULTS")
print("Device:", actual_device)
print("Accuracy:", round(xgb_accuracy, 4))
print("Macro F1 (all 8 configured classes):", round(macro_f1_all_classes, 4))
print(
    "Macro F1 (classes with test support):",
    round(macro_f1_supported_classes, 4),
)
print("Weighted F1:", round(xgb_weighted_f1, 4))
print("Test samples:", total_test_rows)

print("\nXGBOOST CLASS-WISE METRICS")
for category, metrics in xgb_class_metrics.items():
    status = "evaluated" if metrics["evaluated"] else "NO TEST SUPPORT"
    print(
        f"{category:20s} "
        f"Precision: {metrics['precision']:.4f} "
        f"Recall: {metrics['recall']:.4f} "
        f"F1: {metrics['f1_score']:.4f} "
        f"Support: {metrics['support']} "
        f"[{status}]"
    )

print("\nISOLATION FOREST RESULTS")
print("Accuracy:", round(float(if_accuracy), 4))
print("Precision:", round(float(if_precision), 4))
print("Recall:", round(float(if_recall), 4))
print("F1:", round(float(if_f1), 4))
print("ROC-AUC:", if_auc)
print("Average precision:", if_ap)
print("Test false positive rate:", round(if_fpr, 4))
print("Calibrated threshold:", anomaly_threshold)

print("\nSAVED MODELS")
print(xgb_model_path)
print(if_model_path)
print(if_bundle_path)

print("\nREPORTS")
print(REPORT_DIR)

print("\nSUCCESS")
