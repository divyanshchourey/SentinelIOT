
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from pyarrow import parquet as pq
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset/processed/model_ready"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"

ARTIFACT_DIR = BASE_DIR / "artifacts"
REPORT_DIR = BASE_DIR / "reports/feature_ablation"

MANIFEST_PATH = ARTIFACT_DIR / "split_manifest.csv"
SCHEMA_PATH = ARTIFACT_DIR / "candidate_feature_schema.json"

MODEL_OUTPUT = ARTIFACT_DIR / "ablation_models"

SEED = 42
NUM_CLASSES = 8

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

# Validation memory limits
BATCH_SIZE = 25000
MAX_ROWS_PER_SOURCE = 5000
MAX_ROWS_PER_CATEGORY = 20000

# Training
MAX_BOOST_ROUNDS = 1200
EARLY_STOPPING_ROUNDS = 60
USE_GPU = True
ALLOW_CPU_FALLBACK = True

# ============================================================
# 2. DIRECTORY SETUP
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)

for path in [
    TRAIN_DIR,
    VAL_DIR,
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
    raise ValueError("Number must not be used as a model feature")

manifest = pd.read_csv(MANIFEST_PATH)

required_manifest = {
    "source_file",
    "category",
    "split"
}

if not required_manifest.issubset(manifest.columns):
    raise ValueError("Unexpected split manifest structure")

if manifest["source_file"].duplicated().any():
    raise ValueError("Duplicate source files in manifest")

train_sources = set(
    manifest.loc[
        manifest["split"] == "train",
        "source_file"
    ].astype(str)
)

validation_sources = set(
    manifest.loc[
        manifest["split"] == "validation",
        "source_file"
    ].astype(str)
)

if train_sources & validation_sources:
    raise ValueError(
        "Source leakage detected between training and validation"
    )

print("=" * 75)
print("SENTINELOT - FEATURE ABLATION EXPERIMENTS")
print("=" * 75)

print("Original features:", len(FEATURES))
print("Training sources:", len(train_sources))
print("Validation sources:", len(validation_sources))

# ============================================================
# 3. DEFINE FEATURE SETS
# ============================================================

CONSTANT_FEATURES = [
    "Telnet",
    "SMTP"
]

REDUNDANT_FEATURES = [
    "AVG",
    "fin_count",
    "syn_count",
    "rst_count",
    "ack_count",
    "IPv",
    "LLC",
    "IAT",
    "Variance"
]

AGGREGATE_FEATURES = [
    "Tot sum",
    "Tot size",
    "AVG",
    "Std",
    "Variance",
    "Max"
]


def valid_removals(features_to_remove):

    return [
        feature
        for feature in features_to_remove
        if feature in FEATURES
    ]


def remaining_features(features_to_remove):

    removed = set(
        valid_removals(features_to_remove)
    )

    return [
        feature
        for feature in FEATURES
        if feature not in removed
    ]


EXPERIMENTS = {
    "A_baseline": FEATURES,

    "B_constant_removed": remaining_features(
        CONSTANT_FEATURES
    ),

    "C_redundancy_reduced": remaining_features(
        REDUNDANT_FEATURES
    ),

    "D_aggregate_reduced": remaining_features(
        AGGREGATE_FEATURES
    ),

    "E_combined": remaining_features(
        CONSTANT_FEATURES +
        REDUNDANT_FEATURES +
        AGGREGATE_FEATURES
    )
}

for name, feature_list in EXPERIMENTS.items():

    if not feature_list:
        raise ValueError(f"Empty feature set: {name}")

    print(
        f"{name}: {len(feature_list)} features"
    )

# Save experiment definitions
with open(
    REPORT_DIR / "experiment_feature_sets.json",
    "w"
) as f:

    json.dump(
        {
            name: {
                "features": features,
                "count": len(features),
                "removed": [
                    feature
                    for feature in FEATURES
                    if feature not in features
                ]
            }
            for name, features in EXPERIMENTS.items()
        },
        f,
        indent=4
    )

# ============================================================
# 4. PARQUET HELPERS
# ============================================================

METADATA = [
    "label",
    "category",
    "attack_type",
    "source_file"
]


def get_parquet_files(directory):

    files = sorted(
        directory.rglob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet files in {directory}"
        )

    return files


def validate_batch(df, file):

    missing = (
        set(FEATURES + METADATA) -
        set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns in {file}: {missing}"
        )

    values = df[FEATURES].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(values).all():
        raise ValueError(
            f"Non-finite feature values in {file}"
        )

    labels = df["label"].to_numpy(
        dtype=np.int32
    )

    if not np.isin(
        labels,
        np.arange(NUM_CLASSES)
    ).all():

        raise ValueError(
            f"Invalid class labels in {file}"
        )

    return df


# ============================================================
# 5. LOAD TRAINING DATA
# ============================================================

print("\n[1/6] Loading training data...")

train_frames = []

train_files = get_parquet_files(TRAIN_DIR)

for file in train_files:

    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + METADATA
    ):

        df = validate_batch(
            batch.to_pandas(),
            file
        )

        # Verify source belongs to training partition
        sources = set(
            df["source_file"].astype(str)
        )

        if not sources.issubset(train_sources):
            raise ValueError(
                f"Non-training source detected in {file}"
            )

        train_frames.append(df)

train_df = pd.concat(
    train_frames,
    ignore_index=True
)

del train_frames

if train_df.empty:
    raise RuntimeError("Training dataset is empty")

# Verify category-to-label mapping
for category, group in train_df.groupby("category"):

    if group["label"].nunique() != 1:
        raise ValueError(
            f"Inconsistent labels for {category}"
        )

# Verify label mapping
observed = set(train_df["label"].unique())

if observed != set(range(NUM_CLASSES)):
    raise ValueError(
        f"Unexpected training labels: {observed}"
    )

print("Training rows:", f"{len(train_df):,}")

print(
    train_df["category"].value_counts().to_string()
)

# ============================================================
# 6. CREATE MEMORY-CONTROLLED VALIDATION SAMPLE
# ============================================================

print("\n[2/6] Sampling validation data...")

validation_files = get_parquet_files(VAL_DIR)

source_reservoirs = {}


def update_reservoir(source, chunk):

    if source not in source_reservoirs:

        source_reservoirs[source] = chunk.copy()

    else:

        combined = pd.concat(
            [
                source_reservoirs[source],
                chunk
            ],
            ignore_index=True
        )

        if len(combined) > MAX_ROWS_PER_SOURCE:

            combined = combined.sample(
                n=MAX_ROWS_PER_SOURCE,
                random_state=SEED
            )

        source_reservoirs[source] = combined


for file in validation_files:

    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=FEATURES + METADATA
    ):

        df = validate_batch(
            batch.to_pandas(),
            file
        )

        sources = df["source_file"].astype(str)

        if not set(sources).issubset(validation_sources):
            raise ValueError(
                f"Non-validation source detected: {file}"
            )

        df = df.copy()
        df["source_file"] = sources

        for source, group in df.groupby("source_file"):

            update_reservoir(
                source,
                group
            )

validation_df = pd.concat(
    source_reservoirs.values(),
    ignore_index=True
)

del source_reservoirs

# Category-wise cap
validation_parts = []

for category, group in validation_df.groupby("category"):

    if len(group) > MAX_ROWS_PER_CATEGORY:

        group = group.sample(
            n=MAX_ROWS_PER_CATEGORY,
            random_state=SEED
        )

    validation_parts.append(group)

validation_df = pd.concat(
    validation_parts,
    ignore_index=True
)

print("Validation rows:", f"{len(validation_df):,}")

print(
    validation_df["category"].value_counts().to_string()
)

# ============================================================
# 7. CONVERT TO NUMPY
# ============================================================

print("\n[3/6] Preparing model matrices...")

y_train = train_df["label"].to_numpy(
    dtype=np.int32
)

y_val = validation_df["label"].to_numpy(
    dtype=np.int32
)

# Square-root inverse-frequency class weighting
counts = np.bincount(
    y_train,
    minlength=NUM_CLASSES
)

weights = np.sqrt(
    len(y_train) /
    (NUM_CLASSES * counts)
)

weights = weights / weights.mean()

sample_weights = weights[y_train]

print("Class weights:", weights)

# ============================================================
# 8. MODEL TRAINING FUNCTION
# ============================================================

def create_model(device):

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
        n_jobs=4
    )


def train_experiment(name, selected_features):

    print("\n" + "-" * 75)
    print("RUNNING:", name)
    print("Feature count:", len(selected_features))
    print("-" * 75)

    X_train = train_df[
        selected_features
    ].to_numpy(dtype=np.float32)

    X_val = validation_df[
        selected_features
    ].to_numpy(dtype=np.float32)

    model = create_model(
        "cuda" if USE_GPU else "cpu"
    )

    start = time.perf_counter()

    actual_device = "cuda" if USE_GPU else "cpu"

    try:

        model.fit(
            X_train,
            y_train,

            sample_weight=sample_weights,

            eval_set=[
                (X_val, y_val)
            ],

            verbose=False
        )

    except Exception as error:

        if not (
            ALLOW_CPU_FALLBACK
            and USE_GPU
        ):
            raise

        print("GPU training failed:", str(error)[:500])
        print("Retrying with CPU...")

        actual_device = "cpu"

        model = create_model("cpu")

        model.fit(
            X_train,
            y_train,

            sample_weight=sample_weights,

            eval_set=[
                (X_val, y_val)
            ],

            verbose=False
        )

    training_seconds = (
        time.perf_counter() - start
    )

    # Validation predictions
    inference_start = time.perf_counter()

    probabilities = model.predict_proba(X_val)

    inference_seconds = (
        time.perf_counter() - inference_start
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    # Metrics
    accuracy = accuracy_score(
        y_val,
        predictions
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_val,
            predictions,
            labels=np.arange(NUM_CLASSES),
            zero_division=0
        )
    )

    supported = support > 0

    supported_macro_f1 = float(
        f1[supported].mean()
    )

    confusion = confusion_matrix(
        y_val,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    # Class-wise results
    class_results = {}

    for i, category in enumerate(CLASS_NAMES):

        class_results[category] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }

    # DDoS -> DoS error
    ddos_to_dos = (
        confusion[1, 2] / confusion[1].sum()
        if confusion[1].sum() else 0
    )

    # Web-based recall
    web_recall = float(recall[6])

    # Save model without overwriting original
    model_path = (
        MODEL_OUTPUT / f"{name}.json"
    )

    model.save_model(model_path)

    # Save experiment report
    result = {

        "experiment": name,

        "feature_count": len(selected_features),

        "removed_features": [
            f for f in FEATURES
            if f not in selected_features
        ],

        "device": actual_device,

        "training_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),

        "training_seconds": float(training_seconds),

        "validation_inference_seconds": float(
            inference_seconds
        ),

        "accuracy": float(accuracy),

        "macro_f1_supported_classes": (
            supported_macro_f1
        ),

        "ddos_to_dos_error_rate": float(
            ddos_to_dos
        ),

        "web_based_recall": web_recall,

        "class_metrics": class_results,

        "confusion_matrix": confusion.tolist(),

        "best_iteration": int(
            getattr(model, "best_iteration", 0)
        )
    }

    with open(
        REPORT_DIR / f"{name}_report.json",
        "w"
    ) as f:

        json.dump(result, f, indent=4)

    print("\nRESULTS")

    print("Accuracy:", round(accuracy, 4))
    print("Supported macro F1:", round(supported_macro_f1, 4))
    print("DDoS -> DoS error:", round(ddos_to_dos, 4))
    print("Web-based recall:", round(web_recall, 4))
    print("Training time:", round(training_seconds, 2), "seconds")
    print("Device:", actual_device)

    return result


# ============================================================
# 9. RUN ALL FIVE EXPERIMENTS
# ============================================================

print("\n[4/6] Running feature ablation experiments...")

results = []

for name, selected_features in EXPERIMENTS.items():

    result = train_experiment(
        name,
        selected_features
    )

    results.append(result)

# ============================================================
# 10. COMPARISON TABLE
# ============================================================

print("\n[5/6] Generating comparison table...")

comparison_rows = []

for result in results:

    comparison_rows.append({

        "experiment": result["experiment"],

        "feature_count": result["feature_count"],

        "accuracy": result["accuracy"],

        "macro_f1": result[
            "macro_f1_supported_classes"
        ],

        "ddos_to_dos_error": result[
            "ddos_to_dos_error_rate"
        ],

        "web_based_recall": result[
            "web_based_recall"
        ],

        "training_seconds": result[
            "training_seconds"
        ],

        "device": result["device"]
    })

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    REPORT_DIR / "ablation_comparison.csv",
    index=False
)

print("\n")
print(comparison_df.to_string(index=False))

# ============================================================
# 11. SELECT VALIDATION WINNER
# ============================================================

print("\n[6/6] Selecting validation candidate...")

# Selection is based primarily on supported-class macro F1.
# Ties are resolved by DDoS error, then Web recall.

winner = sorted(
    results,
    key=lambda x: (
        x["macro_f1_supported_classes"],
        -x["ddos_to_dos_error_rate"],
        x["web_based_recall"]
    ),
    reverse=True
)[0]

selection = {

    "selected_experiment": winner["experiment"],

    "selection_partition": "validation",

    "selection_metric": "supported_class_macro_f1",

    "selected_macro_f1": (
        winner["macro_f1_supported_classes"]
    ),

    "ddos_to_dos_error": (
        winner["ddos_to_dos_error_rate"]
    ),

    "web_based_recall": (
        winner["web_based_recall"]
    ),

    "warning": (
        "Validation winner only. "
        "Final independent test evaluation is still required."
    )
}

with open(
    REPORT_DIR / "validation_selection.json",
    "w"
) as f:

    json.dump(selection, f, indent=4)

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SENTINELOT FEATURE ABLATION COMPLETED")
print("=" * 75)

print("\nBASELINE:")

print(
    comparison_df[
        comparison_df["experiment"] == "A_baseline"
    ].to_string(index=False)
)

print("\nBEST VALIDATION CANDIDATE:")

print(winner["experiment"])

print(
    "Supported macro F1:",
    round(winner["macro_f1_supported_classes"], 4)
)

print(
    "DDoS -> DoS error:",
    round(winner["ddos_to_dos_error_rate"], 4)
)

print(
    "Web-based recall:",
    round(winner["web_based_recall"], 4)
)

print("\nOUTPUT DIRECTORY:")
print(REPORT_DIR)

print("\nOriginal trained models were not modified.")

print("\nSUCCESS")
