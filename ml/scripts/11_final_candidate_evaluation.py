
from pathlib import Path
from collections import defaultdict
import json
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from pyarrow import parquet as pq

from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE_DIR / "dataset/processed/model_ready"
)

TEST_DIR = DATA_DIR / "test"

ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_DIR = ARTIFACT_DIR / "ablation_models"

MANIFEST_PATH = ARTIFACT_DIR / "split_manifest.csv"

FEATURE_SCHEMA_PATH = (
    ARTIFACT_DIR / "candidate_feature_schema.json"
)

EXPERIMENT_SCHEMA_PATH = (
    BASE_DIR /
    "reports/feature_ablation/experiment_feature_sets.json"
)

OUTPUT_DIR = (
    BASE_DIR / "reports/final_candidate_evaluation"
)

BATCH_SIZE = 25000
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

CANDIDATES = [
    "A_baseline",
    "D_aggregate_reduced",
    "E_combined"
]

# ============================================================
# 2. DIRECTORY SETUP
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

required_paths = [
    TEST_DIR,
    MODEL_DIR,
    MANIFEST_PATH,
    FEATURE_SCHEMA_PATH,
    EXPERIMENT_SCHEMA_PATH
]

for path in required_paths:

    if not path.exists():
        raise FileNotFoundError(path)

# ============================================================
# 3. LOAD SCHEMAS
# ============================================================

with open(FEATURE_SCHEMA_PATH) as f:
    base_schema = json.load(f)

with open(EXPERIMENT_SCHEMA_PATH) as f:
    experiment_schema = json.load(f)

BASE_FEATURES = base_schema["candidate_features"]

if len(BASE_FEATURES) != 38:
    raise ValueError(
        "Expected 38 original features"
    )

if "Number" in BASE_FEATURES:
    raise ValueError(
        "Number must not be included"
    )

EXPERIMENT_FEATURES = {}

for candidate in CANDIDATES:

    if candidate not in experiment_schema:
        raise ValueError(
            f"Missing schema for {candidate}"
        )

    features = experiment_schema[candidate]["features"]

    if not features:
        raise ValueError(
            f"Empty feature list: {candidate}"
        )

    if len(features) != len(set(features)):
        raise ValueError(
            f"Duplicate features: {candidate}"
        )

    if not set(features).issubset(set(BASE_FEATURES)):
        raise ValueError(
            f"Unexpected features in {candidate}"
        )

    if "Number" in features:
        raise ValueError(
            f"Number found in {candidate}"
        )

    EXPERIMENT_FEATURES[candidate] = features

# ============================================================
# 4. VERIFY SOURCE SEPARATION
# ============================================================

print("=" * 75)
print("SENTINELOT - FINAL CANDIDATE EVALUATION")
print("=" * 75)

print("\n[1/6] Checking source separation...")

manifest = pd.read_csv(MANIFEST_PATH)

required_manifest_columns = {
    "source_file",
    "split"
}

if not required_manifest_columns.issubset(
    manifest.columns
):
    raise ValueError(
        "Invalid split manifest"
    )

if manifest["source_file"].duplicated().any():
    raise ValueError(
        "Duplicate source entries in manifest"
    )

manifest["source_file"] = (
    manifest["source_file"].astype(str)
)

split_sources = {}

for split in ["train", "validation", "test"]:

    split_sources[split] = set(
        manifest.loc[
            manifest["split"].str.lower() == split,
            "source_file"
        ]
    )

    if not split_sources[split]:
        raise ValueError(
            f"No {split} sources in manifest"
        )

train_validation = (
    split_sources["train"] |
    split_sources["validation"]
)

if train_validation & split_sources["test"]:

    raise RuntimeError(
        "SOURCE LEAKAGE: test source overlaps with "
        "training or validation."
    )

if split_sources["train"] & split_sources["validation"]:

    raise RuntimeError(
        "Training and validation sources overlap."
    )

print("Training sources:", len(split_sources["train"]))
print("Validation sources:", len(split_sources["validation"]))
print("Test sources:", len(split_sources["test"]))

print("Source separation: PASSED")

# ============================================================
# 5. LOAD TEST FILES
# ============================================================

test_files = sorted(
    TEST_DIR.rglob("*.parquet")
)

if not test_files:
    raise FileNotFoundError(
        "No test Parquet files found"
    )

METADATA = [
    "label",
    "category",
    "attack_type",
    "source_file"
]

required_columns = BASE_FEATURES + METADATA

print("\nTest Parquet files:", len(test_files))

# ============================================================
# 6. LOAD CANDIDATE MODELS
# ============================================================

print("\n[2/6] Loading candidate models...")

models = {}

for candidate in CANDIDATES:

    model_path = (
        MODEL_DIR / f"{candidate}.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = xgb.XGBClassifier()

    model.load_model(model_path)

    # Evaluate using CPU to provide reproducible,
    # hardware-independent inference measurements.
    model.set_params(device="cpu")

    model_features = (
        EXPERIMENT_FEATURES[candidate]
    )

    booster_features = model.get_booster().num_features()

    if booster_features != len(model_features):

        raise ValueError(
            f"Feature count mismatch for {candidate}"
        )

    models[candidate] = model

    print(
        f"{candidate}: loaded "
        f"({len(model_features)} features)"
    )

# ============================================================
# 7. INITIALISE METRIC STORAGE
# ============================================================

stats = {}

for candidate in CANDIDATES:

    stats[candidate] = {

        "confusion": np.zeros(
            (NUM_CLASSES, NUM_CLASSES),
            dtype=np.int64
        ),

        "total_samples": 0,

        "prediction_seconds": [],

        "subtypes": defaultdict(
            lambda: {
                "total": 0,
                "correct": 0,
                "actual_category": None
            }
        )
    }

# ============================================================
# 8. BATCHED TEST EVALUATION
# ============================================================

print("\n[3/6] Evaluating untouched test partition...")

total_rows = 0
seen_sources = set()

for file_number, file in enumerate(test_files, start=1):

    print(
        f"\nProcessing file {file_number}/{len(test_files)}: "
        f"{file.name}"
    )

    parquet = pq.ParquetFile(file)

    available_columns = parquet.schema_arrow.names

    missing = (
        set(required_columns) -
        set(available_columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns in {file}: {missing}"
        )

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=required_columns
        ),
        start=1
    ):

        df = batch.to_pandas()

        if df.empty:
            continue

        if df[required_columns].isna().any().any():
            raise ValueError(
                f"Missing values found in {file}"
            )

        X_all = df[BASE_FEATURES].to_numpy(
            dtype=np.float32
        )

        if not np.isfinite(X_all).all():
            raise ValueError(
                f"Non-finite features in {file}"
            )

        y_true = df["label"].to_numpy(
            dtype=np.int32
        )

        if not np.isin(
            y_true,
            np.arange(NUM_CLASSES)
        ).all():
            raise ValueError(
                "Invalid labels found"
            )

        categories = (
            df["category"].astype(str).to_numpy()
        )

        # Validate label/category mapping
        for label_id, category in enumerate(CLASS_NAMES):

            mask = categories == category

            if mask.any():

                if not np.all(y_true[mask] == label_id):

                    raise ValueError(
                        f"Label mapping mismatch: {category}"
                    )

        sources = (
            df["source_file"].astype(str)
        )

        current_sources = set(sources)

        if not current_sources.issubset(
            split_sources["test"]
        ):

            raise RuntimeError(
                "Non-test source found in test Parquet"
            )

        seen_sources.update(current_sources)

        # Evaluate every candidate on the same batch
        for candidate in CANDIDATES:

            selected_features = (
                EXPERIMENT_FEATURES[candidate]
            )

            X = df[selected_features].to_numpy(
                dtype=np.float32
            )

            model = models[candidate]

            start = time.perf_counter()

            predictions = model.predict(X)

            elapsed = (
                time.perf_counter() - start
            )

            stats[candidate][
                "prediction_seconds"
            ].append(elapsed)

            predictions = np.asarray(
                predictions,
                dtype=np.int32
            )

            stats[candidate]["confusion"] += (
                confusion_matrix(
                    y_true,
                    predictions,
                    labels=np.arange(NUM_CLASSES)
                )
            )

            stats[candidate]["total_samples"] += len(df)

            # Subtype-level accuracy
            subtype_frame = pd.DataFrame({
                "attack_type": df[
                    "attack_type"
                ].astype(str).values,

                "category": categories,

                "actual": y_true,

                "predicted": predictions
            })

            subtype_frame["correct"] = (
                subtype_frame["actual"] ==
                subtype_frame["predicted"]
            )

            for subtype, group in subtype_frame.groupby(
                "attack_type"
            ):

                entry = stats[candidate]["subtypes"][subtype]

                entry["total"] += len(group)

                entry["correct"] += int(
                    group["correct"].sum()
                )

                actual_categories = (
                    group["category"].unique()
                )

                if len(actual_categories) == 1:

                    entry["actual_category"] = (
                        str(actual_categories[0])
                    )

        total_rows += len(df)

        if batch_number % 10 == 0:

            print(
                f"  Processed batches: {batch_number}, "
                f"rows so far: {total_rows:,}"
            )

# ============================================================
# 9. VERIFY COMPLETE TEST SOURCE COVERAGE
# ============================================================

print("\n[4/6] Verifying test source coverage...")

if seen_sources != split_sources["test"]:

    missing_sources = (
        split_sources["test"] - seen_sources
    )

    extra_sources = (
        seen_sources - split_sources["test"]
    )

    raise RuntimeError(
        "Test source coverage mismatch. "
        f"Missing: {len(missing_sources)}, "
        f"Extra: {len(extra_sources)}"
    )

print("Test rows:", f"{total_rows:,}")
print("Test sources represented:", len(seen_sources))
print("Test source coverage: PASSED")

# ============================================================
# 10. METRIC CALCULATION
# ============================================================

def calculate_metrics(confusion):

    support = confusion.sum(axis=1)

    tp = np.diag(confusion)

    fp = confusion.sum(axis=0) - tp

    fn = support - tp

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros(NUM_CLASSES, dtype=float),
        where=(tp + fp) != 0
    )

    recall = np.divide(
        tp,
        support,
        out=np.zeros(NUM_CLASSES, dtype=float),
        where=support != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(NUM_CLASSES, dtype=float),
        where=(precision + recall) != 0
    )

    supported = support > 0

    accuracy = (
        tp.sum() / support.sum()
        if support.sum() else 0
    )

    macro_f1 = (
        f1[supported].mean()
        if supported.any() else 0
    )

    macro_precision = (
        precision[supported].mean()
        if supported.any() else 0
    )

    macro_recall = (
        recall[supported].mean()
        if supported.any() else 0
    )

    weighted_f1 = (
        np.average(
            f1[supported],
            weights=support[supported]
        )
        if supported.any() else 0
    )

    per_class = {}

    for i, name in enumerate(CLASS_NAMES):

        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }

    # DDoS is index 1; DoS is index 2
    ddos_to_dos_error = (
        confusion[1, 2] / support[1]
        if support[1] else 0
    )

    # Web-based is index 6
    web_recall = float(recall[6])

    # Reconnaissance is index 4
    reconnaissance_recall = float(recall[4])

    # Benign false-positive rate
    benign_false_positive_rate = (
        confusion[0, 1:].sum() / support[0]
        if support[0] else 0
    )

    return {

        "accuracy": float(accuracy),

        "macro_f1_supported": float(macro_f1),

        "macro_precision_supported": float(
            macro_precision
        ),

        "macro_recall_supported": float(
            macro_recall
        ),

        "weighted_f1": float(weighted_f1),

        "ddos_to_dos_error_rate": float(
            ddos_to_dos_error
        ),

        "web_based_recall": web_recall,

        "reconnaissance_recall": (
            reconnaissance_recall
        ),

        "benign_false_positive_rate": float(
            benign_false_positive_rate
        ),

        "per_class": per_class,

        "confusion_matrix": confusion.tolist()
    }


# ============================================================
# 11. BUILD REPORTS
# ============================================================

print("\n[5/6] Creating candidate reports...")

comparison_rows = []
final_reports = {}

for candidate in CANDIDATES:

    candidate_stats = stats[candidate]

    confusion = candidate_stats["confusion"]

    metrics = calculate_metrics(confusion)

    times = np.asarray(
        candidate_stats["prediction_seconds"],
        dtype=np.float64
    )

    total_inference_time = float(times.sum())

    throughput = (
        candidate_stats["total_samples"] /
        total_inference_time
        if total_inference_time > 0 else 0
    )

    mean_batch_ms = (
        float(times.mean() * 1000)
        if len(times) else 0
    )

    p95_batch_ms = (
        float(np.percentile(times, 95) * 1000)
        if len(times) else 0
    )

    subtype_metrics = {}

    for subtype, values in (
        candidate_stats["subtypes"].items()
    ):

        subtype_metrics[subtype] = {

            "actual_category": values["actual_category"],

            "samples": int(values["total"]),

            "correct": int(values["correct"]),

            "accuracy": (
                float(
                    values["correct"] / values["total"]
                )
                if values["total"] else 0
            )
        }

    report = {

        "candidate": candidate,

        "evaluation_partition": "untouched_test",

        "features": EXPERIMENT_FEATURES[candidate],

        "feature_count": len(
            EXPERIMENT_FEATURES[candidate]
        ),

        "test_samples": int(
            candidate_stats["total_samples"]
        ),

        "test_sources": len(seen_sources),

        "metrics": metrics,

        "inference": {

            "device": "cpu",

            "total_inference_seconds": (
                total_inference_time
            ),

            "mean_batch_latency_ms": mean_batch_ms,

            "p95_batch_latency_ms": p95_batch_ms,

            "throughput_rows_per_second": float(
                throughput
            ),

            "batch_size": BATCH_SIZE
        },

        "attack_subtypes": subtype_metrics
    }

    final_reports[candidate] = report

    with open(
        OUTPUT_DIR / f"{candidate}_test_report.json",
        "w"
    ) as f:

        json.dump(report, f, indent=4)

    # Confusion matrix CSV
    pd.DataFrame(
        confusion,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR /
        f"{candidate}_confusion_matrix.csv"
    )

    # Normalised confusion matrix CSV
    support = confusion.sum(axis=1, keepdims=True)

    normalised = np.divide(
        confusion,
        support,
        out=np.zeros_like(
            confusion,
            dtype=np.float64
        ),
        where=support != 0
    )

    pd.DataFrame(
        normalised,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR /
        f"{candidate}_normalised_confusion.csv"
    )

    # Subtype report
    pd.DataFrame([
        {
            "attack_type": subtype,
            **values
        }
        for subtype, values in subtype_metrics.items()
    ]).to_csv(
        OUTPUT_DIR /
        f"{candidate}_subtype_metrics.csv",
        index=False
    )

    comparison_rows.append({

        "candidate": candidate,

        "feature_count": report["feature_count"],

        "test_samples": report["test_samples"],

        "accuracy": metrics["accuracy"],

        "macro_f1": metrics["macro_f1_supported"],

        "weighted_f1": metrics["weighted_f1"],

        "ddos_to_dos_error": (
            metrics["ddos_to_dos_error_rate"]
        ),

        "web_based_recall": (
            metrics["web_based_recall"]
        ),

        "reconnaissance_recall": (
            metrics["reconnaissance_recall"]
        ),

        "benign_fpr": (
            metrics["benign_false_positive_rate"]
        ),

        "throughput_rows_per_second": throughput,

        "mean_batch_latency_ms": mean_batch_ms,

        "p95_batch_latency_ms": p95_batch_ms
    })

# ============================================================
# 12. FINAL COMPARISON
# ============================================================

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    OUTPUT_DIR / "final_candidate_comparison.csv",
    index=False
)

# ============================================================
# 13. VALIDATION WINNER VS TEST PERFORMANCE
# ============================================================

with open(
    BASE_DIR /
    "reports/feature_ablation/validation_selection.json"
) as f:

    validation_selection = json.load(f)

validation_winner = (
    validation_selection["selected_experiment"]
)

test_best = comparison_df.sort_values(
    [
        "macro_f1",
        "ddos_to_dos_error",
        "web_based_recall"
    ],
    ascending=[False, True, False]
).iloc[0]["candidate"]

summary = {

    "dataset": "CICIoT2023",

    "test_partition": "original untouched test",

    "source_leakage_check": "PASSED",

    "test_source_count": len(seen_sources),

    "test_sample_count": total_rows,

    "validation_selected_candidate": validation_winner,

    "highest_test_macro_f1_candidate": test_best,

    "candidates": final_reports,

    "warning": (
        "Test results are final evaluation evidence. "
        "Do not use them to tune model parameters, "
        "features or thresholds."
    )
}

with open(
    OUTPUT_DIR / "final_evaluation_summary.json",
    "w"
) as f:

    json.dump(summary, f, indent=4)

# ============================================================
# 14. FINAL RESULTS
# ============================================================

print("\n[6/6] Evaluation completed")

print("\n" + "=" * 75)
print("SENTINELOT - FINAL CANDIDATE COMPARISON")
print("=" * 75)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)

print("\nValidation selected:", validation_winner)

print("Highest test macro F1:", test_best)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nOriginal models and datasets were not modified.")

print("\nSUCCESS")
