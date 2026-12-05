
from pathlib import Path
from collections import defaultdict
import json
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from pyarrow import parquet as pq
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset/processed/model_ready"

VALIDATION_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"

MODEL_DIR = BASE_DIR / "artifacts/models"

REPORT_DIR = BASE_DIR / "reports/model_diagnostics"
GRAPH_DIR = REPORT_DIR / "graphs"

SCHEMA_PATH = (
    BASE_DIR / "artifacts/candidate_feature_schema.json"
)

XGB_PATH = MODEL_DIR / "sentinelot_xgboost.json"

IF_PATH = (
    MODEL_DIR / "sentinelot_isolation_forest_bundle.joblib"
)

SEED = 42
BATCH_SIZE = 25000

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

NUM_CLASSES = len(CLASS_NAMES)

THRESHOLD_TARGETS = [0.01, 0.02, 0.05]

MAX_SUBTYPE_ROWS = 100000
MAX_DISTRIBUTION_ROWS = 5000

# ============================================================
# 2. CREATE DIRECTORIES
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

for path in [
    VALIDATION_DIR,
    TEST_DIR,
    XGB_PATH,
    IF_PATH,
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
        "Number must not be included in model features"
    )

REQUIRED_COLUMNS = FEATURES + [
    "label",
    "category",
    "attack_type",
    "source_file"
]

print("=" * 70)
print("SENTINELOT - MODEL DIAGNOSTICS")
print("=" * 70)

# ============================================================
# 3. LOAD MODELS
# ============================================================

print("\nLoading trained models...")

xgb_model = xgb.XGBClassifier()

xgb_model.load_model(XGB_PATH)

if_bundle = joblib.load(IF_PATH)

if isinstance(if_bundle, dict):
    isolation_forest = if_bundle["model"]
    old_threshold = if_bundle.get("anomaly_threshold")
else:
    isolation_forest = if_bundle
    old_threshold = None

print("XGBoost loaded.")
print("Isolation Forest loaded.")
print("Features:", len(FEATURES))

# ============================================================
# 4. PARQUET BATCH READER
# ============================================================

def get_files(directory):
    files = sorted(directory.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(directory)

    return files


def read_batches(files):

    for file in files:

        parquet_file = pq.ParquetFile(file)

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=REQUIRED_COLUMNS
        ):

            df = batch.to_pandas()

            if df.empty:
                continue

            missing = (
                set(REQUIRED_COLUMNS) - set(df.columns)
            )

            if missing:
                raise ValueError(
                    f"Missing columns in {file}: {missing}"
                )

            X = df[FEATURES].to_numpy(
                dtype=np.float32
            )

            if not np.isfinite(X).all():
                raise ValueError(
                    f"Invalid feature values in {file}"
                )

            labels = df["label"].to_numpy(
                dtype=np.int32
            )

            if not np.isin(
                labels,
                np.arange(NUM_CLASSES)
            ).all():
                raise ValueError(
                    f"Invalid labels in {file}"
                )

            yield df


validation_files = get_files(VALIDATION_DIR)
test_files = get_files(TEST_DIR)

print("\nValidation files:", len(validation_files))
print("Test files:", len(test_files))

# ============================================================
# 5. XGBOOST FEATURE IMPORTANCE
# ============================================================

print("\n[1/7] Analysing XGBoost feature importance...")

importance_values = xgb_model.feature_importances_

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": importance_values
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

importance_df.to_csv(
    REPORT_DIR / "xgboost_feature_importance.csv",
    index=False
)

top_features = importance_df.head(20)

plt.figure(figsize=(12, 9))

sns.barplot(
    data=top_features,
    x="importance",
    y="feature"
)

plt.title("SentinelOT - XGBoost Top 20 Features")
plt.xlabel("Feature Importance")
plt.ylabel("Network Feature")
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "xgboost_feature_importance.png",
    dpi=180
)

plt.close()

print("\nTop 15 features:")

print(
    importance_df.head(15).to_string(index=False)
)

# ============================================================
# 6. TEST SET XGBOOST DIAGNOSTICS
# ============================================================

print("\n[2/7] Evaluating XGBoost on test data...")

xgb_cm = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.int64
)

subtype_counts = defaultdict(
    lambda: {
        "correct": 0,
        "total": 0
    }
)

category_counts = defaultdict(
    lambda: {
        "correct": 0,
        "total": 0
    }
)

prediction_seconds = []
test_total = 0

for df in read_batches(test_files):

    X = df[FEATURES].astype(np.float32)
    y = df["label"].to_numpy(dtype=np.int32)

    start = time.perf_counter()

    predictions = xgb_model.predict(X)

    prediction_seconds.append(
        time.perf_counter() - start
    )

    xgb_cm += confusion_matrix(
        y,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    test_total += len(df)

    # Attack subtype analysis
    temporary = pd.DataFrame({
        "attack_type": df["attack_type"].astype(str).values,
        "actual": y,
        "predicted": predictions
    })

    temporary["correct"] = (
        temporary["actual"] ==
        temporary["predicted"]
    )

    for attack_type, group in temporary.groupby(
        "attack_type"
    ):

        subtype_counts[attack_type]["total"] += len(group)

        subtype_counts[attack_type]["correct"] += int(
            group["correct"].sum()
        )

    # Category analysis
    for category, group in temporary.groupby(
        "actual"
    ):

        category_counts[int(category)]["total"] += len(group)

        category_counts[int(category)]["correct"] += int(
            group["correct"].sum()
        )

# ============================================================
# 7. CONFUSION MATRIX GRAPHS
# ============================================================

print("\n[3/7] Generating confusion matrices...")

row_totals = xgb_cm.sum(axis=1, keepdims=True)

normalised_cm = np.divide(
    xgb_cm,
    row_totals,
    out=np.zeros_like(xgb_cm, dtype=float),
    where=row_totals != 0
)

pd.DataFrame(
    xgb_cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    REPORT_DIR / "xgboost_confusion_counts.csv"
)

pd.DataFrame(
    normalised_cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    REPORT_DIR / "xgboost_confusion_normalised.csv"
)

plt.figure(figsize=(12, 10))

sns.heatmap(
    normalised_cm,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("XGBoost - Normalised Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "xgboost_normalised_confusion.png",
    dpi=180
)

plt.close()

# ============================================================
# 8. CLASS-WISE METRICS
# ============================================================

precision, recall, f1, support = (
    precision_recall_fscore_support(
        np.repeat(
            np.arange(NUM_CLASSES),
            xgb_cm.sum(axis=1)
        ),
        np.concatenate([
            np.repeat(i, xgb_cm[i, j])
            for i in range(NUM_CLASSES)
            for j in range(NUM_CLASSES)
        ]) if False else np.array([]),
        zero_division=0
    )
) if False else (None, None, None, None)

class_metrics = []

for i, category in enumerate(CLASS_NAMES):

    tp = xgb_cm[i, i]
    fp = xgb_cm[:, i].sum() - tp
    fn = xgb_cm[i, :].sum() - tp

    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0

    f = (
        2 * p * r / (p + r)
        if p + r else 0
    )

    class_metrics.append({
        "category": category,
        "precision": p,
        "recall": r,
        "f1_score": f,
        "support": int(xgb_cm[i].sum())
    })

metrics_df = pd.DataFrame(class_metrics)

metrics_df.to_csv(
    REPORT_DIR / "xgboost_class_metrics.csv",
    index=False
)

supported = metrics_df[
    metrics_df["support"] > 0
]

supported_macro_f1 = supported["f1_score"].mean()

print("\nSupported-class macro F1:",
      round(supported_macro_f1, 4))

# ============================================================
# 9. DDoS VS DoS FEATURE ANALYSIS
# ============================================================

print("\n[4/7] Analysing DDoS versus DoS...")

top_important_features = (
    importance_df.head(12)["feature"].tolist()
)

distribution_reservoirs = {
    "DDoS": [],
    "DoS": []
}

rng = np.random.default_rng(SEED)

for df in read_batches(test_files):

    subset = df[
        df["category"].isin(["DDoS", "DoS"])
    ]

    for category in ["DDoS", "DoS"]:

        group = subset[
            subset["category"] == category
        ]

        if group.empty:
            continue

        selected = group[
            top_important_features
        ].copy()

        distribution_reservoirs[category].append(
            selected
        )

# Limit memory for visualization
distribution_frames = []

for category, frames in distribution_reservoirs.items():

    if not frames:
        continue

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    if len(combined) > MAX_DISTRIBUTION_ROWS:
        combined = combined.sample(
            n=MAX_DISTRIBUTION_ROWS,
            random_state=SEED
        )

    combined["category"] = category

    distribution_frames.append(combined)

distribution_df = pd.concat(
    distribution_frames,
    ignore_index=True
)

distribution_df.to_csv(
    REPORT_DIR / "ddos_dos_feature_sample.csv",
    index=False
)

for feature in top_important_features:

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=distribution_df,
        x="category",
        y=feature
    )

    plt.title(
        f"DDoS vs DoS - {feature}"
    )

    plt.tight_layout()

    safe_name = (
        feature.replace(" ", "_")
        .replace("/", "_")
    )

    plt.savefig(
        GRAPH_DIR / f"ddos_dos_{safe_name}.png",
        dpi=150
    )

    plt.close()

# ============================================================
# 10. WEB-BASED ATTACK SUBTYPE ANALYSIS
# ============================================================

print("\n[5/7] Analysing Web-based attack subtypes...")

web_df = metrics_df[
    metrics_df["category"] == "Web-based"
]

web_subtypes = pd.DataFrame([
    {
        "attack_type": attack_type,
        "samples": values["total"],
        "correct": values["correct"],
        "accuracy": (
            values["correct"] / values["total"]
            if values["total"] else 0
        )
    }
    for attack_type, values in subtype_counts.items()
    if values["total"] > 0
])

web_subtypes = web_subtypes[
    web_subtypes["attack_type"].str.lower().str.contains(
        "sql|xss|injection|upload|web|brute",
        regex=True
    )
]

web_subtypes.to_csv(
    REPORT_DIR / "web_attack_subtype_performance.csv",
    index=False
)

print("\nWeb-based subtype results:")

print(web_subtypes.to_string(index=False))

# ============================================================
# 11. ISOLATION FOREST VALIDATION THRESHOLDS
# ============================================================

print("\n[6/7] Calibrating Isolation Forest thresholds...")

benign_validation_scores = []

for df in read_batches(validation_files):

    benign = df[
        df["category"] == "Benign"
    ]

    if benign.empty:
        continue

    scores = isolation_forest.score_samples(
        benign[FEATURES].astype(np.float32)
    )

    benign_validation_scores.extend(
        scores.tolist()
    )

if not benign_validation_scores:
    raise RuntimeError(
        "No benign validation samples available"
    )

benign_validation_scores = np.asarray(
    benign_validation_scores
)

thresholds = {}

for target_fpr in THRESHOLD_TARGETS:

    thresholds[target_fpr] = float(
        np.quantile(
            benign_validation_scores,
            target_fpr
        )
    )

# ============================================================
# 12. ISOLATION FOREST TEST EVALUATION
# ============================================================

print("\nEvaluating thresholds on test data...")

test_scores = []
test_labels = []

if_prediction_seconds = []

for df in read_batches(test_files):

    X = df[FEATURES].astype(np.float32)

    labels = (
        df["category"].to_numpy() != "Benign"
    ).astype(np.int32)

    start = time.perf_counter()

    scores = isolation_forest.score_samples(X)

    if_prediction_seconds.append(
        time.perf_counter() - start
    )

    test_scores.extend(scores.tolist())
    test_labels.extend(labels.tolist())

test_scores = np.asarray(
    test_scores,
    dtype=np.float32
)

test_labels = np.asarray(
    test_labels,
    dtype=np.int8
)

threshold_results = []

for target_fpr, threshold in thresholds.items():

    predictions = (
        test_scores < threshold
    ).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(
        test_labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall else 0
    )

    actual_fpr = (
        fp / (fp + tn)
        if fp + tn else 0
    )

    threshold_results.append({
        "target_validation_fpr": target_fpr,
        "threshold": threshold,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "test_fpr": actual_fpr,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn)
    })

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df.to_csv(
    REPORT_DIR / "isolation_forest_threshold_analysis.csv",
    index=False
)

# ROC-AUC and AP are threshold-independent
roc_auc = roc_auc_score(
    test_labels,
    -test_scores
)

average_precision = average_precision_score(
    test_labels,
    -test_scores
)

# Threshold comparison graph
plt.figure(figsize=(9, 5))

sns.lineplot(
    data=threshold_df,
    x="test_fpr",
    y="test_recall",
    marker="o"
)

plt.title(
    "Isolation Forest - Test Recall vs False Positive Rate"
)

plt.xlabel("Test False Positive Rate")
plt.ylabel("Test Recall")
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "isolation_forest_threshold_comparison.png",
    dpi=180
)

plt.close()

# ============================================================
# 13. INFERENCE BENCHMARK
# ============================================================

print("\n[7/7] Preparing inference benchmarks...")

def benchmark_summary(times):

    values = np.asarray(times)

    return {
        "batch_count": int(len(values)),
        "mean_batch_seconds": float(values.mean()),
        "p95_batch_seconds": float(
            np.percentile(values, 95)
        )
    }


# ============================================================
# 14. SAVE FINAL DIAGNOSTIC REPORT
# ============================================================

report = {
    "dataset": "CICIoT2023",
    "test_samples": int(len(test_labels)),
    "feature_count": len(FEATURES),

    "xgboost": {
        "supported_class_macro_f1": float(
            supported_macro_f1
        ),
        "class_metrics": class_metrics,
        "top_20_features": (
            importance_df.head(20).to_dict(
                orient="records"
            )
        ),
        "confusion_matrix": xgb_cm.tolist(),
        "inference": benchmark_summary(
            prediction_seconds
        )
    },

    "isolation_forest": {
        "roc_auc": float(roc_auc),
        "average_precision": float(average_precision),
        "validation_benign_samples": int(
            len(benign_validation_scores)
        ),
        "threshold_analysis": threshold_results,
        "inference": benchmark_summary(
            if_prediction_seconds
        )
    },

    "evaluation_notes": [
        "Thresholds calibrated using benign validation data.",
        "Test data was not used for threshold selection.",
        "BruteForce test support may be zero.",
        "Results are dataset-based, not live-network performance."
    ]
}

with open(
    REPORT_DIR / "diagnostics_summary.json",
    "w"
) as f:

    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("SENTINELOT DIAGNOSTICS COMPLETED")
print("=" * 70)

print("\nSUPPORTED CLASS MACRO F1:",
      round(supported_macro_f1, 4))

print("ISOLATION FOREST ROC-AUC:",
      round(roc_auc, 4))

print("ISOLATION FOREST AP:",
      round(average_precision, 4))

print("\nTOP FEATURES")

print(
    importance_df.head(10).to_string(index=False)
)

print("\nTHRESHOLD RESULTS")

print(
    threshold_df.to_string(index=False)
)

print("\nOUTPUT DIRECTORY:")
print(REPORT_DIR)

print("\nSUCCESS")
