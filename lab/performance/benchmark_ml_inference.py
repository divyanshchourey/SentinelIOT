
from pathlib import Path
import json
import time
import statistics

import joblib
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml" / "dataset" / "processed" / "model_ready" / "test"
MODEL_DIR = ROOT / "ml" / "artifacts" / "models"
SCHEMA_FILE = ROOT / "ml" / "artifacts" / "candidate_feature_schema.json"

REPORT_DIR = ROOT / "lab" / "performance" / "reports"
PLOT_DIR = ROOT / "lab" / "performance" / "plots"
BASELINE_DIR = ROOT / "lab" / "performance" / "baseline"

for directory in [REPORT_DIR, PLOT_DIR, BASELINE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MAX_PER_FILE = 500
MAX_PER_CATEGORY = 5000
RANDOM_SEED = 42

BATCH_SIZES = [1, 10, 100, 500, 1000]
REPEATS = 7
WARMUPS = 3

process = psutil.Process()


# =========================================================
# LOAD FEATURE SCHEMA
# =========================================================

with open(SCHEMA_FILE, encoding="utf-8") as f:
    schema = json.load(f)

FEATURES = schema["candidate_features"]

assert len(FEATURES) == 38

print("=" * 65)
print("SENTINELOT ML INFERENCE PERFORMANCE BENCHMARK")
print("=" * 65)

print("Features:", len(FEATURES))
print("Test directory:", DATA_DIR)


# =========================================================
# LOAD EXISTING PRODUCTION MODELS
# =========================================================

print("\nLOADING EXISTING MODELS")

booster = xgb.Booster()
booster.load_model(
    str(MODEL_DIR / "sentinelot_xgboost.json")
)

booster.set_param({"device": "cpu"})

bundle = joblib.load(
    MODEL_DIR / "sentinelot_isolation_forest_bundle.joblib"
)

isolation = bundle["model"]
threshold = float(bundle["anomaly_threshold"])

best_iteration = int(
    booster.attr("best_iteration")
) + 1

assert booster.num_features() == 38
assert booster.feature_names == FEATURES
assert isolation.n_features_in_ == 38
assert list(isolation.feature_names_in_) == FEATURES

print("XGBoost loaded.")
print("Isolation Forest loaded.")
print("Production XGBoost rounds:", best_iteration)
print("Original Isolation threshold:", threshold)


# =========================================================
# BUILD MEMORY-SAFE STRATIFIED SAMPLE
# =========================================================

print("\nBUILDING STRATIFIED BENCHMARK SAMPLE")

files = sorted(DATA_DIR.rglob("*.parquet"))

if not files:
    raise RuntimeError("No test Parquet files found.")

sample_parts = []

for index, file in enumerate(files, 1):

    df = pd.read_parquet(
        file,
        columns=FEATURES + ["category", "label"]
    )

    if df.empty:
        continue

    if not np.isfinite(
        df[FEATURES].to_numpy(dtype=np.float32)
    ).all():
        raise ValueError(f"Invalid features in {file.name}")

    n = min(MAX_PER_FILE, len(df))

    part = df.sample(
        n=n,
        random_state=RANDOM_SEED
    )

    sample_parts.append(part)

    if index % 20 == 0:
        print(f"Processed {index}/{len(files)} files")

combined = pd.concat(
    sample_parts,
    ignore_index=True
)

balanced_parts = []

for category, group in combined.groupby("category"):

    n = min(MAX_PER_CATEGORY, len(group))

    balanced_parts.append(
        group.sample(
            n=n,
            random_state=RANDOM_SEED
        )
    )

dataset = pd.concat(
    balanced_parts,
    ignore_index=True
)

dataset = dataset.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

X = dataset[FEATURES].astype(np.float32)

assert list(X.columns) == FEATURES
assert np.isfinite(X.to_numpy()).all()

sample_path = BASELINE_DIR / "ml_benchmark_sample.parquet"

dataset.to_parquet(
    sample_path,
    index=False
)

print("\nSAMPLE SUMMARY")
print("Total samples:", len(dataset))
print("Categories:", dataset["category"].nunique())
print("\nCategory distribution:")
print(dataset["category"].value_counts().to_string())
print("\nSample saved:", sample_path)


# =========================================================
# INFERENCE FUNCTIONS
# =========================================================

def xgboost_inference(batch):

    matrix = xgb.DMatrix(batch)

    return booster.predict(
        matrix,
        iteration_range=(0, best_iteration)
    )


def isolation_inference(batch):

    return isolation.score_samples(batch)


def hybrid_inference(batch):

    probabilities = xgboost_inference(batch)
    anomaly_scores = isolation_inference(batch)

    return probabilities, anomaly_scores


# =========================================================
# BENCHMARK
# =========================================================

print("\nSTARTING INFERENCE BENCHMARK")

results = []

for batch_size in BATCH_SIZES:

    if len(X) < batch_size:
        continue

    batch = X.iloc[:batch_size].copy()

    print(f"\nBatch size: {batch_size}")

    functions = {
        "XGBoost": xgboost_inference,
        "Isolation Forest": isolation_inference,
        "Hybrid Sequential": hybrid_inference
    }

    for model_name, function in functions.items():

        for _ in range(WARMUPS):
            function(batch)

        timings = []
        cpu_samples = []

        for _ in range(REPEATS):

            process.cpu_percent(interval=None)

            memory_before = process.memory_info().rss

            start = time.perf_counter()

            output = function(batch)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            cpu = process.cpu_percent(interval=None)

            memory_after = process.memory_info().rss

            timings.append(elapsed)
            cpu_samples.append(cpu)

            del output

        avg_ms = statistics.mean(timings)

        results.append({
            "model": model_name,
            "batch_size": batch_size,
            "repeats": REPEATS,
            "average_ms": avg_ms,
            "median_ms": statistics.median(timings),
            "minimum_ms": min(timings),
            "maximum_ms": max(timings),
            "p95_ms": float(np.percentile(timings, 95)),
            "throughput_samples_sec": (
                batch_size / (avg_ms / 1000)
            ),
            "average_process_cpu_pct": (
                statistics.mean(cpu_samples)
            ),
            "process_ram_before_mb": (
                memory_before / 1024**2
            ),
            "process_ram_after_mb": (
                memory_after / 1024**2
            )
        })

        print(
            f"{model_name}: "
            f"{avg_ms:.3f} ms | "
            f"{batch_size / (avg_ms / 1000):.2f} samples/sec"
        )


# =========================================================
# SAVE REPORTS
# =========================================================

report = pd.DataFrame(results)

csv_path = REPORT_DIR / "ml_inference_benchmark.csv"

report.to_csv(
    csv_path,
    index=False
)

summary = {
    "benchmark": "SentinelOT ML Inference",
    "timestamp": pd.Timestamp.now().isoformat(),
    "dataset_files": len(files),
    "sample_count": len(dataset),
    "feature_count": len(FEATURES),
    "production_xgboost_rounds": best_iteration,
    "isolation_threshold": threshold,
    "random_seed": RANDOM_SEED,
    "warmups": WARMUPS,
    "repeats": REPEATS,
    "models_modified": False,
    "threshold_modified": False,
    "automatic_alerts_enabled": False,
    "results": results
}

json_path = REPORT_DIR / "ml_inference_benchmark.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)


# =========================================================
# VISUALIZATIONS
# =========================================================

for metric, ylabel, filename in [
    ("average_ms", "Latency (ms)", "inference_latency.png"),
    (
        "throughput_samples_sec",
        "Samples per second",
        "inference_throughput.png"
    )
]:

    plt.figure(figsize=(10, 6))

    for name, group in report.groupby("model"):

        plt.plot(
            group["batch_size"],
            group[metric],
            marker="o",
            label=name
        )

    plt.xlabel("Batch size")
    plt.ylabel(ylabel)
    plt.title(f"SentinelOT - {ylabel}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=150
    )

    plt.close()


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 65)
print("BENCHMARK COMPLETED")
print("=" * 65)

print("\nRESULTS:")
print(
    report[
        [
            "model",
            "batch_size",
            "average_ms",
            "throughput_samples_sec"
        ]
    ].to_string(index=False)
)

print("\nCSV:", csv_path)
print("JSON:", json_path)
print("Plots:", PLOT_DIR)

print("\nProduction models unchanged.")
print("Production threshold unchanged.")
print("Database untouched.")
print("Automatic ML alerts remain disabled.")
