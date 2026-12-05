
from pathlib import Path
import importlib.util
import hashlib
import statistics
import time
import json
import os

import numpy as np
import pandas as pd
import psutil
import xgboost as xgb

# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

SCRIPTS = ROOT / "ml" / "scripts"
MODELS = ROOT / "ml" / "artifacts" / "models"

REPORTS = ROOT / "lab" / "performance" / "reports"

SAMPLE = (
    ROOT / "lab" / "performance" / "baseline"
    / "ml_benchmark_sample.parquet"
)

ORIGINAL = SCRIPTS / "23_live_hybrid_detector.py"
OPTIMIZED = SCRIPTS / "23_live_hybrid_detector_optimized.py"

BATCH_SIZES = [1, 10, 50, 100, 500, 1000]

WARMUPS = 3
REPEATS = 10
SEED = 42

REPORTS.mkdir(parents=True, exist_ok=True)

process = psutil.Process(os.getpid())

# =====================================================
# SAFETY CHECKS
# =====================================================

protected_files = [
    ORIGINAL,
    OPTIMIZED,
    MODELS / "sentinelot_xgboost.json",
    MODELS / "sentinelot_isolation_forest_bundle.joblib"
]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


hashes_before = {
    str(path): file_hash(path)
    for path in protected_files
}

# =====================================================
# LOAD EXISTING IMPLEMENTATIONS
# =====================================================

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


print("=" * 65)
print("SENTINELOT PRODUCTION A/B BENCHMARK")
print("=" * 65)

original_module = load_module(
    "original_detector", ORIGINAL
)

optimized_module = load_module(
    "optimized_detector", OPTIMIZED
)

original_models = original_module.load_models()
optimized_models = optimized_module.load_models()

features = original_models[2]
threshold = original_models[4]
rounds = original_models[5]

assert features == optimized_models[2]
assert threshold == optimized_models[4]
assert rounds == optimized_models[5]
assert len(features) == 38

# =====================================================
# LOAD BENCHMARK DATA
# =====================================================

df = pd.read_parquet(SAMPLE)

assert len(df) == 22000

X_all = (
    df[features]
    .astype(np.float32)
    .sample(frac=1, random_state=SEED)
    .reset_index(drop=True)
)

assert np.isfinite(X_all.to_numpy()).all()

print("\nDataset samples:", len(X_all))
print("Features:", len(features))
print("Boosting rounds:", rounds)
print("Anomaly threshold:", threshold)

# =====================================================
# ADAPTIVE CONFIGURATION
# =====================================================

def adaptive_config(batch_size):

    if batch_size <= 10:
        return 2, 1

    if batch_size <= 100:
        return 4, 1

    return 8, 2


# =====================================================
# INFERENCE FUNCTIONS
# =====================================================

def inference(X, models, optimized=False):

    booster, isolation, _, _, _, best_iteration = models

    if optimized:

        threads, workers = adaptive_config(len(X))

        booster.set_param({
            "nthread": threads
        })

        isolation.set_params(
            n_jobs=workers
        )

    data = xgb.DMatrix(X)

    probabilities = booster.predict(
        data,
        iteration_range=(0, best_iteration)
    )

    scores = isolation.score_samples(X)

    contributions = booster.predict(
        data,
        pred_contribs=True,
        iteration_range=(0, best_iteration),
        strict_shape=True
    )

    return probabilities, scores, contributions


# =====================================================
# PERFORMANCE MEASUREMENT
# =====================================================

def measure_once(X, models, optimized):

    cpu_before = process.cpu_times()
    ram_before = process.memory_info().rss

    start = time.perf_counter()

    outputs = inference(
        X, models, optimized
    )

    elapsed = time.perf_counter() - start

    cpu_after = process.cpu_times()
    ram_after = process.memory_info().rss

    cpu_seconds = (
        cpu_after.user + cpu_after.system
        - cpu_before.user - cpu_before.system
    )

    cpu_pct = (
        cpu_seconds / elapsed * 100
        if elapsed > 0 else 0
    )

    return {
        "latency_ms": elapsed * 1000,
        "cpu_pct": cpu_pct,
        "ram_before_mb": ram_before / 1024**2,
        "ram_after_mb": ram_after / 1024**2,
        "outputs": outputs
    }


def summarize(records, batch_size):

    times = [
        r["latency_ms"] for r in records
    ]

    median = statistics.median(times)

    return {
        "average_ms": statistics.mean(times),
        "median_ms": median,
        "p95_ms": float(np.percentile(times, 95)),
        "throughput_samples_sec": (
            batch_size * 1000 / median
        ),
        "average_process_cpu_pct": statistics.mean(
            r["cpu_pct"] for r in records
        ),
        "average_ram_before_mb": statistics.mean(
            r["ram_before_mb"] for r in records
        ),
        "average_ram_after_mb": statistics.mean(
            r["ram_after_mb"] for r in records
        )
    }


# =====================================================
# CONSISTENCY VALIDATION
# =====================================================

def compare_outputs(a, b):

    p1, s1, c1 = a
    p2, s2, c2 = b

    classes1 = np.argmax(p1, axis=1)
    classes2 = np.argmax(p2, axis=1)

    top1 = np.argsort(
        np.abs(c1[np.arange(len(p1)), classes1, :-1]),
        axis=1
    )[:, ::-1][:, :5]

    top2 = np.argsort(
        np.abs(c2[np.arange(len(p2)), classes2, :-1]),
        axis=1
    )[:, ::-1][:, :5]

    return {
        "predictions_consistent": bool(
            np.array_equal(classes1, classes2)
        ),
        "probabilities_consistent": bool(
            np.allclose(p1, p2, rtol=1e-6, atol=1e-7)
        ),
        "anomaly_scores_consistent": bool(
            np.allclose(s1, s2, rtol=1e-6, atol=1e-8)
        ),
        "anomaly_flags_consistent": bool(
            np.array_equal(
                s1 < threshold,
                s2 < threshold
            )
        ),
        "shap_consistent": bool(
            np.allclose(c1, c2, rtol=1e-6, atol=1e-7)
        ),
        "top5_features_consistent": bool(
            np.array_equal(top1, top2)
        )
    }


# =====================================================
# EXECUTE A/B BENCHMARK
# =====================================================

results = []

for batch_size in BATCH_SIZES:

    print("\n" + "-" * 65)
    print("BATCH SIZE:", batch_size)

    X = X_all.iloc[:batch_size].copy()

    threads, workers = adaptive_config(batch_size)

    # Warm up both configurations
    for _ in range(WARMUPS):

        inference(X, original_models, False)
        inference(X, optimized_models, True)

    original_records = []
    optimized_records = []

    consistency_checks = []

    for repeat in range(REPEATS):

        # Alternate execution order to reduce timing bias.
        if repeat % 2 == 0:

            a = measure_once(
                X, original_models, False
            )

            b = measure_once(
                X, optimized_models, True
            )

        else:

            b = measure_once(
                X, optimized_models, True
            )

            a = measure_once(
                X, original_models, False
            )

        consistency_checks.append(
            compare_outputs(
                a.pop("outputs"),
                b.pop("outputs")
            )
        )

        original_records.append(a)
        optimized_records.append(b)

    original_stats = summarize(
        original_records, batch_size
    )

    optimized_stats = summarize(
        optimized_records, batch_size
    )

    consistency = {
        key: all(
            check[key] for check in consistency_checks
        )
        for key in consistency_checks[0]
    }

    speedup = (
        original_stats["median_ms"]
        / optimized_stats["median_ms"]
    )

    reduction = (
        1 - optimized_stats["median_ms"]
        / original_stats["median_ms"]
    ) * 100

    row = {
        "batch_size": batch_size,
        "xgb_threads": threads,
        "isolation_workers": workers,
        "original_median_ms": original_stats["median_ms"],
        "optimized_median_ms": optimized_stats["median_ms"],
        "original_average_ms": original_stats["average_ms"],
        "optimized_average_ms": optimized_stats["average_ms"],
        "original_p95_ms": original_stats["p95_ms"],
        "optimized_p95_ms": optimized_stats["p95_ms"],
        "original_throughput": original_stats[
            "throughput_samples_sec"
        ],
        "optimized_throughput": optimized_stats[
            "throughput_samples_sec"
        ],
        "original_cpu_pct": original_stats[
            "average_process_cpu_pct"
        ],
        "optimized_cpu_pct": optimized_stats[
            "average_process_cpu_pct"
        ],
        "original_ram_mb": original_stats[
            "average_ram_after_mb"
        ],
        "optimized_ram_mb": optimized_stats[
            "average_ram_after_mb"
        ],
        "speedup": speedup,
        "latency_reduction_pct": reduction,
        **consistency
    }

    results.append(row)

    print(
        f"Original median: "
        f"{row['original_median_ms']:.3f} ms"
    )

    print(
        f"Optimized median: "
        f"{row['optimized_median_ms']:.3f} ms"
    )

    print(f"Speedup: {speedup:.3f}x")
    print(f"Latency reduction: {reduction:.2f}%")
    print("Consistency:", consistency)

# =====================================================
# FINAL SAFETY VERIFICATION
# =====================================================

hashes_after = {
    str(path): file_hash(path)
    for path in protected_files
}

files_unchanged = hashes_before == hashes_after

assert files_unchanged, "Protected file changed!"

consistency_fields = [
    "predictions_consistent",
    "probabilities_consistent",
    "anomaly_scores_consistent",
    "anomaly_flags_consistent",
    "shap_consistent",
    "top5_features_consistent"
]

all_consistent = all(
    row[field]
    for row in results
    for field in consistency_fields
)

# =====================================================
# SAVE REPORTS
# =====================================================

csv_path = REPORTS / "production_ab_benchmark.csv"
json_path = REPORTS / "production_ab_benchmark.json"

pd.DataFrame(results).to_csv(
    csv_path, index=False
)

report = {
    "benchmark": "SentinelOT Production A/B",
    "dataset_samples_available": len(X_all),
    "unique_samples_benchmarked": max(BATCH_SIZES),
    "features": len(features),
    "boosting_rounds": rounds,
    "anomaly_threshold": threshold,
    "warmups": WARMUPS,
    "repeats": REPEATS,
    "protected_files_unchanged": files_unchanged,
    "all_consistency_checks_passed": all_consistent,
    "production_deployment_performed": False,
    "automatic_ml_alerts_enabled": False,
    "results": results
}

json_path.write_text(
    json.dumps(report, indent=4, allow_nan=False),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("PRODUCTION A/B BENCHMARK COMPLETED")
print("=" * 65)

print(
    pd.DataFrame(results)[[
        "batch_size",
        "original_median_ms",
        "optimized_median_ms",
        "speedup",
        "latency_reduction_pct"
    ]].to_string(index=False)
)

print("\nAll consistency checks passed:", all_consistent)
print("Protected files unchanged:", files_unchanged)
print("CSV:", csv_path)
print("JSON:", json_path)

print("\nDatabase untouched.")
print("No API uploads performed.")
print("Production deployment not performed.")
print("Automatic ML alerts remain disabled.")

if not all_consistent:
    raise RuntimeError(
        "Consistency validation failed. "
        "Do not deploy experimental configuration."
    )
