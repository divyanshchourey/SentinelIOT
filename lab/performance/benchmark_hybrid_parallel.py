import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import concurrent.futures

from pathlib import Path

ROOT = Path.cwd()
ARTIFACTS = ROOT / "ml" / "artifacts"
MODELS = ARTIFACTS / "models"
PERF = ROOT / "lab" / "performance"
REPORTS = PERF / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SENTINELOT HYBRID INFERENCE OPTIMIZATION")
print("=" * 65)

# Load feature schema
schema = json.loads(
    (ARTIFACTS / "candidate_feature_schema.json").read_text()
)
FEATURES = schema["candidate_features"]

# Load existing production models
booster = xgb.Booster()
booster.load_model(
    str(MODELS / "sentinelot_xgboost.json")
)

bundle = joblib.load(
    MODELS / "sentinelot_isolation_forest_bundle.joblib"
)

isolation = bundle["model"]
threshold = float(bundle["anomaly_threshold"])

best_iteration = int(
    booster.attr("best_iteration")
) + 1

assert len(FEATURES) == 38
assert booster.feature_names == FEATURES
assert list(isolation.feature_names_in_) == FEATURES

# Load benchmark dataset
df = pd.read_parquet(
    PERF / "baseline" / "ml_benchmark_sample.parquet"
)

X = df[FEATURES].astype(np.float32)

assert np.isfinite(X.to_numpy()).all()

print("Samples:", len(X))
print("Features:", len(FEATURES))
print("Boosting rounds:", best_iteration)
print("Isolation threshold:", threshold)

BATCHES = [1, 10, 100, 500, 1000]
REPEATS = 7
WARMUPS = 2

# XGBoost threads and Isolation Forest workers
CONFIGS = [
    (1, 1),
    (2, 1),
    (4, 1),
    (8, 1),
    (8, 2),
    (8, 4),
    (16, 2),
    (28, 2)
]

results = []

def xgb_work(matrix):
    probabilities = booster.predict(
        matrix,
        iteration_range=(0, best_iteration)
    )

    contributions = booster.predict(
        matrix,
        pred_contribs=True,
        iteration_range=(0, best_iteration),
        strict_shape=True
    )

    return probabilities, contributions


def isolation_work(batch):
    return isolation.score_samples(batch)


def verify_results(reference, candidate, name):

    if not np.allclose(
        reference,
        candidate,
        rtol=1e-6,
        atol=1e-7
    ):
        raise RuntimeError(
            f"{name} consistency verification failed"
        )


print("\nSTARTING HYBRID BENCHMARK")

for batch_size in BATCHES:

    batch = X.iloc[:batch_size]

    matrix = xgb.DMatrix(
        batch,
        feature_names=FEATURES
    )

    # Establish sequential reference
    booster.set_param({
        "device": "cpu",
        "nthread": 1
    })

    isolation.set_params(n_jobs=1)

    ref_prob, ref_shap = xgb_work(matrix)
    ref_scores = isolation_work(batch)

    assert np.isfinite(ref_prob).all()
    assert np.isfinite(ref_shap).all()
    assert np.isfinite(ref_scores).all()

    # Benchmark sequential execution
    sequential_times = []

    for _ in range(WARMUPS + REPEATS):

        start = time.perf_counter()

        probabilities, contributions = xgb_work(matrix)
        scores = isolation_work(batch)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        verify_results(ref_prob, probabilities, "XGBoost")
        verify_results(ref_scores, scores, "Isolation Forest")
        verify_results(ref_shap, contributions, "SHAP")

        if _ >= WARMUPS:
            sequential_times.append(elapsed)

    sequential_median = float(
        np.median(sequential_times)
    )

    print(
        f"\nBATCH {batch_size} | "
        f"Sequential: {sequential_median:.3f} ms"
    )

    # Test parallel configurations
    for xgb_threads, if_workers in CONFIGS:

        booster.set_param({
            "device": "cpu",
            "nthread": xgb_threads
        })

        isolation.set_params(n_jobs=if_workers)

        parallel_times = []

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=2
        ) as executor:

            for iteration in range(WARMUPS + REPEATS):

                start = time.perf_counter()

                future_xgb = executor.submit(
                    xgb_work, matrix
                )

                future_if = executor.submit(
                    isolation_work, batch
                )

                probabilities, contributions = future_xgb.result()
                scores = future_if.result()

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                verify_results(
                    ref_prob, probabilities, "XGBoost"
                )
                verify_results(
                    ref_scores, scores, "Isolation Forest"
                )
                verify_results(
                    ref_shap, contributions, "SHAP"
                )

                if iteration >= WARMUPS:
                    parallel_times.append(elapsed)

        median = float(np.median(parallel_times))
        average = float(np.mean(parallel_times))
        p95 = float(np.percentile(parallel_times, 95))

        speedup = sequential_median / median

        result = {
            "batch_size": batch_size,
            "xgb_threads": xgb_threads,
            "isolation_workers": if_workers,
            "sequential_median_ms": sequential_median,
            "parallel_median_ms": median,
            "parallel_average_ms": average,
            "parallel_p95_ms": p95,
            "speedup": speedup,
            "throughput_samples_sec": batch_size / (median / 1000),
            "prediction_consistent": True,
            "shap_consistent": True,
            "anomaly_scores_consistent": True
        }

        results.append(result)

        print(
            f"XGB={xgb_threads:2} | "
            f"IF={if_workers} | "
            f"Parallel={median:9.3f} ms | "
            f"Speedup={speedup:.3f}x"
        )

# Save results
result_df = pd.DataFrame(results)

csv_path = REPORTS / "hybrid_parallel_benchmark.csv"
json_path = REPORTS / "hybrid_parallel_benchmark.json"

result_df.to_csv(csv_path, index=False)

json_path.write_text(
    json.dumps(results, indent=4)
)

print("\n" + "=" * 65)
print("BEST CONFIGURATION BY BATCH SIZE")
print("=" * 65)

for batch_size in BATCHES:

    subset = result_df[
        result_df.batch_size == batch_size
    ]

    best = subset.loc[
        subset.parallel_median_ms.idxmin()
    ]

    print(
        f"Batch {batch_size:4} | "
        f"XGB threads={int(best.xgb_threads)} | "
        f"IF workers={int(best.isolation_workers)} | "
        f"Latency={best.parallel_median_ms:.3f} ms | "
        f"Speedup={best.speedup:.3f}x"
    )

print("\nHYBRID BENCHMARK COMPLETED")
print("CSV:", csv_path)
print("JSON:", json_path)

print("\nProduction models unchanged.")
print("Production threshold unchanged.")
print("Database untouched.")
print("Automatic ML alerts remain disabled.")
print("Prediction consistency verified.")
