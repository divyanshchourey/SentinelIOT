import json
import time
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path("ml/artifacts")
PERF = Path("lab/performance")

bundle = joblib.load(
    ROOT / "models/sentinelot_isolation_forest_bundle.joblib"
)

schema = json.loads(
    (ROOT / "candidate_feature_schema.json").read_text()
)

features = schema["candidate_features"]

model = bundle["model"]

sample = pd.read_parquet(
    PERF / "baseline/ml_benchmark_sample.parquet"
)

X = sample[features].astype(np.float64)

worker_options = [1, 2, 4, 8, -1]
batch_sizes = [1, 10, 100, 500, 1000]
repeats = 15

results = []

print("=" * 65)
print("SENTINELOT ISOLATION FOREST PARALLELISM BENCHMARK")
print("=" * 65)

print("Estimators:", len(model.estimators_))
print("Features:", len(features))
print("Samples:", len(X))
print("Original workers:", model.n_jobs)

for workers in worker_options:

    model.set_params(n_jobs=workers)

    print(f"\nTesting n_jobs={workers}")

    for batch_size in batch_sizes:

        batch = X.iloc[:batch_size]

        # Warm-up
        model.score_samples(batch)

        timings = []

        for _ in range(repeats):

            start = time.perf_counter()

            model.score_samples(batch)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            timings.append(elapsed)

        average = float(np.mean(timings))
        median = float(np.median(timings))
        p95 = float(np.percentile(timings, 95))

        throughput = batch_size / (average / 1000)

        results.append({
            "n_jobs": workers,
            "batch_size": batch_size,
            "average_ms": average,
            "median_ms": median,
            "p95_ms": p95,
            "throughput_samples_sec": throughput
        })

        print(
            f"Batch {batch_size:4d} | "
            f"Average {average:8.3f} ms | "
            f"Median {median:8.3f} ms | "
            f"P95 {p95:8.3f} ms | "
            f"Throughput {throughput:12.2f}"
        )

output = pd.DataFrame(results)

output_dir = PERF / "reports"
output_dir.mkdir(parents=True, exist_ok=True)

output.to_csv(
    output_dir / "isolation_forest_parallelism.csv",
    index=False
)

print("\n" + "=" * 65)
print("PARALLELISM BENCHMARK COMPLETED")
print("=" * 65)

print("\nBEST CONFIGURATION BY BATCH SIZE")

for batch_size in batch_sizes:

    subset = output[
        output["batch_size"] == batch_size
    ]

    best = subset.loc[
        subset["median_ms"].idxmin()
    ]

    print(
        f"Batch {batch_size:4d}: "
        f"n_jobs={best['n_jobs']}, "
        f"median={best['median_ms']:.3f} ms"
    )

print("\nCSV:", output_dir / "isolation_forest_parallelism.csv")

print("\nProduction model files unchanged.")
print("Production anomaly threshold unchanged.")
print("Database untouched.")
