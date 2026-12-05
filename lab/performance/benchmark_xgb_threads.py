import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

ROOT = Path.cwd()
ARTIFACTS = ROOT / "ml" / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
PERF = ROOT / "lab" / "performance"

REPORTS = PERF / "reports"
SAMPLE_FILE = PERF / "baseline" / "ml_benchmark_sample.parquet"

REPORTS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SENTINELOT XGBOOST THREAD OPTIMIZATION")
print("=" * 65)

# Load existing feature schema
schema = json.loads(
    (ARTIFACTS / "candidate_feature_schema.json").read_text()
)

FEATURES = schema["candidate_features"]

# Load existing production model
booster = xgb.Booster()
booster.load_model(
    str(MODEL_DIR / "sentinelot_xgboost.json")
)

booster.set_param({"device": "cpu"})

best_iteration = int(
    booster.attr("best_iteration")
) + 1

assert booster.num_features() == 38
assert booster.feature_names == FEATURES

# Load existing benchmark sample
df = pd.read_parquet(SAMPLE_FILE)

X = df[FEATURES].astype(np.float32)

assert len(X) >= 1000
assert np.isfinite(X.to_numpy()).all()

print("XGBoost:", xgb.__version__)
print("Features:", len(FEATURES))
print("Samples:", len(X))
print("Production rounds:", best_iteration)

# Test configurations
THREADS = [1, 2, 4, 8, 16, 28]
BATCHES = [1, 10, 100, 500, 1000]

WARMUPS = 3
REPEATS = 12

results = []
reference = {}

print("\nSTARTING BENCHMARK")

for thread_count in THREADS:

    booster.set_param({
        "device": "cpu",
        "nthread": thread_count
    })

    print(f"\nTesting threads={thread_count}")

    for batch_size in BATCHES:

        batch = X.iloc[:batch_size]

        matrix = xgb.DMatrix(
            batch,
            feature_names=FEATURES
        )

        # Warmup
        for _ in range(WARMUPS):
            booster.predict(
                matrix,
                iteration_range=(0, best_iteration)
            )

            booster.predict(
                matrix,
                pred_contribs=True,
                iteration_range=(0, best_iteration),
                strict_shape=True
            )

        prediction_times = []
        shap_times = []

        predictions = None

        for _ in range(REPEATS):

            start = time.perf_counter()

            current_predictions = booster.predict(
                matrix,
                iteration_range=(0, best_iteration)
            )

            prediction_times.append(
                (time.perf_counter() - start) * 1000
            )

            start = time.perf_counter()

            contributions = booster.predict(
                matrix,
                pred_contribs=True,
                iteration_range=(0, best_iteration),
                strict_shape=True
            )

            shap_times.append(
                (time.perf_counter() - start) * 1000
            )

            assert np.isfinite(current_predictions).all()
            assert np.isfinite(contributions).all()

            predictions = current_predictions

        # Verify prediction consistency
        key = batch_size

        if key not in reference:
            reference[key] = predictions.copy()

        else:
            assert np.allclose(
                reference[key],
                predictions,
                rtol=1e-6,
                atol=1e-7
            ), "Prediction mismatch detected!"

        p = np.array(prediction_times)
        s = np.array(shap_times)

        average = float(np.mean(p))
        median = float(np.median(p))
        p95 = float(np.percentile(p, 95))

        total = average + float(np.mean(s))

        throughput = batch_size / (average / 1000)

        result = {
            "threads": thread_count,
            "batch_size": batch_size,
            "prediction_average_ms": average,
            "prediction_median_ms": median,
            "prediction_p95_ms": p95,
            "shap_average_ms": float(np.mean(s)),
            "combined_average_ms": total,
            "throughput_samples_sec": throughput,
            "prediction_consistent": True
        }

        results.append(result)

        print(
            f"Batch {batch_size:4} | "
            f"Prediction {median:8.3f} ms | "
            f"SHAP {np.median(s):8.3f} ms | "
            f"Throughput {throughput:12.2f}"
        )

# Save results
result_df = pd.DataFrame(results)

csv_path = REPORTS / "xgboost_thread_benchmark.csv"
json_path = REPORTS / "xgboost_thread_benchmark.json"

result_df.to_csv(csv_path, index=False)

json_path.write_text(
    json.dumps(results, indent=4)
)

print("\n" + "=" * 65)
print("BEST CONFIGURATION BY BATCH SIZE")
print("=" * 65)

for batch_size in BATCHES:

    subset = result_df[
        result_df["batch_size"] == batch_size
    ]

    best = subset.loc[
        subset["prediction_median_ms"].idxmin()
    ]

    print(
        f"Batch {batch_size:4}: "
        f"{int(best['threads'])} threads | "
        f"{best['prediction_median_ms']:.3f} ms"
    )

print("\nBENCHMARK COMPLETED")
print("CSV:", csv_path)
print("JSON:", json_path)

print("\nProduction model files unchanged.")
print("Production threshold unchanged.")
print("Database untouched.")
print("Automatic ML alerts remain disabled.")
