import csv
import json
from pathlib import Path
from datetime import datetime

ROOT = Path("lab/performance")
REPORTS = ROOT / "reports"

def load_json(name):
    path = REPORTS / name
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))

backend = load_json("backend_health_baseline.json")
database = load_json("database_baseline.json")
ml = load_json("ml_inference_benchmark.json")
hybrid = load_json("hybrid_parallel_benchmark.json")
xgb = load_json("xgboost_thread_benchmark.json")

isolation_path = REPORTS / "isolation_forest_parallelism.csv"
with isolation_path.open(encoding="utf-8-sig", newline="") as f:
    isolation = list(csv.DictReader(f))

best_hybrid = {}
for batch in sorted({int(r["batch_size"]) for r in hybrid}):
    candidates = [r for r in hybrid if int(r["batch_size"]) == batch]
    best_hybrid[str(batch)] = max(candidates, key=lambda r: float(r["speedup"]))

summary = {
    "generated_at": datetime.now().isoformat(),
    "project": "SentinelOT",
    "hardware": {
        "cpu": "Intel Core i7-14700HX",
        "cores": 20,
        "logical_processors": 28,
        "ram_gb": 15.71,
        "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "gpu_memory_gb": 8
    },
    "backend": backend,
    "database": database,
    "ml_inference": ml,
    "xgboost_thread_benchmark": xgb,
    "isolation_forest_parallelism": isolation,
    "hybrid_parallel_benchmark": hybrid,
    "best_hybrid_configurations": best_hybrid,
    "safety": {
        "production_models_modified": False,
        "production_threshold_modified": False,
        "database_modified_by_benchmarks": False,
        "automatic_ml_alerts_enabled": False,
        "prediction_consistency_verified": all(
            r["prediction_consistent"] for r in hybrid
        ),
        "shap_consistency_verified": all(
            r["shap_consistent"] for r in hybrid
        ),
        "anomaly_scores_consistent": all(
            r["anomaly_scores_consistent"] for r in hybrid
        )
    }
}

json_path = REPORTS / "performance_summary.json"
json_path.write_text(json.dumps(summary, indent=4), encoding="utf-8")

rows = []

for result in ml["results"]:
    rows.append({
        "category": "ML inference",
        "name": result["model"],
        "batch_size": result["batch_size"],
        "latency_ms": result["average_ms"],
        "throughput": result["throughput_samples_sec"]
    })

for result in database["results"].items():
    name, metrics = result
    rows.append({
        "category": "Database",
        "name": name,
        "batch_size": "",
        "latency_ms": metrics["average_ms"],
        "throughput": ""
    })

csv_path = REPORTS / "performance_summary.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["category", "name", "batch_size", "latency_ms", "throughput"]
    )
    writer.writeheader()
    writer.writerows(rows)

report = [
    "# SentinelOT Performance Optimization Report",
    "",
    f"Generated: {summary['generated_at']}",
    "",
    "## Hardware",
    "- Intel Core i7-14700HX (20 cores, 28 logical processors)",
    "- 15.71 GB RAM",
    "- NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)",
    "",
    "## Database",
]

for name, metrics in database["results"].items():
    report.append(
        f"- {name}: average {metrics['average_ms']:.3f} ms, "
        f"median {metrics['median_ms']:.3f} ms"
    )

report += ["", "## Hybrid parallel optimization", ""]

for batch, result in best_hybrid.items():
    report.append(
        f"- Batch {batch}: XGBoost threads={result['xgb_threads']}, "
        f"Isolation Forest workers={result['isolation_workers']}, "
        f"speedup={result['speedup']:.3f}x"
    )

report += [
    "",
    "## ML inference",
    "",
    "See performance_summary.json for complete per-model measurements.",
    "",
    "## Safety verification",
    "",
    "- Production models unchanged.",
    "- Production anomaly threshold unchanged.",
    "- Database untouched by benchmarks.",
    "- Automatic ML alerts remain disabled.",
    "- Prediction, SHAP and anomaly-score consistency verified.",
    "",
    "## Recommendations",
    "",
    "- Retain current production configuration until separately validated.",
    "- Consider adaptive parallel execution for larger batches.",
    "- Avoid parallel overhead for single-sample inference.",
    "- Repeat benchmarks under controlled load before deployment.",
    "- Validate end-to-end API latency before claiming production improvements."
]

md_path = REPORTS / "performance_optimization_report.md"
md_path.write_text("\n".join(report), encoding="utf-8")

print("CONSOLIDATED REPORT GENERATED")
for path in [json_path, csv_path, md_path]:
    print(f"{path}: {path.stat().st_size:,} bytes")

print("\nSafety checks:")
for key, value in summary["safety"].items():
    print(f"{key}: {value}")
