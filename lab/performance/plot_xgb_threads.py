import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path("lab/performance")
REPORTS = ROOT / "reports"
PLOTS = ROOT / "plots"

PLOTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    REPORTS / "xgboost_thread_benchmark.csv"
)

# Prediction latency
plt.figure(figsize=(10, 6))

for batch in sorted(df.batch_size.unique()):
    subset = df[df.batch_size == batch]

    plt.plot(
        subset.threads,
        subset.prediction_median_ms,
        marker="o",
        label=f"Batch {batch}"
    )

plt.xlabel("CPU Threads")
plt.ylabel("Median Prediction Latency (ms)")
plt.title("XGBoost Prediction Latency vs CPU Threads")
plt.legend()
plt.grid(True)
plt.savefig(
    PLOTS / "xgboost_thread_latency.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# SHAP latency
plt.figure(figsize=(10, 6))

for batch in sorted(df.batch_size.unique()):
    subset = df[df.batch_size == batch]

    plt.plot(
        subset.threads,
        subset.shap_average_ms,
        marker="o",
        label=f"Batch {batch}"
    )

plt.xlabel("CPU Threads")
plt.ylabel("Average SHAP Latency (ms)")
plt.title("TreeSHAP Performance vs CPU Threads")
plt.legend()
plt.grid(True)
plt.savefig(
    PLOTS / "xgboost_shap_latency.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# Throughput
plt.figure(figsize=(10, 6))

for batch in sorted(df.batch_size.unique()):
    subset = df[df.batch_size == batch]

    plt.plot(
        subset.threads,
        subset.throughput_samples_sec,
        marker="o",
        label=f"Batch {batch}"
    )

plt.xlabel("CPU Threads")
plt.ylabel("Samples per Second")
plt.title("XGBoost Throughput vs CPU Threads")
plt.legend()
plt.grid(True)
plt.savefig(
    PLOTS / "xgboost_thread_throughput.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("All comparison plots generated.")

for file in PLOTS.glob("xgboost_*.png"):
    print(file)
