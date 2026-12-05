import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REPORTS = ROOT / "reports"
PLOTS = ROOT / "plots"

PLOTS.mkdir(parents=True, exist_ok=True)

csv_path = REPORTS / "hybrid_parallel_benchmark.csv"

df = pd.read_csv(csv_path)

required = [
    "batch_size",
    "xgb_threads",
    "isolation_workers",
    "sequential_median_ms",
    "parallel_median_ms",
    "speedup",
    "throughput_samples_sec",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# 1. Sequential vs parallel latency
best = (
    df.loc[df.groupby("batch_size")["parallel_median_ms"].idxmin()]
    .sort_values("batch_size")
)

plt.figure(figsize=(10, 6))
plt.plot(
    best["batch_size"],
    best["sequential_median_ms"],
    marker="o",
    label="Sequential"
)
plt.plot(
    best["batch_size"],
    best["parallel_median_ms"],
    marker="o",
    label="Best Parallel"
)
plt.xlabel("Batch Size")
plt.ylabel("Median Latency (ms)")
plt.title("SentinelOT: Sequential vs Parallel Latency")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOTS / "hybrid_latency_comparison.png", dpi=200)
plt.close()

# 2. Speedup by batch size
plt.figure(figsize=(10, 6))
plt.bar(
    best["batch_size"].astype(str),
    best["speedup"]
)
plt.axhline(1, linestyle="--", label="No speed improvement")
plt.xlabel("Batch Size")
plt.ylabel("Speedup (x)")
plt.title("SentinelOT: Hybrid Inference Speedup")
plt.legend()
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(PLOTS / "hybrid_speedup.png", dpi=200)
plt.close()

# 3. Thread and worker comparison
plt.figure(figsize=(11, 7))

for batch in sorted(df["batch_size"].unique()):
    subset = df[df["batch_size"] == batch]
    plt.plot(
        subset["xgb_threads"].astype(str) + "/" +
        subset["isolation_workers"].astype(str),
        subset["parallel_median_ms"],
        marker="o",
        label=f"Batch {batch}"
    )

plt.xlabel("XGBoost Threads / Isolation Workers")
plt.ylabel("Median Latency (ms)")
plt.title("SentinelOT: Parallel Configuration Comparison")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOTS / "hybrid_configuration_comparison.png", dpi=200)
plt.close()

# 4. Throughput
plt.figure(figsize=(10, 6))
plt.plot(
    best["batch_size"],
    best["throughput_samples_sec"],
    marker="o"
)
plt.xlabel("Batch Size")
plt.ylabel("Throughput (samples/sec)")
plt.title("SentinelOT: Hybrid Inference Throughput")
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOTS / "hybrid_throughput.png", dpi=200)
plt.close()

print("All hybrid performance plots generated.")

for file in sorted(PLOTS.glob("hybrid_*.png")):
    print(file)

print("\nProduction models unchanged.")
print("Production threshold unchanged.")
print("Database untouched.")
