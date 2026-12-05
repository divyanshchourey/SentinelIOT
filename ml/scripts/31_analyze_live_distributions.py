
import json
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

CALIBRATION_DIR = ROOT / "lab" / "calibration"

REPORT_DIR = CALIBRATION_DIR / "reports"

SCHEMA_PATH = (
    ROOT / "ml" / "artifacts"
    / "candidate_feature_schema.json"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# INPUT DATASETS
# =====================================================

DATASETS = {
    "Idle": (
        CALIBRATION_DIR / "idle"
        / "reference_candidate_10_idle_001.csv"
    ),

    "Browsing": (
        CALIBRATION_DIR / "browsing"
        / "reference_candidate_10_browsing_001.csv"
    ),

    "Streaming": (
        CALIBRATION_DIR / "streaming"
        / "reference_candidate_10_streaming_001.csv"
    ),
}


KEY_FEATURES = [
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot sum",
    "Tot size",
    "IAT",
    "Variance",
    "TCP",
    "UDP",
    "HTTP",
    "HTTPS",
    "DNS",
]


# =====================================================
# LOAD FEATURE SCHEMA
# =====================================================

def load_schema():

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(SCHEMA_PATH)

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    features = schema["candidate_features"]

    if len(features) != 38 or len(set(features)) != 38:
        raise ValueError(
            "Expected 38 unique model features."
        )

    return features


# =====================================================
# LOAD AND VALIDATE DATASETS
# =====================================================

def load_dataset(path, features):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"Empty dataset: {path.name}"
        )

    missing = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    # Preserve model feature order
    df = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    invalid = ~np.isfinite(
        df.to_numpy(dtype=float)
    )

    if invalid.any():

        invalid_counts = pd.Series(
            invalid.sum(axis=0),
            index=features
        )

        raise ValueError(
            f"Invalid values in {path.name}:\n"
            f"{invalid_counts[invalid_counts > 0]}"
        )

    return df


# =====================================================
# STATISTICAL ANALYSIS
# =====================================================

def analyze_dataset(name, df):

    records = []

    for feature in df.columns:

        values = df[feature]

        records.append({
            "traffic_type": name,
            "feature": feature,
            "samples": len(values),

            "minimum": float(values.min()),
            "maximum": float(values.max()),

            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=0)),

            "p01": float(values.quantile(0.01)),
            "p05": float(values.quantile(0.05)),
            "p25": float(values.quantile(0.25)),
            "p75": float(values.quantile(0.75)),
            "p95": float(values.quantile(0.95)),
            "p99": float(values.quantile(0.99)),

            "zero_percentage": float(
                values.eq(0).mean() * 100
            ),

            "unique_values": int(
                values.nunique()
            ),

            "constant_feature": bool(
                values.nunique() == 1
            ),
        })

    return pd.DataFrame(records)


# =====================================================
# COMPARE TRAFFIC CONDITIONS
# =====================================================

def create_comparison(stats):

    comparison = stats.pivot(
        index="feature",
        columns="traffic_type",
        values="mean"
    )

    comparison = comparison.reindex(
        columns=["Idle", "Browsing", "Streaming"]
    )

    comparison.columns = [
        "idle_mean",
        "browsing_mean",
        "streaming_mean"
    ]

    comparison["browsing_minus_idle"] = (
        comparison["browsing_mean"]
        - comparison["idle_mean"]
    )

    comparison["streaming_minus_idle"] = (
        comparison["streaming_mean"]
        - comparison["idle_mean"]
    )

    return comparison.reset_index()


# =====================================================
# GENERATE DISTRIBUTION PLOTS
# =====================================================

def create_plots(datasets):

    try:
        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

    except ImportError:

        print(
            "\nMatplotlib unavailable. "
            "CSV reports were still generated."
        )

        return 0

    plot_dir = REPORT_DIR / "plots"

    plot_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    plot_count = 0

    for feature in KEY_FEATURES:

        values = [
            df[feature].to_numpy()
            for df in datasets.values()
        ]

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        ax.boxplot(values)

        ax.set_xticks([1, 2, 3])

        ax.set_xticklabels(
            list(datasets.keys())
        )

        ax.set_title(
            f"Live Feature Distribution: {feature}"
        )

        ax.set_ylabel(feature)

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        safe_name = feature.replace(" ", "_")

        fig.savefig(
            plot_dir / f"{safe_name}.png",
            dpi=150
        )

        plt.close(fig)

        plot_count += 1

    print(f"\nPlots generated: {plot_count}")
    print(f"Plots directory: {plot_dir}")

    return plot_count


# =====================================================
# MAIN ANALYSIS
# =====================================================

def main():

    print("=" * 65)
    print("SENTINELOT LIVE FEATURE DISTRIBUTION ANALYSIS")
    print("=" * 65)

    features = load_schema()

    datasets = {}
    statistics = []
    summary = {}

    total_windows = 0

    print(f"\nExpected model features: {len(features)}")

    for name, path in DATASETS.items():

        print("\n" + "-" * 65)
        print(f"ANALYZING {name.upper()} TRAFFIC")
        print("-" * 65)

        print(f"Input: {path}")

        df = load_dataset(path, features)

        datasets[name] = df

        total_windows += len(df)

        stats = analyze_dataset(name, df)

        statistics.append(stats)

        constant_features = stats.loc[
            stats["constant_feature"],
            "feature"
        ].tolist()

        summary[name] = {
            "file": path.name,
            "total_windows": int(len(df)),
            "feature_count": int(len(df.columns)),
            "invalid_values": 0,

            "constant_features": constant_features,

            "constant_feature_count": len(
                constant_features
            ),
        }

        print(f"Total windows: {len(df)}")
        print(f"Model features: {len(df.columns)}")
        print("Invalid values: 0")

        print(
            f"Constant features: "
            f"{len(constant_features)}"
        )

        print(
            "Constant feature names: "
            + ", ".join(constant_features)
        )

    # Combine statistics
    all_stats = pd.concat(
        statistics,
        ignore_index=True
    )

    # Save detailed statistics
    stats_path = (
        REPORT_DIR / "live_feature_statistics.csv"
    )

    all_stats.to_csv(
        stats_path,
        index=False
    )

    # Save feature comparison
    comparison = create_comparison(all_stats)

    comparison_path = (
        REPORT_DIR / "live_feature_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    # Save constant features
    constant_report = all_stats[
        all_stats["constant_feature"]
    ]

    constant_path = (
        REPORT_DIR / "constant_features.csv"
    )

    constant_report.to_csv(
        constant_path,
        index=False
    )

    # Save JSON summary
    summary_path = (
        REPORT_DIR / "live_distribution_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # Display important features
    print("\n" + "=" * 65)
    print("KEY FEATURE MEAN COMPARISON")
    print("=" * 65)

    key_comparison = comparison[
        comparison["feature"].isin(KEY_FEATURES)
    ]

    print(
        key_comparison.round(6).to_string(
            index=False
        )
    )

    # Generate plots
    plot_count = create_plots(datasets)

    # Final summary
    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETE")
    print("=" * 65)

    print(f"Datasets analyzed: {len(datasets)}")
    print(f"Total windows: {total_windows}")
    print(f"Features per dataset: {len(features)}")
    print(f"Statistics rows: {len(all_stats)}")
    print(f"Plots generated: {plot_count}")

    print(f"\nStatistics: {stats_path}")
    print(f"Comparison: {comparison_path}")
    print(f"Constant features: {constant_path}")
    print(f"Summary: {summary_path}")

    print(
        "\nExperimental analysis only. "
        "Training/live feature parity is not verified."
    )


if __name__ == "__main__":
    main()
