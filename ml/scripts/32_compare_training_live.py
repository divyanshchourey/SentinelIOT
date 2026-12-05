
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_READY = (
    ROOT / "ml" / "dataset"
    / "processed" / "model_ready"
)

SCHEMA_PATH = (
    ROOT / "ml" / "artifacts"
    / "candidate_feature_schema.json"
)

TRAIN_PATH = (
    MODEL_READY / "train" / "Benign"
    / "Benign_Final_train.parquet"
)

IF_TRAIN_PATH = (
    MODEL_READY / "isolation_forest"
    / "benign_train.parquet"
)

CALIBRATION_DIR = ROOT / "lab" / "calibration"

REPORT_DIR = (
    CALIBRATION_DIR / "reports"
    / "training_live_comparison"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

PLOT_DIR = REPORT_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# LIVE DATASETS
# =====================================================

LIVE_DATASETS = {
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
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot sum",
    "Tot size",
    "IAT",
    "Rate",
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "TCP",
    "UDP",
    "HTTP",
    "HTTPS",
    "DNS",
    "Variance",
]


# =====================================================
# VERIFY FILE HASHES
# =====================================================

def calculate_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_training_files():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not IF_TRAIN_PATH.exists():
        raise FileNotFoundError(IF_TRAIN_PATH)

    xgb_hash = calculate_hash(TRAIN_PATH)

    if_hash = calculate_hash(IF_TRAIN_PATH)

    identical = xgb_hash == if_hash

    print("\nTRAINING FILE VERIFICATION")
    print("-" * 65)

    print(f"XGBoost SHA-256: {xgb_hash}")
    print(f"Isolation Forest SHA-256: {if_hash}")
    print(f"Identical files: {identical}")

    if not identical:

        print(
            "WARNING: Training files differ. "
            "This analysis uses the XGBoost "
            "benign training dataset only."
        )

    return {
        "xgboost_sha256": xgb_hash,
        "isolation_forest_sha256": if_hash,
        "identical_files": identical,
    }


# =====================================================
# LOAD FEATURE SCHEMA
# =====================================================

def load_schema():

    with open(
        SCHEMA_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        schema = json.load(f)

    features = schema["candidate_features"]

    if len(features) != 38:
        raise ValueError(
            "Expected exactly 38 features."
        )

    if len(set(features)) != 38:
        raise ValueError(
            "Duplicate features in schema."
        )

    return features


# =====================================================
# VALIDATE DATASETS
# =====================================================

def validate_dataset(df, features, name):

    if df.empty:
        raise ValueError(
            f"Empty dataset: {name}"
        )

    missing = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing features {missing}"
        )

    df = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    invalid = ~np.isfinite(
        df.to_numpy(dtype=np.float64)
    )

    if invalid.any():

        counts = pd.Series(
            invalid.sum(axis=0),
            index=features
        )

        raise ValueError(
            f"{name}: invalid feature values:\n"
            f"{counts[counts > 0]}"
        )

    return df


# =====================================================
# LOAD TRAINING DATA
# =====================================================

def load_training(features):

    print("\nLoading benign training dataset...")

    df = pd.read_parquet(
        TRAIN_PATH,
        columns=features
    )

    df = validate_dataset(
        df,
        features,
        "Training"
    )

    print(f"Training rows: {len(df):,}")
    print(f"Training features: {len(df.columns)}")
    print("Invalid values: 0")

    return df


# =====================================================
# LOAD LIVE DATA
# =====================================================

def load_live(features):

    datasets = {}

    for name, path in LIVE_DATASETS.items():

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        df = validate_dataset(
            df,
            features,
            name
        )

        datasets[name] = df

        print(
            f"{name}: {len(df):,} windows, "
            f"{len(df.columns)} features"
        )

    return datasets


# =====================================================
# TRAINING STATISTICS
# =====================================================

def calculate_training_statistics(training):

    records = []

    for feature in training.columns:

        values = training[feature]

        records.append({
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
            "unique_values": int(values.nunique()),
            "constant_feature": bool(
                values.nunique() == 1
            ),
        })

    return pd.DataFrame(records)


# =====================================================
# DISTRIBUTION DRIFT LEVEL
# =====================================================

def drift_level(ks):

    # Heuristic categories for investigation only.
    # These are not validated acceptance thresholds.

    if ks >= 0.50:
        return "Very High"

    if ks >= 0.30:
        return "High"

    if ks >= 0.15:
        return "Moderate"

    return "Low"


# =====================================================
# COMPARE INDIVIDUAL FEATURES
# =====================================================

def compare_feature(
    feature,
    training,
    live,
    traffic_type,
    train_stats
):

    train_values = training[feature].to_numpy(
        dtype=np.float64
    )

    live_values = live[feature].to_numpy(
        dtype=np.float64
    )

    train_mean = float(train_stats["mean"])
    train_std = float(train_stats["std"])

    live_mean = float(np.mean(live_values))
    live_std = float(np.std(live_values))

    mean_difference = live_mean - train_mean

    # Standardize relative to training variability.
    # Undefined when the training feature is constant.

    standardized_difference = (
        mean_difference / train_std
        if train_std > 0
        else None
    )

    mean_ratio = (
        live_mean / train_mean
        if train_mean != 0
        else None
    )

    # Compare empirical distributions.
    # KS statistic is descriptive, not a parity test.

    ks_result = ks_2samp(
        train_values,
        live_values,
        method="asymp"
    )

    ks = float(ks_result.statistic)

    p01 = float(train_stats["p01"])
    p99 = float(train_stats["p99"])

    below_p01 = float(
        np.mean(live_values < p01) * 100
    )

    above_p99 = float(
        np.mean(live_values > p99) * 100
    )

    outside_training_range = float(
        np.mean(
            (live_values < train_stats["minimum"])
            |
            (live_values > train_stats["maximum"])
        ) * 100
    )

    return {
        "traffic_type": traffic_type,
        "feature": feature,

        "training_samples": len(train_values),
        "live_samples": len(live_values),

        "training_mean": train_mean,
        "live_mean": live_mean,

        "training_median": float(
            train_stats["median"]
        ),

        "live_median": float(
            np.median(live_values)
        ),

        "training_std": train_std,
        "live_std": live_std,

        "mean_difference": mean_difference,
        "mean_ratio": mean_ratio,

        "standardized_mean_difference":
            standardized_difference,

        "training_minimum":
            float(train_stats["minimum"]),

        "training_maximum":
            float(train_stats["maximum"]),

        "live_minimum":
            float(np.min(live_values)),

        "live_maximum":
            float(np.max(live_values)),

        "training_p01": p01,
        "training_p99": p99,

        "below_training_p01_pct": below_p01,

        "above_training_p99_pct": above_p99,

        "outside_training_p01_p99_pct":
            below_p01 + above_p99,

        "outside_training_min_max_pct":
            outside_training_range,

        "training_constant":
            bool(train_stats["constant_feature"]),

        "live_constant":
            bool(live[feature].nunique() == 1),

        "ks_statistic": ks,

        "drift_level": drift_level(ks),
    }


# =====================================================
# FEATURE DRIFT RANKING
# =====================================================

def create_drift_ranking(comparison):

    ranking = comparison.pivot(
        index="feature",
        columns="traffic_type",
        values="ks_statistic"
    )

    ranking = ranking.reindex(
        columns=[
            "Idle",
            "Browsing",
            "Streaming"
        ]
    )

    ranking.columns = [
        "idle_ks",
        "browsing_ks",
        "streaming_ks"
    ]

    # Equal weighting prevents streaming from
    # dominating because it has more windows.

    ranking["average_ks"] = ranking[
        [
            "idle_ks",
            "browsing_ks",
            "streaming_ks"
        ]
    ].mean(axis=1)

    ranking["maximum_ks"] = ranking[
        [
            "idle_ks",
            "browsing_ks",
            "streaming_ks"
        ]
    ].max(axis=1)

    ranking["overall_drift"] = ranking[
        "average_ks"
    ].apply(drift_level)

    ranking = ranking.sort_values(
        "average_ks",
        ascending=False
    )

    return ranking.reset_index()


# =====================================================
# CREATE DISTRIBUTION PLOTS
# =====================================================

def create_distribution_plots(
    training,
    datasets
):

    plot_count = 0

    for feature in KEY_FEATURES:

        values = [
            training[feature].to_numpy()
        ]

        values.extend([
            df[feature].to_numpy()
            for df in datasets.values()
        ])

        labels = [
            "Training",
            "Idle",
            "Browsing",
            "Streaming"
        ]

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.boxplot(
            values,
            showfliers=False
        )

        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(labels)

        ax.set_title(
            f"Training vs Live: {feature}"
        )

        ax.set_ylabel(feature)

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.text(
            0.5,
            0.01,
            "Outlier markers hidden for readability",
            ha="center",
            fontsize=8
        )

        fig.tight_layout(
            rect=(0, 0.04, 1, 1)
        )

        safe_name = feature.replace(" ", "_")

        fig.savefig(
            PLOT_DIR / f"{safe_name}_comparison.png",
            dpi=150
        )

        plt.close(fig)

        plot_count += 1

    return plot_count


# =====================================================
# CREATE DRIFT RANKING PLOT
# =====================================================

def create_drift_plot(ranking):

    top = ranking.head(20).sort_values(
        "average_ks",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    ax.barh(
        top["feature"],
        top["average_ks"]
    )

    ax.set_xlim(0, 1)

    ax.set_xlabel(
        "Mean KS Statistic Across Traffic Conditions"
    )

    ax.set_title(
        "Top 20 Training-Live Distribution Differences"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "feature_drift_ranking.png",
        dpi=150
    )

    plt.close(fig)


# =====================================================
# CREATE DRIFT HEATMAP
# =====================================================

def create_heatmap(ranking):

    columns = [
        "idle_ks",
        "browsing_ks",
        "streaming_ks"
    ]

    matrix = ranking[columns].to_numpy()

    fig, ax = plt.subplots(
        figsize=(8, 14)
    )

    image = ax.imshow(
        matrix,
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap="YlOrRd"
    )

    ax.set_xticks([0, 1, 2])

    ax.set_xticklabels([
        "Idle",
        "Browsing",
        "Streaming"
    ])

    ax.set_yticks(
        np.arange(len(ranking))
    )

    ax.set_yticklabels(
        ranking["feature"]
    )

    ax.set_title(
        "Training vs Live Feature Drift"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="KS Statistic"
    )

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "feature_drift_heatmap.png",
        dpi=150
    )

    plt.close(fig)


# =====================================================
# MAIN
# =====================================================

def main():

    print("=" * 70)

    print(
        "SENTINELOT TRAINING VS LIVE "
        "FEATURE COMPARISON"
    )

    print("=" * 70)

    features = load_schema()

    file_verification = verify_training_files()

    training = load_training(features)

    datasets = load_live(features)

    train_stats = calculate_training_statistics(
        training
    )

    train_stats.to_csv(
        REPORT_DIR / "training_feature_statistics.csv",
        index=False
    )

    indexed_stats = train_stats.set_index(
        "feature"
    )

    records = []

    for name, live in datasets.items():

        print(
            f"\nComparing {name} traffic "
            f"against training data..."
        )

        for feature in features:

            result = compare_feature(
                feature,
                training,
                live,
                name,
                indexed_stats.loc[feature]
            )

            records.append(result)

    comparison = pd.DataFrame(records)

    comparison.to_csv(
        REPORT_DIR / "training_live_comparison.csv",
        index=False
    )

    ranking = create_drift_ranking(
        comparison
    )

    ranking.to_csv(
        REPORT_DIR / "feature_drift_ranking.csv",
        index=False
    )

    high_drift = comparison[
        comparison["ks_statistic"] >= 0.30
    ]

    high_drift.to_csv(
        REPORT_DIR / "high_drift_features.csv",
        index=False
    )

    key_comparison = comparison[
        comparison["feature"].isin(KEY_FEATURES)
    ]

    key_comparison.to_csv(
        REPORT_DIR / "key_feature_comparison.csv",
        index=False
    )

    # Generate summary for each traffic condition.

    traffic_summary = {}

    for name in datasets:

        subset = comparison[
            comparison["traffic_type"] == name
        ]

        traffic_summary[name] = {
            "live_windows": int(
                len(datasets[name])
            ),

            "mean_ks": float(
                subset["ks_statistic"].mean()
            ),

            "high_or_very_high_drift_features": int(
                (subset["ks_statistic"] >= 0.30).sum()
            ),

            "very_high_drift_features": int(
                (subset["ks_statistic"] >= 0.50).sum()
            ),

            "mean_outside_training_p01_p99_pct": float(
                subset[
                    "outside_training_p01_p99_pct"
                ].mean()
            ),
        }

    plot_count = create_distribution_plots(
        training,
        datasets
    )

    create_drift_plot(ranking)
    create_heatmap(ranking)

    plot_count += 2

    summary = {
        "training_dataset": str(TRAIN_PATH),

        "training_rows": int(len(training)),

        "feature_count": len(features),

        "total_live_windows": int(
            sum(
                len(df)
                for df in datasets.values()
            )
        ),

        "total_comparisons": len(comparison),

        "plots_generated": plot_count,

        "training_file_verification":
            file_verification,

        "traffic_summary": traffic_summary,

        "top_drift_features": ranking.head(10).to_dict(
            orient="records"
        ),

        "drift_thresholds": {
            "moderate": 0.15,
            "high": 0.30,
            "very_high": 0.50
        },

        "experimental": True,

        "semantic_parity_verified": False,

        "thresholds_modified": False,

        "models_modified": False,
    }

    with open(
        REPORT_DIR / "comparison_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("TOP 15 FEATURE DISTRIBUTION DIFFERENCES")
    print("=" * 70)

    print(
        ranking.head(15).round(6).to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("TRAFFIC CONDITION SUMMARY")
    print("=" * 70)

    for name, result in traffic_summary.items():

        print(f"\n{name}:")

        for key, value in result.items():

            if isinstance(value, float):
                print(f"  {key}: {value:.6f}")

            else:
                print(f"  {key}: {value}")

    print("\n" + "=" * 70)
    print("KEY FEATURE COMPARISON")
    print("=" * 70)

    print(
        key_comparison[
            [
                "traffic_type",
                "feature",
                "training_mean",
                "live_mean",
                "ks_statistic",
                "drift_level"
            ]
        ].round(6).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("TRAINING VS LIVE COMPARISON COMPLETE")
    print("=" * 70)

    print(f"Training rows: {len(training):,}")

    print(
        f"Total live windows: "
        f"{summary['total_live_windows']:,}"
    )

    print(f"Features: {len(features)}")

    print(
        f"Total comparisons: "
        f"{len(comparison)}"
    )

    print(f"Plots generated: {plot_count}")

    print(f"\nReports directory: {REPORT_DIR}")

    print(
        "\nExperimental analysis only. "
        "Distribution similarity does not establish "
        "semantic feature parity."
    )

    print("Models and thresholds remain unchanged.")


if __name__ == "__main__":
    main()
