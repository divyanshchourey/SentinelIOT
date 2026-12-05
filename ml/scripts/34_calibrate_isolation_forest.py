
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

CALIBRATION = ROOT / "lab" / "calibration"

INPUT_PATH = (
    CALIBRATION / "reports"
    / "spoofing_investigation"
    / "offline_predictions.csv"
)

REPORT_DIR = (
    CALIBRATION / "reports"
    / "isolation_forest_calibration"
)

PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# CONFIGURATION
# =====================================================

ORIGINAL_THRESHOLD = -0.5417501330375671

TARGET_RATES = [
    0.005,
    0.01,
    0.02,
    0.05,
    0.10
]

CONDITIONS = [
    "Training Reference",
    "Idle",
    "Browsing",
    "Streaming"
]

LIVE_CONDITIONS = [
    "Idle",
    "Browsing",
    "Streaming"
]

EXPECTED_COUNTS = {
    "Training Reference": 5000,
    "Idle": 198,
    "Browsing": 4485,
    "Streaming": 12633
}


# =====================================================
# LOAD OFFLINE PREDICTIONS
# =====================================================

def load_predictions():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    required = [
        "traffic_type",
        "row_number",
        "predicted_class",
        "anomaly_score",
        "anomaly_threshold",
        "is_anomaly"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.empty:
        raise ValueError("Empty prediction file.")

    df["anomaly_score"] = pd.to_numeric(
        df["anomaly_score"],
        errors="coerce"
    )

    df["anomaly_threshold"] = pd.to_numeric(
        df["anomaly_threshold"],
        errors="coerce"
    )

    if not np.isfinite(
        df["anomaly_score"]
    ).all():

        raise ValueError(
            "Invalid anomaly scores."
        )

    if not np.allclose(
        df["anomaly_threshold"],
        ORIGINAL_THRESHOLD,
        rtol=0,
        atol=1e-12
    ):

        raise ValueError(
            "Original threshold mismatch."
        )

    counts = df[
        "traffic_type"
    ].value_counts().to_dict()

    if counts != EXPECTED_COUNTS:

        raise ValueError(
            f"Unexpected dataset counts: {counts}"
        )

    if df.duplicated(
        ["traffic_type", "row_number"]
    ).any():

        raise ValueError(
            "Duplicate prediction rows."
        )

    stored_flags = (
        df["is_anomaly"]
        .astype(str)
        .str.lower()
        .map({
            "true": True,
            "false": False
        })
    )

    if stored_flags.isna().any():
        raise ValueError("Invalid stored flags.")

    calculated_flags = (
        df["anomaly_score"]
        < ORIGINAL_THRESHOLD
    )

    if not np.array_equal(
        stored_flags.to_numpy(dtype=bool),
        calculated_flags.to_numpy()
    ):

        raise ValueError(
            "Stored anomaly flags are inconsistent."
        )

    print("\nINPUT VERIFICATION")
    print("-" * 65)

    print(f"Total predictions: {len(df):,}")
    print("Invalid anomaly scores: 0")
    print("Duplicate rows: 0")
    print("Original threshold verified.")
    print("Stored anomaly flags verified.")

    for name in CONDITIONS:

        print(
            f"{name}: {counts[name]:,}"
        )

    return df


# =====================================================
# ANOMALY SCORE STATISTICS
# =====================================================

def calculate_score_statistics(df):

    records = []

    for name in CONDITIONS:

        scores = df.loc[
            df["traffic_type"] == name,
            "anomaly_score"
        ].to_numpy()

        flags = scores < ORIGINAL_THRESHOLD

        records.append({
            "traffic_type": name,
            "samples": len(scores),

            "minimum": float(np.min(scores)),
            "maximum": float(np.max(scores)),

            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),

            "std": float(np.std(scores)),

            "p005": float(
                np.quantile(scores, 0.005)
            ),

            "p01": float(
                np.quantile(scores, 0.01)
            ),

            "p02": float(
                np.quantile(scores, 0.02)
            ),

            "p05": float(
                np.quantile(scores, 0.05)
            ),

            "p10": float(
                np.quantile(scores, 0.10)
            ),

            "p25": float(
                np.quantile(scores, 0.25)
            ),

            "p75": float(
                np.quantile(scores, 0.75)
            ),

            "p95": float(
                np.quantile(scores, 0.95)
            ),

            "p99": float(
                np.quantile(scores, 0.99)
            ),

            "original_anomalies": int(
                flags.sum()
            ),

            "original_flag_rate_pct": float(
                flags.mean() * 100
            )
        })

    return pd.DataFrame(records)


# =====================================================
# EMPIRICAL THRESHOLD CALCULATION
# =====================================================

def empirical_threshold(scores, target_rate):

    sorted_scores = np.sort(
        np.asarray(scores, dtype=np.float64)
    )

    if len(sorted_scores) == 0:
        raise ValueError("Empty score array.")

    # Select a threshold that does not exceed
    # the target empirical flag rate under
    # the strict score < threshold rule.
    #
    # Tied scores can produce a lower rate.

    allowed_flags = int(
        np.floor(
            target_rate * len(sorted_scores)
        )
    )

    index = min(
        allowed_flags,
        len(sorted_scores) - 1
    )

    return float(sorted_scores[index])


# =====================================================
# GENERATE CANDIDATE THRESHOLDS
# =====================================================

def generate_candidates(df):

    candidates = [{
        "candidate_id": "original",
        "calibration_source": "Original model",
        "target_rate_pct": None,
        "threshold": ORIGINAL_THRESHOLD
    }]

    # Separate candidates for each condition.

    for name in CONDITIONS:

        scores = df.loc[
            df["traffic_type"] == name,
            "anomaly_score"
        ].to_numpy()

        for target in TARGET_RATES:

            threshold = empirical_threshold(
                scores,
                target
            )

            candidates.append({
                "candidate_id": (
                    name.lower().replace(" ", "_")
                    + f"_{target * 100:g}pct"
                ),

                "calibration_source": name,

                "target_rate_pct": target * 100,

                "threshold": threshold
            })

    # Exploratory global candidates.
    #
    # Select the lowest condition-specific
    # threshold so that every collected live
    # condition stays within the target.
    #
    # These are not production recommendations.

    for target in TARGET_RATES:

        condition_thresholds = []

        for name in LIVE_CONDITIONS:

            scores = df.loc[
                df["traffic_type"] == name,
                "anomaly_score"
            ].to_numpy()

            condition_thresholds.append(
                empirical_threshold(
                    scores,
                    target
                )
            )

        candidates.append({
            "candidate_id": (
                f"global_live_{target * 100:g}pct"
            ),

            "calibration_source": (
                "All live conditions"
            ),

            "target_rate_pct": target * 100,

            "threshold": float(
                min(condition_thresholds)
            )
        })

    return pd.DataFrame(candidates)


# =====================================================
# EVALUATE ALL CANDIDATES
# =====================================================

def evaluate_candidates(df, candidates):

    records = []

    for _, candidate in candidates.iterrows():

        threshold = float(
            candidate["threshold"]
        )

        for name in CONDITIONS:

            group = df[
                df["traffic_type"] == name
            ]

            scores = group[
                "anomaly_score"
            ].to_numpy()

            xgb_suspicious = (
                group["predicted_class"]
                .ne("Benign")
                .to_numpy()
            )

            old_flags = (
                scores < ORIGINAL_THRESHOLD
            )

            new_flags = (
                scores < threshold
            )

            old_rate = (
                old_flags.mean() * 100
            )

            new_rate = (
                new_flags.mean() * 100
            )

            records.append({
                "candidate_id":
                    candidate["candidate_id"],

                "calibration_source":
                    candidate["calibration_source"],

                "target_rate_pct":
                    candidate["target_rate_pct"],

                "threshold": threshold,

                "traffic_type": name,

                "samples": len(scores),

                "original_anomalies": int(
                    old_flags.sum()
                ),

                "candidate_anomalies": int(
                    new_flags.sum()
                ),

                "original_flag_rate_pct":
                    float(old_rate),

                "candidate_flag_rate_pct":
                    float(new_rate),

                "flag_rate_reduction_pp":
                    float(old_rate - new_rate),

                "flags_removed": int(
                    (old_flags & ~new_flags).sum()
                ),

                "flags_added": int(
                    (~old_flags & new_flags).sum()
                ),

                "both_suspicious": int(
                    (xgb_suspicious & new_flags).sum()
                ),

                "xgboost_only": int(
                    (xgb_suspicious & ~new_flags).sum()
                ),

                "isolation_forest_only": int(
                    (~xgb_suspicious & new_flags).sum()
                ),

                "both_benign": int(
                    (~xgb_suspicious & ~new_flags).sum()
                )
            })

    return pd.DataFrame(records)


# =====================================================
# GLOBAL CANDIDATE COMPARISON
# =====================================================

def summarize_global_candidates(evaluation):

    selected = evaluation[
        evaluation["candidate_id"].str.startswith(
            "global_live_"
        )
        |
        evaluation["candidate_id"].eq("original")
    ]

    records = []

    for candidate_id, group in selected.groupby(
        "candidate_id",
        sort=False
    ):

        live = group[
            group["traffic_type"].isin(
                LIVE_CONDITIONS
            )
        ]

        rates = group.set_index(
            "traffic_type"
        )["candidate_flag_rate_pct"]

        records.append({
            "candidate_id": candidate_id,

            "threshold": float(
                group["threshold"].iloc[0]
            ),

            "training_flag_rate_pct": float(
                rates["Training Reference"]
            ),

            "idle_flag_rate_pct": float(
                rates["Idle"]
            ),

            "browsing_flag_rate_pct": float(
                rates["Browsing"]
            ),

            "streaming_flag_rate_pct": float(
                rates["Streaming"]
            ),

            "mean_live_flag_rate_pct": float(
                live["candidate_flag_rate_pct"].mean()
            ),

            "maximum_live_flag_rate_pct": float(
                live["candidate_flag_rate_pct"].max()
            ),

            "pooled_live_flag_rate_pct": float(
                live["candidate_anomalies"].sum()
                / live["samples"].sum() * 100
            ),

            "live_flags_removed": int(
                live["flags_removed"].sum()
            ),

            "live_flags_added": int(
                live["flags_added"].sum()
            ),

            "live_both_suspicious": int(
                live["both_suspicious"].sum()
            )
        })

    return pd.DataFrame(records)


# =====================================================
# VISUALIZATIONS
# =====================================================

def create_plots(df, statistics, global_summary):

    # 1. Score distributions

    fig, ax = plt.subplots(figsize=(11, 6))

    values = [
        df.loc[
            df["traffic_type"] == name,
            "anomaly_score"
        ].to_numpy()

        for name in CONDITIONS
    ]

    ax.boxplot(values)

    ax.set_xticks(
        range(1, len(CONDITIONS) + 1)
    )

    ax.set_xticklabels(CONDITIONS)

    ax.axhline(
        ORIGINAL_THRESHOLD,
        linestyle="--",
        label="Original threshold"
    )

    ax.set_title(
        "Isolation Forest Score Distributions"
    )

    ax.set_ylabel("Anomaly score")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "score_distributions.png",
        dpi=150
    )

    plt.close(fig)

    # 2. Empirical threshold sensitivity curves

    fig, ax = plt.subplots(figsize=(11, 6))

    minimum = float(
        df["anomaly_score"].min()
    )

    maximum = float(
        df["anomaly_score"].max()
    )

    thresholds = np.linspace(
        min(minimum, ORIGINAL_THRESHOLD),
        max(maximum, ORIGINAL_THRESHOLD),
        300
    )

    for name in CONDITIONS:

        scores = np.sort(
            df.loc[
                df["traffic_type"] == name,
                "anomaly_score"
            ].to_numpy()
        )

        rates = (
            np.searchsorted(
                scores,
                thresholds,
                side="left"
            )
            / len(scores) * 100
        )

        ax.plot(
            thresholds,
            rates,
            label=name
        )

    ax.axvline(
        ORIGINAL_THRESHOLD,
        linestyle="--",
        label="Original threshold"
    )

    ax.set_title(
        "Threshold Sensitivity Analysis"
    )

    ax.set_xlabel("Candidate threshold")
    ax.set_ylabel("Flagged windows (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "threshold_sensitivity.png",
        dpi=150
    )

    plt.close(fig)

    # 3. Global candidate comparison

    columns = [
        "idle_flag_rate_pct",
        "browsing_flag_rate_pct",
        "streaming_flag_rate_pct"
    ]

    ax = global_summary.set_index(
        "candidate_id"
    )[columns].plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        "Exploratory Global Threshold Comparison"
    )

    ax.set_ylabel("Flagged windows (%)")
    ax.set_xlabel("Candidate")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "global_threshold_comparison.png",
        dpi=150
    )

    plt.close()

    # 4. Original anomaly flag rates

    ax = statistics.set_index(
        "traffic_type"
    )["original_flag_rate_pct"].plot(
        kind="bar",
        figsize=(10, 5)
    )

    ax.set_title(
        "Original Isolation Forest Flag Rates"
    )

    ax.set_ylabel("Flagged windows (%)")
    ax.set_xlabel("Traffic condition")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "original_flag_rates.png",
        dpi=150
    )

    plt.close()

    return 4


# =====================================================
# MAIN
# =====================================================

def main():

    print("=" * 70)

    print(
        "SENTINELOT ISOLATION FOREST "
        "CALIBRATION INVESTIGATION"
    )

    print("=" * 70)

    df = load_predictions()

    statistics = calculate_score_statistics(df)

    statistics.to_csv(
        REPORT_DIR / "anomaly_score_statistics.csv",
        index=False
    )

    candidates = generate_candidates(df)

    candidates.to_csv(
        REPORT_DIR / "candidate_thresholds.csv",
        index=False
    )

    evaluation = evaluate_candidates(
        df,
        candidates
    )

    evaluation.to_csv(
        REPORT_DIR / "threshold_evaluation.csv",
        index=False
    )

    global_summary = summarize_global_candidates(
        evaluation
    )

    global_summary.to_csv(
        REPORT_DIR / "global_threshold_comparison.csv",
        index=False
    )

    plot_count = create_plots(
        df,
        statistics,
        global_summary
    )

    summary = {
        "experimental": True,

        "original_threshold": ORIGINAL_THRESHOLD,

        "total_predictions": int(len(df)),

        "training_reference_rows": 5000,

        "total_live_windows": 17316,

        "candidate_threshold_count": int(
            len(candidates)
        ),

        "evaluation_count": int(
            len(evaluation)
        ),

        "plots_generated": plot_count,

        "target_flag_rates_pct": [
            target * 100
            for target in TARGET_RATES
        ],

        "score_statistics": statistics.to_dict(
            orient="records"
        ),

        "global_candidates": global_summary.to_dict(
            orient="records"
        ),

        "independent_validation_performed": False,

        "attack_recall_evaluated": False,

        "semantic_parity_verified": False,

        "production_threshold_selected": False,

        "models_modified": False,

        "thresholds_modified": False,

        "automatic_alert_allowed": False
    }

    with open(
        REPORT_DIR / "calibration_summary.json",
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
    print("ANOMALY SCORE STATISTICS")
    print("=" * 70)

    print(
        statistics[
            [
                "traffic_type",
                "minimum",
                "maximum",
                "mean",
                "median",
                "p01",
                "p05",
                "original_flag_rate_pct"
            ]
        ].round(6).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("CANDIDATE THRESHOLDS")
    print("=" * 70)

    print(
        candidates.round(8).to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("GLOBAL THRESHOLD COMPARISON")
    print("=" * 70)

    print(
        global_summary[
            [
                "candidate_id",
                "threshold",
                "training_flag_rate_pct",
                "idle_flag_rate_pct",
                "browsing_flag_rate_pct",
                "streaming_flag_rate_pct",
                "pooled_live_flag_rate_pct"
            ]
        ].round(6).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("CALIBRATION INVESTIGATION COMPLETE")
    print("=" * 70)

    print(
        f"Total predictions: {len(df):,}"
    )

    print(
        f"Candidate thresholds: {len(candidates)}"
    )

    print(
        f"Threshold evaluations: {len(evaluation)}"
    )

    print(f"Plots generated: {plot_count}")

    print(f"\nReports directory: {REPORT_DIR}")

    print("\nNo production threshold selected.")
    print("No models or thresholds modified.")
    print("No predictions uploaded to backend.")

    print(
        "Candidate flag rates are in-sample "
        "descriptive results."
    )

    print(
        "Independent benign and attack validation "
        "is required before deployment."
    )


if __name__ == "__main__":
    main()
