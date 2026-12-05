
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

REPORTS = CALIBRATION / "reports"

PREDICTIONS_PATH = (
    REPORTS / "spoofing_investigation"
    / "offline_predictions.csv"
)

THRESHOLDS_PATH = (
    REPORTS / "isolation_forest_calibration"
    / "candidate_thresholds.csv"
)

REPORT_DIR = REPORTS / "hybrid_optimization"

PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# CONFIGURATION
# =====================================================

ORIGINAL_THRESHOLD = -0.5417501330375671

CONFIDENCE_LEVELS = [
    0.70,
    0.80,
    0.90,
    0.95
]

EXPECTED_COUNTS = {
    "Training Reference": 5000,
    "Idle": 198,
    "Browsing": 4485,
    "Streaming": 12633
}

LIVE_CONDITIONS = [
    "Idle",
    "Browsing",
    "Streaming"
]

CLASSES = [
    "Benign",
    "DDoS",
    "DoS",
    "Mirai",
    "Reconnaissance",
    "Spoofing",
    "Web-based",
    "BruteForce"
]

REVIEW_LEVELS = [
    "No immediate review",
    "Low-priority observation",
    "Standard review",
    "High-priority review"
]


# =====================================================
# LOAD AND VALIDATE INPUTS
# =====================================================

def load_inputs():

    df = pd.read_csv(
        PREDICTIONS_PATH,
        float_precision="round_trip"
    )

    threshold_df = pd.read_csv(
        THRESHOLDS_PATH,
        float_precision="round_trip"
    )

    required = [
        "traffic_type",
        "row_number",
        "predicted_class",
        "confidence",
        "spoofing_probability",
        "anomaly_score",
        "anomaly_threshold",
        "is_anomaly",
        "model_agreement",
        "experimental",
        "confirmed_attack",
        "automatic_alert_allowed"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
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
            "Duplicate prediction records."
        )

    if not df["predicted_class"].isin(CLASSES).all():
        raise ValueError("Invalid predicted class.")

    numeric_columns = [
        "confidence",
        "spoofing_probability",
        "anomaly_score",
        "anomaly_threshold"
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        if not np.isfinite(df[col]).all():
            raise ValueError(
                f"Invalid numeric values: {col}"
            )

    for col in [
        "confidence",
        "spoofing_probability"
    ]:

        if not df[col].between(0, 1).all():
            raise ValueError(
                f"Invalid probability: {col}"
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

    # Validate Boolean fields.

    boolean_columns = [
        "is_anomaly",
        "experimental",
        "confirmed_attack",
        "automatic_alert_allowed"
    ]

    for col in boolean_columns:

        values = (
            df[col]
            .astype(str)
            .str.lower()
            .map({
                "true": True,
                "false": False
            })
        )

        if values.isna().any():
            raise ValueError(
                f"Invalid Boolean values: {col}"
            )

        df[col] = values.astype(bool)

    if not df["experimental"].all():
        raise ValueError(
            "Non-experimental predictions found."
        )

    if df["confirmed_attack"].any():
        raise ValueError(
            "Confirmed attack flags found."
        )

    if df["automatic_alert_allowed"].any():
        raise ValueError(
            "Automatic alert flags found."
        )

    # Validate original anomaly decisions.

    original_if = (
        df["anomaly_score"].to_numpy()
        < ORIGINAL_THRESHOLD
    )

    if not np.array_equal(
        original_if,
        df["is_anomaly"].to_numpy()
    ):
        raise ValueError(
            "Original anomaly flags mismatch."
        )

    original_xgb = (
        df["predicted_class"]
        .ne("Benign")
        .to_numpy()
    )

    expected_agreement = np.select(
        [
            original_xgb & original_if,
            original_xgb & ~original_if,
            ~original_xgb & original_if
        ],
        [
            "Both suspicious",
            "XGBoost only",
            "Isolation Forest only"
        ],
        default="Both benign"
    )

    if not np.array_equal(
        expected_agreement,
        df["model_agreement"].to_numpy()
    ):
        raise ValueError(
            "Stored model agreement mismatch."
        )

    # Load full-precision candidate thresholds.

    if threshold_df["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate candidate IDs."
        )

    thresholds = dict(zip(
        threshold_df["candidate_id"],
        threshold_df["threshold"]
    ))

    required_candidates = [
        "original",
        "global_live_1pct",
        "global_live_2pct",
        "global_live_5pct"
    ]

    for candidate in required_candidates:

        if candidate not in thresholds:
            raise ValueError(
                f"Missing threshold: {candidate}"
            )

        if not np.isfinite(thresholds[candidate]):
            raise ValueError(
                f"Invalid threshold: {candidate}"
            )

    if thresholds["original"] != ORIGINAL_THRESHOLD:
        raise ValueError(
            "Candidate file original threshold mismatch."
        )

    for candidate in required_candidates[1:]:

        if thresholds[candidate] > ORIGINAL_THRESHOLD:
            raise ValueError(
                "Unexpected candidate threshold."
            )

    print("\nINPUT VERIFICATION")
    print("-" * 65)

    print(f"Predictions: {len(df):,}")
    print(f"Threshold candidates: {len(thresholds)}")
    print("Duplicate records: 0")
    print("Invalid numeric values: 0")
    print("Original model agreement verified.")
    print("Experimental safety flags verified.")

    for name, count in EXPECTED_COUNTS.items():
        print(f"{name}: {count:,}")

    return df, thresholds


# =====================================================
# GENERATE EXPERIMENTAL POLICIES
# =====================================================

def create_policies(thresholds):

    policies = [{
        "policy_id": "P0_baseline",
        "family": "P0",
        "description": "Original hybrid agreement",
        "threshold": ORIGINAL_THRESHOLD,
        "confidence_cutoff": 0.0,
        "spoofing_specific": False
    }]

    # P1: Confidence sensitivity.

    for confidence in CONFIDENCE_LEVELS:

        policies.append({
            "policy_id": (
                f"P1_conf_{int(confidence * 100)}"
            ),
            "family": "P1",
            "description": "Confidence prioritization",
            "threshold": ORIGINAL_THRESHOLD,
            "confidence_cutoff": confidence,
            "spoofing_specific": False
        })

    # P2-P4: Individual IF candidates.

    for family, target in [
        ("P2", 1),
        ("P3", 2),
        ("P4", 5)
    ]:

        policies.append({
            "policy_id": f"{family}_global_{target}pct",
            "family": family,
            "description": f"Global {target}% IF candidate",
            "threshold": float(
                thresholds[f"global_live_{target}pct"]
            ),
            "confidence_cutoff": 0.0,
            "spoofing_specific": False
        })

    # P5: Combined confidence and IF threshold.

    for target in [1, 2, 5]:

        for confidence in CONFIDENCE_LEVELS:

            policies.append({
                "policy_id": (
                    f"P5_if{target}_conf"
                    f"{int(confidence * 100)}"
                ),
                "family": "P5",
                "description": (
                    "Combined confidence and IF candidate"
                ),
                "threshold": float(
                    thresholds[f"global_live_{target}pct"]
                ),
                "confidence_cutoff": confidence,
                "spoofing_specific": False
            })

    # P6: Spoofing-specific review handling.

    for target in [1, 2, 5]:

        for confidence in CONFIDENCE_LEVELS:

            policies.append({
                "policy_id": (
                    f"P6_if{target}_conf"
                    f"{int(confidence * 100)}"
                ),
                "family": "P6",
                "description": (
                    "Spoofing-specific review prioritization"
                ),
                "threshold": float(
                    thresholds[f"global_live_{target}pct"]
                ),
                "confidence_cutoff": confidence,
                "spoofing_specific": True
            })

    return policies


# =====================================================
# APPLY EXPERIMENTAL REVIEW POLICY
# =====================================================

def apply_policy(df, policy):

    xgb_flag = (
        df["predicted_class"]
        .ne("Benign")
        .to_numpy()
    )

    original_if = (
        df["is_anomaly"].to_numpy(dtype=bool)
    )

    candidate_if = (
        df["anomaly_score"].to_numpy()
        < policy["threshold"]
    )

    spoofing = (
        df["predicted_class"]
        .eq("Spoofing")
        .to_numpy()
    )

    confidence = df["confidence"].to_numpy()

    confident_xgb = (
        xgb_flag
        & (confidence >= policy["confidence_cutoff"])
    )

    # Review levels:
    # 0 = No immediate review
    # 1 = Low-priority observation
    # 2 = Standard review
    # 3 = High-priority review

    levels = np.zeros(
        len(df),
        dtype=np.int8
    )

    original_flag = xgb_flag | original_if

    # Preserve every original model flag.

    levels[original_flag] = 1

    # Standard review for either candidate IF
    # or sufficiently confident XGBoost.

    levels[
        candidate_if | confident_xgb
    ] = 2

    # High-priority review requires both signals.

    levels[
        candidate_if & confident_xgb
    ] = 3

    # Experimental Spoofing-specific policy.
    #
    # Spoofing without candidate IF corroboration
    # remains visible as a low-priority observation.
    # This is not a validated attack decision rule.

    if policy["spoofing_specific"]:

        levels[
            spoofing & ~candidate_if
        ] = 1

    # Never lose an original suspicious prediction.

    if np.any(
        original_flag & (levels == 0)
    ):
        raise RuntimeError(
            "Original model flag was lost."
        )

    return levels, candidate_if


# =====================================================
# SUMMARIZE POLICY RESULTS
# =====================================================

def summarize_policy(df, policy, levels, candidate_if):

    records = []

    groups = {
        name: df["traffic_type"].eq(name).to_numpy()
        for name in EXPECTED_COUNTS
    }

    groups["All Live"] = (
        df["traffic_type"]
        .isin(LIVE_CONDITIONS)
        .to_numpy()
    )

    xgb_flag = (
        df["predicted_class"]
        .ne("Benign")
        .to_numpy()
    )

    original_if = df["is_anomaly"].to_numpy()

    original_flag = xgb_flag | original_if

    spoofing = (
        df["predicted_class"]
        .eq("Spoofing")
        .to_numpy()
    )

    for name, mask in groups.items():

        group_levels = levels[mask]

        n = int(mask.sum())

        high = int((group_levels == 3).sum())

        standard = int((group_levels == 2).sum())

        low = int((group_levels == 1).sum())

        no_review = int((group_levels == 0).sum())

        original_count = int(
            original_flag[mask].sum()
        )

        lost_flags = int(
            (original_flag & (levels == 0) & mask).sum()
        )

        if high + standard + low + no_review != n:
            raise RuntimeError(
                "Review category count mismatch."
            )

        records.append({
            "policy_id": policy["policy_id"],
            "family": policy["family"],
            "description": policy["description"],
            "traffic_type": name,
            "samples": n,

            "if_threshold": policy["threshold"],

            "confidence_cutoff":
                policy["confidence_cutoff"],

            "original_flagged": original_count,

            "candidate_if_flags": int(
                candidate_if[mask].sum()
            ),

            "high_priority": high,
            "standard_review": standard,
            "low_priority": low,
            "no_immediate_review": no_review,

            "high_priority_rate_pct":
                high / n * 100,

            "standard_review_rate_pct":
                standard / n * 100,

            "low_priority_rate_pct":
                low / n * 100,

            "active_review_count":
                high + standard,

            "active_review_rate_pct":
                (high + standard) / n * 100,

            "retained_flagged_count":
                high + standard + low,

            "original_flags_lost": lost_flags,

            "spoofing_predictions": int(
                (spoofing & mask).sum()
            ),

            "spoofing_high_priority": int(
                (spoofing & mask & (levels == 3)).sum()
            ),

            "spoofing_standard_review": int(
                (spoofing & mask & (levels == 2)).sum()
            ),

            "spoofing_low_priority": int(
                (spoofing & mask & (levels == 1)).sum()
            ),

            "experimental": True,
            "confirmed_attack": False,
            "automatic_alert_allowed": False
        })

    return records


# =====================================================
# COMPARE ALL POLICIES
# =====================================================

def create_policy_comparison(evaluation):

    live = evaluation[
        evaluation["traffic_type"] == "All Live"
    ].copy()

    baseline = live[
        live["policy_id"] == "P0_baseline"
    ].iloc[0]

    baseline_high = int(
        baseline["high_priority"]
    )

    baseline_active = int(
        baseline["active_review_count"]
    )

    live["high_priority_reduction_pct"] = (
        100 * (
            1 - live["high_priority"]
            / max(baseline_high, 1)
        )
    )

    live["active_review_reduction_pct"] = (
        100 * (
            1 - live["active_review_count"]
            / max(baseline_active, 1)
        )
    )

    # Compare worst observed condition separately
    # to avoid hiding differences in pooled results.

    conditions = evaluation[
        evaluation["traffic_type"].isin(
            LIVE_CONDITIONS
        )
    ]

    worst_case = conditions.groupby(
        "policy_id"
    )["active_review_rate_pct"].max()

    live["maximum_condition_review_rate_pct"] = (
        live["policy_id"].map(worst_case)
    )

    return live.reset_index(drop=True)


# =====================================================
# CONFIDENCE SENSITIVITY
# =====================================================

def analyze_confidence(df):

    records = []

    for name in EXPECTED_COUNTS:

        group = df[
            df["traffic_type"] == name
        ]

        suspicious = group[
            "predicted_class"
        ].ne("Benign")

        spoofing = group[
            "predicted_class"
        ].eq("Spoofing")

        for cutoff in CONFIDENCE_LEVELS:

            confident = (
                group["confidence"] >= cutoff
            )

            records.append({
                "traffic_type": name,
                "confidence_cutoff": cutoff,
                "samples": len(group),

                "confident_suspicious": int(
                    (confident & suspicious).sum()
                ),

                "confident_suspicious_rate_pct":
                    (confident & suspicious).mean() * 100,

                "confident_spoofing": int(
                    (confident & spoofing).sum()
                ),

                "confident_spoofing_rate_pct":
                    (confident & spoofing).mean() * 100
            })

    return pd.DataFrame(records)


# =====================================================
# SPOOFING REVIEW ANALYSIS
# =====================================================

def analyze_spoofing(evaluation):

    columns = [
        "policy_id",
        "family",
        "traffic_type",
        "if_threshold",
        "confidence_cutoff",
        "spoofing_predictions",
        "spoofing_high_priority",
        "spoofing_standard_review",
        "spoofing_low_priority"
    ]

    result = evaluation[columns].copy()

    denominator = result[
        "spoofing_predictions"
    ].replace(0, np.nan)

    result["spoofing_active_review_pct"] = (
        (
            result["spoofing_high_priority"]
            + result["spoofing_standard_review"]
        )
        / denominator * 100
    )

    return result


# =====================================================
# CREATE VISUALIZATIONS
# =====================================================

def create_plots(comparison, confidence):

    # Select representative policies for readability.

    selected_ids = [
        "P0_baseline",
        "P1_conf_90",
        "P2_global_1pct",
        "P3_global_2pct",
        "P4_global_5pct",
        "P5_if1_conf90",
        "P6_if1_conf90"
    ]

    selected = comparison.set_index(
        "policy_id"
    ).loc[selected_ids]

    # 1. Review category comparison.

    columns = [
        "high_priority",
        "standard_review",
        "low_priority",
        "no_immediate_review"
    ]

    percentages = (
        selected[columns]
        .div(selected["samples"], axis=0)
        * 100
    )

    ax = percentages.plot(
        kind="bar",
        stacked=True,
        figsize=(13, 7)
    )

    ax.set_title(
        "Experimental Hybrid Review Policies"
    )

    ax.set_ylabel("Live windows (%)")
    ax.set_xlabel("Policy")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "policy_comparison.png",
        dpi=150
    )

    plt.close()

    # 2. Active review workload.

    ax = selected[
        [
            "high_priority_rate_pct",
            "active_review_rate_pct"
        ]
    ].plot(
        kind="bar",
        figsize=(13, 6)
    )

    ax.set_title(
        "Experimental Review Workload"
    )

    ax.set_ylabel("Live windows (%)")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "review_rate_comparison.png",
        dpi=150
    )

    plt.close()

    # 3. Confidence sensitivity.

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, group in confidence.groupby(
        "traffic_type",
        sort=False
    ):

        ax.plot(
            group["confidence_cutoff"],
            group["confident_suspicious_rate_pct"],
            marker="o",
            label=name
        )

    ax.set_title(
        "XGBoost Confidence Sensitivity"
    )

    ax.set_xlabel("Confidence cutoff")
    ax.set_ylabel("Suspicious windows (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "confidence_sensitivity.png",
        dpi=150
    )

    plt.close(fig)

    # 4. Review workload trade-offs.
    # This is not an accuracy or recall plot.

    fig, ax = plt.subplots(figsize=(10, 7))

    for family, group in comparison.groupby(
        "family"
    ):

        ax.scatter(
            group["active_review_rate_pct"],
            group["high_priority_rate_pct"],
            label=family,
            s=55
        )

    ax.set_title(
        "Experimental Review Workload Trade-offs"
    )

    ax.set_xlabel("Active review rate (%)")
    ax.set_ylabel("High-priority review rate (%)")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "policy_tradeoffs.png",
        dpi=150
    )

    plt.close(fig)

    return 4


# =====================================================
# MAIN
# =====================================================

def main():

    print("=" * 70)
    print("SENTINELOT HYBRID POLICY EVALUATION")
    print("=" * 70)

    df, thresholds = load_inputs()

    policies = create_policies(thresholds)

    print("\nEXPERIMENTAL POLICY CONFIGURATIONS")
    print("-" * 65)

    print(f"Policy configurations: {len(policies)}")

    all_records = []

    for index, policy in enumerate(
        policies,
        start=1
    ):

        print(
            f"[{index}/{len(policies)}] "
            f"Evaluating {policy['policy_id']}"
        )

        levels, candidate_if = apply_policy(
            df,
            policy
        )

        records = summarize_policy(
            df,
            policy,
            levels,
            candidate_if
        )

        all_records.extend(records)

    evaluation = pd.DataFrame(all_records)

    if evaluation["original_flags_lost"].sum() != 0:
        raise RuntimeError(
            "One or more original flags were lost."
        )

    evaluation.to_csv(
        REPORT_DIR / "policy_evaluation.csv",
        index=False
    )

    comparison = create_policy_comparison(
        evaluation
    )

    comparison.to_csv(
        REPORT_DIR / "policy_comparison.csv",
        index=False
    )

    confidence = analyze_confidence(df)

    confidence.to_csv(
        REPORT_DIR / "confidence_sensitivity.csv",
        index=False
    )

    spoofing = analyze_spoofing(evaluation)

    spoofing.to_csv(
        REPORT_DIR / "spoofing_review_analysis.csv",
        index=False
    )

    plot_count = create_plots(
        comparison,
        confidence
    )

    # Save summary without selecting a
    # production policy.

    summary = {
        "experimental": True,

        "total_predictions": int(len(df)),

        "training_reference_rows": 5000,

        "total_live_windows": 17316,

        "policy_families": 7,

        "policy_configurations": len(policies),

        "evaluation_count": len(evaluation),

        "confidence_evaluations": len(confidence),

        "plots_generated": plot_count,

        "original_flags_lost": int(
            evaluation["original_flags_lost"].sum()
        ),

        "original_threshold": ORIGINAL_THRESHOLD,

        "production_policy_selected": False,

        "models_modified": False,

        "thresholds_modified": False,

        "backend_modified": False,

        "frontend_modified": False,

        "semantic_parity_verified": False,

        "independent_validation_performed": False,

        "attack_recall_evaluated": False,

        "confirmed_attack": False,

        "automatic_alert_allowed": False,

        "policy_configurations_detail": policies,

        "live_policy_comparison":
            comparison.to_dict(orient="records")
    }

    with open(
        REPORT_DIR / "hybrid_optimization_summary.json",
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
    print("LIVE POLICY COMPARISON")
    print("=" * 70)

    columns = [
        "policy_id",
        "high_priority",
        "standard_review",
        "low_priority",
        "no_immediate_review",
        "active_review_rate_pct",
        "original_flags_lost"
    ]

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("CONFIDENCE SENSITIVITY")
    print("=" * 70)

    print(
        confidence.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("REPRESENTATIVE SPOOFING REVIEW RESULTS")
    print("=" * 70)

    selected = spoofing[
        spoofing["traffic_type"].eq("All Live")
        &
        spoofing["policy_id"].isin([
            "P0_baseline",
            "P1_conf_90",
            "P2_global_1pct",
            "P3_global_2pct",
            "P4_global_5pct",
            "P5_if1_conf90",
            "P6_if1_conf90"
        ])
    ]

    print(
        selected[
            [
                "policy_id",
                "spoofing_predictions",
                "spoofing_high_priority",
                "spoofing_standard_review",
                "spoofing_low_priority",
                "spoofing_active_review_pct"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("HYBRID POLICY EVALUATION COMPLETE")
    print("=" * 70)

    print(f"Total predictions: {len(df):,}")
    print("Policy families: 7")
    print(f"Policy configurations: {len(policies)}")
    print(f"Policy evaluations: {len(evaluation)}")
    print(f"Confidence evaluations: {len(confidence)}")
    print(f"Plots generated: {plot_count}")

    print(
        f"Original flags lost: "
        f"{summary['original_flags_lost']}"
    )

    print(f"\nReports directory: {REPORT_DIR}")

    print("\nNo production policy selected.")
    print("No models or thresholds modified.")
    print("No backend or frontend changes.")
    print("No automatic alerts generated.")

    print(
        "Review workload results are experimental."
    )

    print(
        "Independent attack validation is required "
        "before deployment."
    )


if __name__ == "__main__":
    main()
