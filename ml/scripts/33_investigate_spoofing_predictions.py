
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS = ROOT / "ml" / "artifacts"
MODELS = ARTIFACTS / "models"

SCHEMA_PATH = ARTIFACTS / "candidate_feature_schema.json"
LABEL_PATH = ARTIFACTS / "label_mapping.json"

XGB_PATH = MODELS / "sentinelot_xgboost.json"

IF_PATH = (
    MODELS /
    "sentinelot_isolation_forest_bundle.joblib"
)

CALIBRATION = ROOT / "lab" / "calibration"

REPORT_DIR = (
    CALIBRATION / "reports"
    / "spoofing_investigation"
)

DRIFT_PATH = (
    CALIBRATION / "reports"
    / "training_live_comparison"
    / "training_live_comparison.csv"
)

TRAIN_PATH = (
    ROOT / "ml" / "dataset"
    / "processed" / "model_ready"
    / "train" / "Benign"
    / "Benign_Final_train.parquet"
)

PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# CONFIGURATION
# =====================================================

LIVE_DATASETS = {
    "Idle": (
        CALIBRATION / "idle"
        / "reference_candidate_10_idle_001.csv"
    ),
    "Browsing": (
        CALIBRATION / "browsing"
        / "reference_candidate_10_browsing_001.csv"
    ),
    "Streaming": (
        CALIBRATION / "streaming"
        / "reference_candidate_10_streaming_001.csv"
    ),
}

TRAIN_SAMPLE_SIZE = 5000

RANDOM_SEED = 42

BATCH_SIZE = 512

EXPECTED_SKLEARN_VERSION = "1.9.1"


# =====================================================
# LOAD JSON
# =====================================================

def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =====================================================
# LOAD MODELS
# =====================================================

def load_models():

    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:

        raise RuntimeError(
            "Unexpected scikit-learn version: "
            f"{sklearn.__version__}"
        )

    schema = load_json(SCHEMA_PATH)

    features = schema["candidate_features"]

    if len(features) != 38 or len(set(features)) != 38:
        raise ValueError("Invalid feature schema.")

    label_mapping = load_json(LABEL_PATH)

    if sorted(label_mapping.values()) != list(range(8)):
        raise ValueError("Invalid class mapping.")

    class_names = [
        name for name, idx in sorted(
            label_mapping.items(),
            key=lambda item: item[1]
        )
    ]

    spoofing_id = label_mapping["Spoofing"]

    # Load XGBoost
    booster = xgb.Booster()

    booster.load_model(str(XGB_PATH))

    booster.set_param({"device": "cpu"})

    if booster.num_features() != len(features):
        raise ValueError("XGBoost feature count mismatch.")

    if booster.feature_names != features:
        raise ValueError("XGBoost feature order mismatch.")

    best_iteration = booster.attr("best_iteration")

    if best_iteration is None:
        raise ValueError("Missing best_iteration.")

    rounds = int(best_iteration) + 1

    if rounds > booster.num_boosted_rounds():
        raise ValueError("Invalid inference round count.")

    # Load trusted local Isolation Forest bundle
    bundle = joblib.load(IF_PATH)

    if list(bundle["features"]) != features:
        raise ValueError(
            "Isolation Forest feature order mismatch."
        )

    isolation_forest = bundle["model"]

    threshold = float(bundle["anomaly_threshold"])

    if not np.isfinite(threshold):
        raise ValueError("Invalid anomaly threshold.")

    if isolation_forest.n_features_in_ != len(features):
        raise ValueError(
            "Isolation Forest feature count mismatch."
        )

    if hasattr(isolation_forest, "feature_names_in_"):

        if list(isolation_forest.feature_names_in_) != features:
            raise ValueError(
                "Isolation Forest fitted feature order mismatch."
            )

    print("\nMODEL VERIFICATION")
    print("-" * 65)

    print(f"XGBoost version: {xgb.__version__}")
    print(f"Scikit-learn version: {sklearn.__version__}")
    print(f"Features: {len(features)}")
    print(f"Classes: {class_names}")
    print(f"Stored boosting rounds: {booster.num_boosted_rounds()}")
    print(f"Inference boosting rounds: {rounds}")
    print(f"Isolation Forest threshold: {threshold}")

    return {
        "features": features,
        "class_names": class_names,
        "spoofing_id": spoofing_id,
        "booster": booster,
        "isolation_forest": isolation_forest,
        "threshold": threshold,
        "rounds": rounds,
    }


# =====================================================
# VALIDATE FEATURE DATA
# =====================================================

def validate_data(df, features, name):

    if df.empty:
        raise ValueError(f"Empty dataset: {name}")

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
    ).astype(np.float32)

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(
            f"{name}: invalid numeric values."
        )

    return df.reset_index(drop=True)


# =====================================================
# LOAD REFERENCE AND LIVE DATASETS
# =====================================================

def load_datasets(features):

    training = pd.read_parquet(
        TRAIN_PATH,
        columns=features
    )

    training = validate_data(
        training,
        features,
        "Training"
    )

    sample_size = min(
        TRAIN_SAMPLE_SIZE,
        len(training)
    )

    training_sample = training.sample(
        n=sample_size,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    datasets = {
        "Training Reference": training_sample
    }

    del training

    for name, path in LIVE_DATASETS.items():

        df = pd.read_csv(path)

        datasets[name] = validate_data(
            df,
            features,
            name
        )

    return datasets


# =====================================================
# MODEL AGREEMENT
# =====================================================

def get_agreement(predicted_class, is_anomaly):

    xgb_suspicious = predicted_class != "Benign"

    if xgb_suspicious and is_anomaly:
        return "Both suspicious"

    if xgb_suspicious:
        return "XGBoost only"

    if is_anomaly:
        return "Isolation Forest only"

    return "Both benign"


# =====================================================
# MODEL INFERENCE AND SHAP ANALYSIS
# =====================================================

def analyze_dataset(name, df, models):

    features = models["features"]
    classes = models["class_names"]

    booster = models["booster"]
    isolation_forest = models["isolation_forest"]

    threshold = models["threshold"]
    spoofing_id = models["spoofing_id"]
    rounds = models["rounds"]

    prediction_records = []

    shap_abs_sum = np.zeros(len(features))
    shap_signed_sum = np.zeros(len(features))
    shap_positive_count = np.zeros(len(features))

    spoofing_feature_sum = np.zeros(len(features))

    spoofing_count = 0

    print("\n" + "=" * 65)
    print(f"ANALYZING {name.upper()}")
    print("=" * 65)

    print(f"Rows: {len(df):,}")

    for start in range(0, len(df), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(df))

        batch = df.iloc[start:end]

        matrix = xgb.DMatrix(
            batch,
            feature_names=features
        )

        probabilities = booster.predict(
            matrix,
            iteration_range=(0, rounds),
            strict_shape=True
        )

        if probabilities.shape != (len(batch), len(classes)):
            raise ValueError(
                "Unexpected prediction shape."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid model probabilities.")

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(
                probabilities.sum(axis=1),
                1.0,
                atol=1e-5
            )
        ):
            raise ValueError(
                "Model output is not multiclass probabilities."
            )

        predicted_ids = probabilities.argmax(axis=1)

        confidence = probabilities.max(axis=1)

        scores = isolation_forest.score_samples(batch)

        if not np.isfinite(scores).all():
            raise ValueError("Invalid anomaly scores.")

        anomaly_flags = scores < threshold

        spoofing_mask = predicted_ids == spoofing_id

        # Calculate SHAP only for Spoofing predictions.
        if spoofing_mask.any():

            spoofing_batch = batch.iloc[
                np.flatnonzero(spoofing_mask)
            ]

            spoofing_matrix = xgb.DMatrix(
                spoofing_batch,
                feature_names=features
            )

            contributions = booster.predict(
                spoofing_matrix,
                pred_contribs=True,
                iteration_range=(0, rounds),
                strict_shape=True
            )

            expected_shape = (
                len(spoofing_batch),
                len(classes),
                len(features) + 1
            )

            if contributions.shape != expected_shape:

                raise ValueError(
                    "Unexpected SHAP shape: "
                    f"{contributions.shape}"
                )

            # Exclude final bias column.
            spoofing_shap = contributions[
                :, spoofing_id, :-1
            ].astype(np.float64)

            if not np.isfinite(spoofing_shap).all():
                raise ValueError("Invalid SHAP values.")

            shap_abs_sum += np.abs(
                spoofing_shap
            ).sum(axis=0)

            shap_signed_sum += spoofing_shap.sum(axis=0)

            shap_positive_count += (
                spoofing_shap > 0
            ).sum(axis=0)

            spoofing_feature_sum += (
                spoofing_batch.to_numpy(
                    dtype=np.float64
                ).sum(axis=0)
            )

            spoofing_count += len(spoofing_batch)

        # Store individual model predictions.
        for i in range(len(batch)):

            predicted_class = classes[predicted_ids[i]]

            is_anomaly = bool(anomaly_flags[i])

            record = {
                "traffic_type": name,

                "row_number": start + i + 1,

                "predicted_class": predicted_class,

                "confidence": float(confidence[i]),

                "spoofing_probability": float(
                    probabilities[i, spoofing_id]
                ),

                "anomaly_score": float(scores[i]),

                "anomaly_threshold": threshold,

                "is_anomaly": is_anomaly,

                "model_agreement": get_agreement(
                    predicted_class,
                    is_anomaly
                ),

                "experimental": True,

                "confirmed_attack": False,

                "automatic_alert_allowed": False,
            }

            for class_id, class_name in enumerate(classes):

                record[f"probability_{class_name}"] = float(
                    probabilities[i, class_id]
                )

            prediction_records.append(record)

        if end == len(df) or end % (BATCH_SIZE * 10) == 0:

            print(
                f"Processed: {end:,}/{len(df):,}"
            )

    predictions = pd.DataFrame(prediction_records)

    shap_records = []

    if spoofing_count > 0:

        for i, feature in enumerate(features):

            shap_records.append({
                "traffic_type": name,

                "feature": feature,

                "spoofing_predictions": spoofing_count,

                "mean_absolute_shap": float(
                    shap_abs_sum[i] / spoofing_count
                ),

                "mean_signed_shap": float(
                    shap_signed_sum[i] / spoofing_count
                ),

                "positive_shap_percentage": float(
                    shap_positive_count[i]
                    / spoofing_count * 100
                ),

                "mean_feature_value": float(
                    spoofing_feature_sum[i]
                    / spoofing_count
                ),
            })

    print(f"Spoofing predictions: {spoofing_count:,}")

    return predictions, shap_records


# =====================================================
# CREATE PREDICTION SUMMARY
# =====================================================

def summarize_predictions(predictions, class_names):

    records = []

    for name, group in predictions.groupby(
        "traffic_type",
        sort=False
    ):

        total = len(group)

        spoofing = group["predicted_class"].eq("Spoofing")

        suspicious = group["predicted_class"].ne("Benign")

        anomalies = group["is_anomaly"]

        agreement = group["model_agreement"]

        record = {
            "traffic_type": name,

            "total_windows": total,

            "spoofing_predictions": int(spoofing.sum()),

            "spoofing_rate_pct": float(
                spoofing.mean() * 100
            ),

            "xgboost_suspicious": int(suspicious.sum()),

            "xgboost_suspicious_rate_pct": float(
                suspicious.mean() * 100
            ),

            "isolation_forest_anomalies": int(
                anomalies.sum()
            ),

            "isolation_forest_anomaly_rate_pct": float(
                anomalies.mean() * 100
            ),

            "both_suspicious": int(
                agreement.eq("Both suspicious").sum()
            ),

            "xgboost_only": int(
                agreement.eq("XGBoost only").sum()
            ),

            "isolation_forest_only": int(
                agreement.eq("Isolation Forest only").sum()
            ),

            "both_benign": int(
                agreement.eq("Both benign").sum()
            ),

            "spoofing_without_if_anomaly": int(
                (spoofing & ~anomalies).sum()
            ),

            "mean_confidence": float(
                group["confidence"].mean()
            ),

            "mean_spoofing_probability": float(
                group["spoofing_probability"].mean()
            ),

            "mean_anomaly_score": float(
                group["anomaly_score"].mean()
            ),

            "anomaly_score_p01": float(
                group["anomaly_score"].quantile(0.01)
            ),

            "anomaly_score_p05": float(
                group["anomaly_score"].quantile(0.05)
            ),

            "anomaly_score_median": float(
                group["anomaly_score"].median()
            ),
        }

        for class_name in class_names:

            record[f"class_{class_name}"] = int(
                group["predicted_class"].eq(class_name).sum()
            )

        records.append(record)

    return pd.DataFrame(records)


# =====================================================
# COMBINE SHAP AND DISTRIBUTION DRIFT
# =====================================================

def combine_drift_and_shap(shap_df):

    drift = pd.read_csv(DRIFT_PATH)

    columns = [
        "traffic_type",
        "feature",
        "ks_statistic",
        "drift_level",
        "training_mean",
        "live_mean",
        "outside_training_p01_p99_pct",
        "outside_training_min_max_pct",
    ]

    live_shap = shap_df[
        shap_df["traffic_type"] != "Training Reference"
    ]

    merged = live_shap.merge(
        drift[columns],
        on=["traffic_type", "feature"],
        how="left",
        validate="one_to_one"
    )

    if merged["ks_statistic"].isna().any():
        raise ValueError("Missing drift statistics.")

    # Exploratory prioritization score only.
    merged["drift_shap_priority"] = (
        merged["ks_statistic"]
        * merged["mean_absolute_shap"]
    )

    return merged.sort_values(
        ["traffic_type", "drift_shap_priority"],
        ascending=[True, False]
    )


# =====================================================
# PLOTS
# =====================================================

def create_plots(predictions, summary, shap_df):

    plot_count = 0

    # 1. Class distribution
    class_distribution = pd.crosstab(
        predictions["traffic_type"],
        predictions["predicted_class"],
        normalize="index"
    ) * 100

    ax = class_distribution.plot(
        kind="bar",
        stacked=True,
        figsize=(11, 6)
    )

    ax.set_title("Model Classification Distribution")
    ax.set_ylabel("Predictions (%)")
    ax.set_xlabel("Traffic condition")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "class_distribution.png",
        dpi=150
    )

    plt.close()

    plot_count += 1

    # 2. Model flag rates
    rate_columns = [
        "spoofing_rate_pct",
        "xgboost_suspicious_rate_pct",
        "isolation_forest_anomaly_rate_pct"
    ]

    ax = summary.set_index(
        "traffic_type"
    )[rate_columns].plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title("Model Flag Rates")
    ax.set_ylabel("Percentage")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "model_flag_rates.png",
        dpi=150
    )

    plt.close()

    plot_count += 1

    # 3. Anomaly score distribution
    groups = list(
        predictions.groupby(
            "traffic_type",
            sort=False
        )
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.boxplot([
        group["anomaly_score"].to_numpy()
        for _, group in groups
    ])

    ax.set_xticks(range(1, len(groups) + 1))

    ax.set_xticklabels([
        name for name, _ in groups
    ])

    threshold = predictions[
        "anomaly_threshold"
    ].iloc[0]

    ax.axhline(
        threshold,
        linestyle="--",
        label="Existing anomaly threshold"
    )

    ax.set_title("Isolation Forest Anomaly Scores")
    ax.set_ylabel("Anomaly score")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "anomaly_score_distribution.png",
        dpi=150
    )

    plt.close(fig)

    plot_count += 1

    # 4. Model agreement
    agreement = pd.crosstab(
        predictions["traffic_type"],
        predictions["model_agreement"],
        normalize="index"
    ) * 100

    ax = agreement.plot(
        kind="bar",
        stacked=True,
        figsize=(11, 6)
    )

    ax.set_title("Hybrid Model Agreement")
    ax.set_ylabel("Percentage")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "model_agreement.png",
        dpi=150
    )

    plt.close()

    plot_count += 1

    # 5. Spoofing probability distribution
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.boxplot([
        group["spoofing_probability"].to_numpy()
        for _, group in groups
    ])

    ax.set_xticks(range(1, len(groups) + 1))

    ax.set_xticklabels([
        name for name, _ in groups
    ])

    ax.set_title("Spoofing Model Probability")
    ax.set_ylabel("Uncalibrated probability")
    ax.set_ylim(0, 1)

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "spoofing_probability.png",
        dpi=150
    )

    plt.close(fig)

    plot_count += 1

    # SHAP plots for conditions with Spoofing predictions.
    for name, group in shap_df.groupby("traffic_type"):

        top = group.nlargest(
            15,
            "mean_absolute_shap"
        ).sort_values("mean_absolute_shap")

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            top["feature"],
            top["mean_absolute_shap"]
        )

        ax.set_title(
            f"Spoofing SHAP Importance: {name}"
        )

        ax.set_xlabel(
            "Mean Absolute SHAP (class margin)"
        )

        fig.tight_layout()

        safe_name = name.lower().replace(" ", "_")

        fig.savefig(
            PLOT_DIR / f"shap_{safe_name}.png",
            dpi=150
        )

        plt.close(fig)

        plot_count += 1

    return plot_count


# =====================================================
# MAIN
# =====================================================

def main():

    print("=" * 70)
    print("SENTINELOT SPOOFING PREDICTION INVESTIGATION")
    print("=" * 70)

    models = load_models()

    datasets = load_datasets(
        models["features"]
    )

    all_predictions = []
    all_shap = []

    for name, df in datasets.items():

        predictions, shap_records = analyze_dataset(
            name,
            df,
            models
        )

        all_predictions.append(predictions)

        all_shap.extend(shap_records)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions.to_csv(
        REPORT_DIR / "offline_predictions.csv",
        index=False
    )

    summary = summarize_predictions(
        predictions,
        models["class_names"]
    )

    summary.to_csv(
        REPORT_DIR / "prediction_summary.csv",
        index=False
    )

    shap_columns = [
        "traffic_type",
        "feature",
        "spoofing_predictions",
        "mean_absolute_shap",
        "mean_signed_shap",
        "positive_shap_percentage",
        "mean_feature_value"
    ]

    shap_df = pd.DataFrame(
        all_shap,
        columns=shap_columns
    )

    shap_df = shap_df.sort_values(
        ["traffic_type", "mean_absolute_shap"],
        ascending=[True, False]
    )

    shap_df.to_csv(
        REPORT_DIR / "spoofing_shap_importance.csv",
        index=False
    )

    drift_shap = combine_drift_and_shap(
        shap_df
    )

    drift_shap.to_csv(
        REPORT_DIR / "drift_shap_comparison.csv",
        index=False
    )

    plot_count = create_plots(
        predictions,
        summary,
        shap_df
    )

    # Save JSON summary.
    report = {
        "experimental": True,

        "semantic_parity_verified": False,

        "confirmed_attack": False,

        "automatic_alert_allowed": False,

        "models_modified": False,

        "thresholds_modified": False,

        "inference_rounds": models["rounds"],

        "anomaly_threshold": models["threshold"],

        "training_reference_rows": len(
            datasets["Training Reference"]
        ),

        "training_reference_is_in_sample": True,

        "total_live_windows": sum(
            len(df)
            for name, df in datasets.items()
            if name != "Training Reference"
        ),

        "total_predictions": len(predictions),

        "plots_generated": plot_count,

        "traffic_summary": summary.to_dict(
            orient="records"
        ),
    }

    with open(
        REPORT_DIR / "investigation_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("PREDICTION SUMMARY")
    print("=" * 70)

    display_columns = [
        "traffic_type",
        "total_windows",
        "spoofing_predictions",
        "spoofing_rate_pct",
        "xgboost_suspicious_rate_pct",
        "isolation_forest_anomaly_rate_pct",
        "mean_confidence"
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("MODEL AGREEMENT SUMMARY")
    print("=" * 70)

    print(
        summary[
            [
                "traffic_type",
                "both_suspicious",
                "xgboost_only",
                "isolation_forest_only",
                "both_benign",
                "spoofing_without_if_anomaly"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("TOP SPOOFING SHAP FEATURES")
    print("=" * 70)

    for name, group in shap_df.groupby("traffic_type"):

        print(f"\n{name}:")

        print(
            group.head(10)[
                [
                    "feature",
                    "mean_absolute_shap",
                    "mean_signed_shap",
                    "positive_shap_percentage"
                ]
            ].round(6).to_string(index=False)
        )

    print("\n" + "=" * 70)
    print("TOP DRIFT-SHAP INVESTIGATION PRIORITIES")
    print("=" * 70)

    for name, group in drift_shap.groupby("traffic_type"):

        print(f"\n{name}:")

        print(
            group.head(10)[
                [
                    "feature",
                    "ks_statistic",
                    "mean_absolute_shap",
                    "mean_signed_shap",
                    "drift_shap_priority"
                ]
            ].round(6).to_string(index=False)
        )

    print("\n" + "=" * 70)
    print("SPOOFING INVESTIGATION COMPLETE")
    print("=" * 70)

    print(
        f"Training reference rows: "
        f"{report['training_reference_rows']:,}"
    )

    print(
        f"Live windows analyzed: "
        f"{report['total_live_windows']:,}"
    )

    print(
        f"Total predictions: "
        f"{report['total_predictions']:,}"
    )

    print(f"Plots generated: {plot_count}")

    print(f"Reports directory: {REPORT_DIR}")

    print("\nNo models or thresholds were modified.")

    print("No predictions were uploaded to the backend.")

    print(
        "Experimental analysis only. "
        "Model flags are not confirmed attacks."
    )


if __name__ == "__main__":
    main()
