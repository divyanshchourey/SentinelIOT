
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TEST_DIR = ROOT / "ml/dataset/processed/model_ready/test"
ARTIFACTS = ROOT / "ml/artifacts"

SCHEMA_PATH = ARTIFACTS / "candidate_feature_schema.json"

XGB_PATH = (
    ARTIFACTS / "models/sentinelot_xgboost.json"
)

IF_PATH = (
    ARTIFACTS / "models/sentinelot_isolation_forest_bundle.joblib"
)

REPORT_DIR = ROOT / "lab/reports/attack_demonstration"

CLASS_NAMES = [
    "Benign",
    "DDoS",
    "DoS",
    "Mirai",
    "Reconnaissance",
    "Spoofing",
    "Web-based",
    "BruteForce",
]

AVAILABLE_CLASSES = CLASS_NAMES[:-1]

SEED = 42


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    with SCHEMA_PATH.open(encoding="utf-8") as f:
        schema = json.load(f)

    features = schema["candidate_features"]

    model = xgb.Booster()
    model.load_model(str(XGB_PATH))

    bundle = joblib.load(IF_PATH)

    if model.feature_names != features:
        raise ValueError("XGBoost feature schema mismatch")

    if list(bundle["features"]) != features:
        raise ValueError("Isolation Forest feature schema mismatch")

    if list(bundle["class_names"]) != ["Benign", "Attack"]:
        raise ValueError("Isolation Forest class mapping mismatch")

    with (ARTIFACTS / "label_mapping.json").open(encoding="utf-8") as f:
        label_mapping = json.load(f)

    expected_mapping = {name: index for index, name in enumerate(CLASS_NAMES)}
    if label_mapping != expected_mapping:
        raise ValueError("XGBoost class mapping mismatch")

    if len(features) != 38:
        raise ValueError("Expected exactly 38 features")

    return model, bundle, features


# ============================================================
# SAMPLE HELD-OUT TEST DATA
# ============================================================

def load_samples(category, count, features):

    files = sorted(
        (TEST_DIR / category).glob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No test files for {category}"
        )

    rng = np.random.default_rng(SEED)

    # Sample across files without using prediction results.
    # Limit the number of files to keep demonstration fast.

    selected = rng.choice(
        len(files),
        size=min(5, len(files)),
        replace=False,
    )

    frames = []

    columns = features + [
        "label",
        "category",
        "attack_type",
        "source_file",
    ]

    for index in selected:

        file = files[int(index)]

        df = pd.read_parquet(
            file,
            columns=columns,
        )

        if not df.empty:
            frames.append(
                df.sample(
                    n=min(count, len(df)),
                    random_state=SEED,
                )
            )

    if not frames:
        raise ValueError(f"No records for {category}")

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    if len(combined) < count:
        raise ValueError(
            f"Insufficient samples for {category}"
        )

    samples = combined.sample(
        n=count,
        random_state=SEED,
    ).reset_index(drop=True)

    expected_label = CLASS_NAMES.index(category)

    if not samples["category"].eq(category).all():
        raise ValueError("Unexpected category metadata")

    if not samples["label"].eq(expected_label).all():
        raise ValueError("Unexpected numeric labels")

    return samples


# ============================================================
# HYBRID AGREEMENT
# ============================================================

def get_agreement(xgb_attack, if_attack):

    if xgb_attack and if_attack:
        return "Both suspicious"

    if xgb_attack:
        return "XGBoost only"

    if if_attack:
        return "Isolation Forest only"

    return "Both benign"


# ============================================================
# EVALUATE SAMPLES
# ============================================================

def evaluate(samples, model, bundle, features):

    X = samples[features].astype(np.float32)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid feature values")

    matrix = xgb.DMatrix(
        X,
        feature_names=features,
    )

    best_iteration = model.attr("best_iteration")

    prediction_options = {}

    if best_iteration is not None:
        prediction_options["iteration_range"] = (
            0,
            int(best_iteration) + 1,
        )

    probabilities = model.predict(
        matrix,
        **prediction_options,
    )

    predicted_ids = np.argmax(
        probabilities,
        axis=1,
    )

    confidence = np.max(
        probabilities,
        axis=1,
    )

    if_model = bundle["model"]

    threshold = float(
        bundle["anomaly_threshold"]
    )

    scores = if_model.score_samples(X.to_numpy())

    anomaly_flags = scores < threshold

    contributions = model.predict(
        matrix,
        pred_contribs=True,
        strict_shape=True,
        **prediction_options,
    )

    expected_shape = (
        len(samples),
        len(CLASS_NAMES),
        len(features) + 1,
    )

    if contributions.shape != expected_shape:
        raise ValueError(
            f"Unexpected SHAP shape: {contributions.shape}"
        )

    results = []

    for i in range(len(samples)):

        actual = str(samples.iloc[i]["category"])

        predicted_id = int(predicted_ids[i])

        predicted = CLASS_NAMES[predicted_id]

        xgb_attack = predicted != "Benign"

        if_attack = bool(anomaly_flags[i])

        shap_values = contributions[
            i, predicted_id, :-1
        ]

        top_indices = np.argsort(
            np.abs(shap_values)
        )[-5:][::-1]

        explanations = [
            {
                "feature": features[int(j)],
                "contribution": float(shap_values[j]),
                "feature_value": float(X.iloc[i, j]),
            }
            for j in top_indices
        ]

        results.append({
            "sample_id": i + 1,
            "evaluation_mode": "recorded_test_data",
            "actual_class": actual,
            "attack_subtype": str(
                samples.iloc[i]["attack_type"]
            ),
            "source_file": str(
                samples.iloc[i]["source_file"]
            ),
            "predicted_class": predicted,
            "confidence": float(confidence[i]),
            "anomaly_score": float(scores[i]),
            "anomaly_threshold": threshold,
            "is_anomaly": if_attack,
            "model_agreement": get_agreement(
                xgb_attack,
                if_attack,
            ),
            "correct_classification": actual == predicted,
            "shap_explanation": explanations,
            "experimental": True,
            "confirmed_live_attack": False,
            "automatic_alert_allowed": False,
        })

    return results


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(results):

    df = pd.DataFrame(results)

    actual = df["actual_class"]
    predicted = df["predicted_class"]

    accuracy = accuracy_score(actual, predicted)

    print("\n" + "=" * 65)
    print("SENTINELOT - RECORDED ATTACK DEMONSTRATION")
    print("=" * 65)

    print(f"Total samples : {len(df)}")
    print(f"Correct       : {df['correct_classification'].sum()}")
    print(f"Incorrect     : {(~df['correct_classification']).sum()}")
    print(f"Accuracy      : {accuracy * 100:.2f}%")

    print("\nACTUAL CLASS DISTRIBUTION")
    print(actual.value_counts().to_string())

    print("\nPREDICTED CLASS DISTRIBUTION")
    print(predicted.value_counts().to_string())

    print("\nHYBRID MODEL AGREEMENT")
    print(df["model_agreement"].value_counts().to_string())

    print("\nPER-CATEGORY RESULTS")

    for category, group in df.groupby("actual_class"):

        correct = int(
            group["correct_classification"].sum()
        )

        total = len(group)

        anomalies = int(
            group["is_anomaly"].sum()
        )

        print(
            f"{category:16s} | "
            f"Correct: {correct:3d}/{total:3d} | "
            f"Accuracy: {correct / total * 100:6.2f}% | "
            f"IF anomalies: {anomalies}"
        )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual,
            predicted,
            labels=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("\nCONFUSION MATRIX")

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=CLASS_NAMES,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    print(matrix_df.to_string())

    print("\nEXAMPLE SHAP EXPLANATION")
    print("First sampled record (not cherry-picked)")

    example = results[0]

    print("Actual class   :", example["actual_class"])
    print("Predicted class:", example["predicted_class"])
    print("Confidence     :", example["confidence"])
    print("Anomaly score  :", example["anomaly_score"])
    print("Agreement      :", example["model_agreement"])

    for item in example["shap_explanation"]:

        print(
            f"  {item['feature']:20s} "
            f"{item['contribution']:+.6f}"
        )

    return df, matrix_df, accuracy


# ============================================================
# SAVE REPORTS
# ============================================================

def save_reports(results, df, matrix, accuracy, category):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    prefix = f"{category}_{timestamp}"

    csv_path = REPORT_DIR / f"{prefix}_predictions.csv"
    json_path = REPORT_DIR / f"{prefix}_results.json"
    matrix_path = REPORT_DIR / f"{prefix}_confusion_matrix.csv"

    csv_df = df.copy()

    csv_df["shap_explanation"] = csv_df[
        "shap_explanation"
    ].apply(json.dumps)

    csv_df.to_csv(csv_path, index=False)

    matrix.to_csv(matrix_path)

    summary = {
        "mode": "recorded_test_data",
        "category": category,
        "random_seed": SEED,
        "total_samples": len(results),
        "accuracy": float(accuracy),
        "correct": int(df["correct_classification"].sum()),
        "confirmed_live_attacks": 0,
        "automatic_alerts_generated": 0,
        "predictions": results,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            summary,
            f,
            indent=2,
            allow_nan=False,
        )

    print("\nREPORTS SAVED")
    print(csv_path)
    print(json_path)
    print(matrix_path)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="SentinelOT recorded attack demonstration"
    )

    parser.add_argument(
        "--category",
        choices=AVAILABLE_CLASSES + ["all"],
        default="all",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be positive")

    model, bundle, features = load_models()

    categories = (
        AVAILABLE_CLASSES
        if args.category == "all"
        else [args.category]
    )

    frames = []

    for category in categories:

        print(f"Loading {category} test samples...")

        frames.append(
            load_samples(
                category,
                args.samples,
                features,
            )
        )

    samples = pd.concat(
        frames,
        ignore_index=True,
    )

    results = evaluate(
        samples,
        model,
        bundle,
        features,
    )

    df, matrix, accuracy = display_results(results)

    save_reports(
        results,
        df,
        matrix,
        accuracy,
        args.category,
    )

    print("\nDEMONSTRATION COMPLETED")
    print("Recorded test data only.")
    print("No network attacks executed.")
    print("No backend uploads performed.")
    print("No security alerts generated.")


if __name__ == "__main__":
    main()
