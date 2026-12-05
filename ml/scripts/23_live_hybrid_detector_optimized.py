from pathlib import Path
from datetime import datetime, timezone
import argparse
import subprocess
import sys
import time
import json
import uuid
import urllib.request
import urllib.error
from dotenv import dotenv_values
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import sklearn
# =====================================================
# CONFIGURATION
# =====================================================
ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "ml" / "scripts"
ARTIFACTS = ROOT / "ml" / "artifacts"
MODELS = ARTIFACTS / "models"
FEATURE_DIR = ROOT / "lab" / "features"
REPORT_DIR = ROOT / "lab" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
CAPTURE_SCRIPT = SCRIPTS / "17_live_feature_extractor.py"
EXTRACTOR_SCRIPT = SCRIPTS / "21_ciciot_reference_extractor.py"
REPORT_FILE = REPORT_DIR / "live_hybrid_predictions.jsonl"
# =====================================================
# LOAD MODELS
# =====================================================
def load_models():
    if sklearn.__version__ != "1.9.1":
        raise RuntimeError(
            "Use the backend virtual environment "
            "with scikit-learn 1.9.1"
        )
    schema = json.loads(
        (ARTIFACTS / "candidate_feature_schema.json")
        .read_text(encoding="utf-8")
    )
    features = schema["candidate_features"]
    mapping = json.loads(
        (ARTIFACTS / "label_mapping.json")
        .read_text(encoding="utf-8")
    )
    labels = {int(v): k for k, v in mapping.items()}
    booster = xgb.Booster()
    booster.load_model(
        str(MODELS / "sentinelot_xgboost.json")
    )
    booster.set_param({"device": "cpu"})
    bundle = joblib.load(
        MODELS / "sentinelot_isolation_forest_bundle.joblib"
    )
    isolation = bundle["model"]
    threshold = float(bundle["anomaly_threshold"])
    assert len(features) == 38
    assert booster.num_features() == 38
    assert booster.feature_names == features
    assert bundle["features"] == features
    assert isolation.n_features_in_ == 38
    assert list(isolation.feature_names_in_) == features
    best_iteration = int(
        booster.attr("best_iteration")
    ) + 1
    print("XGBoost loaded successfully")
    print("Isolation Forest loaded successfully")
    print("Features:", len(features))
    print("Boosting rounds:", best_iteration)
    print("Anomaly threshold:", threshold)
    return (
        booster, isolation, features,
        labels, threshold, best_iteration
    )
# =====================================================
# CAPTURE NETWORK TRAFFIC
# =====================================================
def capture_packets(interface, duration, client_ip):
    existing = set(
        FEATURE_DIR.glob("raw_packets_*.csv")
    )
    command = [
        sys.executable,
        str(CAPTURE_SCRIPT),
        "--interface", interface,
        "--duration", str(duration)
    ]
    if client_ip:
        command.extend(["--client-ip", client_ip])
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        errors="replace"
    )
    print(completed.stdout)
    if completed.stderr:
        print(completed.stderr)
    if "RAW FEATURE COLLECTION COMPLETE" not in completed.stdout:
        raise RuntimeError("Capture did not complete successfully")
    created = set(
        FEATURE_DIR.glob("raw_packets_*.csv")
    ) - existing
    if len(created) != 1:
        raise RuntimeError(
            "Could not uniquely identify new capture CSV"
        )
    return created.pop()
# =====================================================
# FEATURE EXTRACTION
# =====================================================
def extract_features(raw_file):
    output = raw_file.parent / (
        f"reference_candidate_10_{raw_file.stem}.csv"
    )
    subprocess.run(
        [
            sys.executable,
            str(EXTRACTOR_SCRIPT),
            "--input", str(raw_file),
            "--window", "10"
        ],
        cwd=ROOT,
        check=True
    )
    if not output.is_file():
        raise FileNotFoundError(output)
    return output
# =====================================================
# HYBRID INFERENCE
# =====================================================
API_URL = "http://127.0.0.1:8000/events/ml"


def upload_predictions(results):
    # The JSONL report is written before any network request.
    key = dotenv_values(ROOT / "SentinelOT" / ".env").get("INGEST_KEY")
    counts = {"stored": 0, "duplicate": 0, "failed": 0}
    if not key:
        print("[UPLOAD] Missing INGEST_KEY; records retained locally.")
        return False
    for index, event in enumerate(results):
        payload = json.dumps(event, allow_nan=False).encode("utf-8")
        status = None
        stop = False
        for attempt in range(3):
            request = urllib.request.Request(
                API_URL, data=payload, method="POST",
                headers={"Content-Type": "application/json", "x-api-key": key}
            )
            try:
                with urllib.request.urlopen(request, timeout=5) as response:
                    result = json.load(response)
                status = result.get("status")
                if status not in ("stored", "duplicate"):
                    raise ValueError("Unexpected API response")
                if result.get("event_id") != event["event_id"]:
                    raise ValueError("API event ID mismatch")
                break
            except urllib.error.HTTPError as error:
                status = None
                print(f"[UPLOAD] HTTP {error.code}: {event['event_id']}")
                if error.code in (401, 403):
                    stop = True
                    break
                if error.code < 500 and error.code != 429:
                    break
            except (OSError, ValueError) as error:
                status = None
                print(f"[UPLOAD] Attempt {attempt + 1}: {error}")
            if attempt < 2:
                time.sleep(2 ** attempt)
        if status in ("stored", "duplicate"):
            counts[status] += 1
        else:
            counts["failed"] += 1
            # Stop this batch on persistent failure; replay local report later.
            counts["failed"] += len(results) - index - 1
            break
    print("API UPLOAD SUMMARY:", counts)
    if counts["failed"]:
        print("Unsent records retained in JSONL. Recover with 30_upload_ml_predictions.py.")
    return counts["failed"] == 0


def predict(feature_file, models, upload=False):
    (
        booster, isolation, features,
        labels, threshold, best_iteration
    ) = models
    df = pd.read_csv(feature_file)
    assert list(df.columns) == features
    assert len(df) > 0
    assert np.isfinite(df.to_numpy()).all()
    X = df[features].astype(np.float32)

    # Adaptive CPU configuration (experimental)
    batch_size = len(X)

    if batch_size <= 1:
        xgb_threads = 2
        isolation_workers = 1

    elif batch_size <= 10:
        xgb_threads = 2
        isolation_workers = 1

    elif batch_size <= 100:
        xgb_threads = 4
        isolation_workers = 1

    else:
        xgb_threads = 8
        isolation_workers = 2

    # Apply runtime settings without retraining models
    booster.set_param({
        "nthread": xgb_threads
    })

    isolation.set_params(
        n_jobs=isolation_workers
    )

    print("\nADAPTIVE CPU CONFIGURATION")
    print("Batch size:", batch_size)
    print("XGBoost threads:", xgb_threads)
    print("Isolation Forest workers:", isolation_workers)

    data = xgb.DMatrix(X)
    probabilities = booster.predict(
        data,
        iteration_range=(0, best_iteration)
    )
    scores = isolation.score_samples(X)
    contributions = booster.predict(
        data,
        pred_contribs=True,
        iteration_range=(0, best_iteration),
        strict_shape=True
    )
    assert probabilities.shape == (len(X), len(labels))
    assert contributions.shape == (len(X), len(labels), 39)
    assert np.isfinite(probabilities).all()
    assert np.isfinite(scores).all()
    assert np.isfinite(contributions).all()
    batch_id = str(uuid.uuid4())
    results = []
    for i in range(len(X)):
        class_id = int(np.argmax(probabilities[i]))
        category = labels[class_id]
        confidence = float(probabilities[i, class_id])
        anomaly_score = float(scores[i])
        xgb_suspicious = category != "Benign"
        iso_suspicious = anomaly_score < threshold
        if xgb_suspicious and iso_suspicious:
            agreement = "Both suspicious"
        elif xgb_suspicious:
            agreement = "XGBoost only"
        elif iso_suspicious:
            agreement = "Isolation Forest only"
        else:
            agreement = "Both benign"
        # Experimental review status, not confirmed severity.
        if xgb_suspicious and iso_suspicious:
            review_status = "Dual-model review"
        elif xgb_suspicious or iso_suspicious:
            review_status = "Single-model review"
        else:
            review_status = "No model flag"
        # TreeSHAP contributions for predicted class.
        shap_values = contributions[i, class_id, :-1]
        indices = np.argsort(
            np.abs(shap_values)
        )[::-1][:5]
        explanation = [
            {
                "feature": features[j],
                "value": float(X.iloc[i, j]),
                "shap_value": float(shap_values[j])
            }
            for j in indices
        ]
        event = {
            "event_id": str(uuid.uuid4()),
            "batch_id": batch_id,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "window": i + 1,
            "window_size": 10,
            "feature_file": feature_file.name,
            "predicted_class": category,
            "confidence": confidence,
            "anomaly_score": anomaly_score,
            "anomaly_threshold": threshold,
            "is_anomaly": bool(iso_suspicious),
            "model_agreement": agreement,
            "review_status": review_status,
            "shap_explanation": explanation,
            "detector": "hybrid_ml",
            "experimental": True,
            "confirmed_attack": False,
            "automatic_alert_allowed": False
        }
        results.append(event)
        print(
            f"[WINDOW {i+1:04d}] "
            f"{category:16s} | "
            f"Confidence: {confidence:.2%} | "
            f"Score: {anomaly_score:.6f} | "
            f"{agreement}"
        )
    with REPORT_FILE.open("a", encoding="utf-8") as f:
        for event in results:
            f.write(
                json.dumps(event, allow_nan=False) + "\n"
            )
    print("\nBATCH SUMMARY")
    summary = pd.DataFrame(results)
    print(summary["predicted_class"].value_counts())
    print(summary["model_agreement"].value_counts())
    print("Windows processed:", len(results))
    print("Report:", REPORT_FILE)
    if upload:
        return upload_predictions(results)
    return True
# =====================================================
# CONTINUOUS BATCH MONITORING
# =====================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--client-ip", default=None)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--no-upload", action="store_true", help="Keep live predictions local only")
    args = parser.parse_args()
    if not args.input and not args.interface:
        parser.error("--interface or --input is required")
    if args.duration <= 0:
        parser.error("--duration must be positive")
    print("=" * 65)
    print("SENTINELOT - HYBRID ML DETECTOR")
    print("MODE: EXPERIMENTAL MONITORING")
    print("AUTOMATIC ML ALERTS: DISABLED")
    print("=" * 65)
    print("API upload:", "DISABLED" if args.no_upload or args.input else "ENABLED")
    models = load_models()
    # Offline testing using existing validated features.
    if args.input:
        predict(args.input.resolve(), models)
        return
    batch = 0
    try:
        while True:
            batch += 1
            print("\n" + "=" * 65)
            print("CAPTURE BATCH:", batch)
            print("=" * 65)
            try:
                raw_file = capture_packets(
                    args.interface,
                    args.duration,
                    args.client_ip
                )
                feature_file = extract_features(raw_file)
                uploaded = predict(feature_file, models, upload=not args.no_upload)
                if args.once and not uploaded:
                    raise RuntimeError("API upload incomplete; predictions saved locally")
            except Exception as error:
                print("[BATCH ERROR]", error)
                if args.once:
                    raise
            if args.once:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user.")
    finally:
        print("Report location:", REPORT_FILE)
if __name__ == "__main__":
    main()
