
import sys
import csv
import io
import json

from pathlib import Path
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "SentinelOT" / "backend")
)

from app.csv_reports import (
    SECURITY_ALERT_COLUMNS,
    ML_COLUMNS,
    generate_security_alerts_csv,
    generate_ml_predictions_csv,
    normalize_alert_timestamp,
    safe_csv_value
)


print("=" * 60)
print("SENTINELOT SECURITY ALERT CSV TEST")
print("=" * 60)


# =====================================================
# SYNTHETIC GENERAL ALERT
# =====================================================

general_alert = {
    "event_id": "TEST-GENERAL-001",
    "ts": datetime(
        2026, 11, 25, 10, 0,
        tzinfo=timezone.utc
    ),
    "incident_id": "TEST-INCIDENT-001",
    "severity": "high",
    "device_id": "TEST-DEVICE-001",
    "source_type": "network",
    "model_name": "test_detector",
    "predicted_class": "DoS",
    "score": 0.95,
    "explanation": {
        "feature": "Rate",
        "value": 125.5
    }
}


# =====================================================
# SYNTHETIC BRUTE-FORCE ALERT
# =====================================================

bruteforce_alert = {
    "event_id": "TEST-BF-001",
    "ts": datetime(
        2026, 11, 25, 16, 0,
        tzinfo=timezone(
            timedelta(hours=5, minutes=30)
        )
    ),
    "incident_id": "TEST-INCIDENT-002",
    "severity": "high",
    "source_ip": "192.0.2.10",
    "destination_ip": "192.0.2.20",
    "failed_attempts": 8,
    "threshold": 5,
    "window_seconds": 60,
    "detector": "bruteforce",
    "status": "open"
}


def read_csv(content):
    return list(csv.DictReader(
        io.StringIO(
            content.decode("utf-8-sig")
        )
    ))


# =====================================================
# TEST 1: UNIFIED CSV GENERATION
# =====================================================

content = generate_security_alerts_csv(
    [general_alert],
    [bruteforce_alert]
)

rows = read_csv(content)

assert len(rows) == 2

print("Unified CSV generation: PASSED")


# =====================================================
# TEST 2: COLUMN VALIDATION
# =====================================================

assert len(SECURITY_ALERT_COLUMNS) == 18

assert list(rows[0].keys()) == SECURITY_ALERT_COLUMNS

print("CSV column validation: PASSED")


# =====================================================
# TEST 3: ALERT SOURCE IDENTIFICATION
# =====================================================

assert {row["alert_type"] for row in rows} == {
    "general",
    "bruteforce"
}

general_row = next(
    row for row in rows
    if row["alert_type"] == "general"
)

bf_row = next(
    row for row in rows
    if row["alert_type"] == "bruteforce"
)

print("Alert source identification: PASSED")


# =====================================================
# TEST 4: GENERAL ALERT EVIDENCE
# =====================================================

assert general_row["event_id"] == "TEST-GENERAL-001"
assert general_row["predicted_class"] == "DoS"
assert float(general_row["score"]) == 0.95

assert json.loads(
    general_row["explanation"]
) == general_alert["explanation"]

print("General alert evidence preservation: PASSED")


# =====================================================
# TEST 5: BRUTE-FORCE ALERT EVIDENCE
# =====================================================

assert bf_row["event_id"] == "TEST-BF-001"
assert bf_row["source_ip"] == "192.0.2.10"
assert bf_row["destination_ip"] == "192.0.2.20"
assert int(bf_row["failed_attempts"]) == 8
assert int(bf_row["threshold"]) == 5
assert int(bf_row["window_seconds"]) == 60
assert bf_row["detector"] == "bruteforce"
assert bf_row["status"] == "open"

print("Brute-force evidence preservation: PASSED")


# =====================================================
# TEST 6: NON-APPLICABLE FIELDS
# =====================================================

for field in [
    "source_ip",
    "destination_ip",
    "failed_attempts",
    "threshold",
    "window_seconds",
    "detector",
    "status"
]:
    assert general_row[field] == ""

for field in [
    "device_id",
    "source_type",
    "model_name",
    "predicted_class",
    "score",
    "explanation"
]:
    assert bf_row[field] == ""

print("Non-applicable field handling: PASSED")


# =====================================================
# TEST 7: UTC TIMESTAMP NORMALIZATION
# =====================================================

assert general_row["timestamp"] == (
    "2026-11-25T10:00:00+00:00"
)

assert bf_row["timestamp"] == (
    "2026-11-25T10:30:00+00:00"
)

print("UTC timestamp normalization: PASSED")


# =====================================================
# TEST 8: CHRONOLOGICAL ORDERING
# =====================================================

assert rows[0]["alert_type"] == "bruteforce"
assert rows[1]["alert_type"] == "general"

print("Newest-first ordering: PASSED")


# =====================================================
# TEST 9: FORMULA INJECTION MITIGATION
# =====================================================

unsafe_alert = {
    **general_alert,
    "device_id": "=1+1"
}

unsafe_content = generate_security_alerts_csv(
    [unsafe_alert],
    []
)

unsafe_rows = read_csv(unsafe_content)

assert unsafe_rows[0]["device_id"] == "'=1+1"

for value in [
    "=1+1",
    "+123",
    "-123",
    "@SUM(A1)",
    "\t=1+1"
]:
    assert safe_csv_value(value).startswith("'")

assert safe_csv_value(-0.65) == -0.65

print("Formula injection mitigation: PASSED")


# =====================================================
# TEST 10: EMPTY DATASET
# =====================================================

empty = generate_security_alerts_csv([], [])

empty_rows = list(csv.reader(
    io.StringIO(
        empty.decode("utf-8-sig")
    )
))

assert empty_rows == [SECURITY_ALERT_COLUMNS]

print("Empty dataset handling: PASSED")


# =====================================================
# TEST 11: UTF-8 BOM
# =====================================================

assert content.startswith(b"\xef\xbb\xbf")

print("UTF-8 BOM validation: PASSED")


# =====================================================
# TEST 12: OBJECT-BASED RECORD SUPPORT
# =====================================================

object_content = generate_security_alerts_csv(
    [SimpleNamespace(**general_alert)],
    [SimpleNamespace(**bruteforce_alert)]
)

assert object_content == content

print("Object-based record support: PASSED")


# =====================================================
# TEST 13: CROSS-SOURCE EVENT ID PRESERVATION
# =====================================================

same_id_alert = {
    **bruteforce_alert,
    "event_id": general_alert["event_id"]
}

duplicate_content = generate_security_alerts_csv(
    [general_alert],
    [same_id_alert]
)

duplicate_rows = read_csv(duplicate_content)

assert len(duplicate_rows) == 2

assert {row["alert_type"] for row in duplicate_rows} == {
    "general",
    "bruteforce"
}

print("Cross-source event ID preservation: PASSED")


# =====================================================
# TEST 14: INVALID TIMESTAMP REJECTION
# =====================================================

try:
    normalize_alert_timestamp(
        datetime(2026, 11, 25, 10, 0)
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Timezone-naive timestamp was accepted"
    )

print("Invalid timestamp rejection: PASSED")


# =====================================================
# TEST 15: ML CSV REGRESSION
# =====================================================

ml_record = {
    "event_id": "TEST-ML-001",
    "batch_id": "TEST-BATCH-001",
    "timestamp": datetime.now(timezone.utc),
    "window": 1,
    "window_size": 10,
    "feature_file": "test_features.csv",
    "predicted_class": "Spoofing",
    "confidence": 0.92,
    "anomaly_score": -0.65,
    "anomaly_threshold": -0.5417501330375671,
    "is_anomaly": True,
    "model_agreement": "Both suspicious",
    "review_status": "Dual-model review",
    "shap_explanation": [
        {
            "feature": "Min",
            "value": 45.0,
            "shap_value": 0.82
        }
    ],
    "detector": "hybrid_ml",
    "experimental": True,
    "confirmed_attack": False,
    "automatic_alert_allowed": False
}

ml_content = generate_ml_predictions_csv(
    [ml_record]
)

ml_rows = read_csv(ml_content)

assert len(ml_rows) == 1
assert len(ML_COLUMNS) == 18
assert list(ml_rows[0].keys()) == ML_COLUMNS

assert float(
    ml_rows[0]["anomaly_score"]
) == -0.65

assert json.loads(
    ml_rows[0]["shap_explanation"]
) == ml_record["shap_explanation"]

assert ml_rows[0]["experimental"] == "true"
assert ml_rows[0]["confirmed_attack"] == "false"
assert ml_rows[0]["automatic_alert_allowed"] == "false"

print("ML CSV regression testing: PASSED")


# =====================================================
# SAVE SYNTHETIC TEST REPORT
# =====================================================

output = (
    ROOT / "lab" / "reports"
    / "test_security_alerts.csv"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

output.write_bytes(content)


# =====================================================
# FINAL TEST SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("SECURITY ALERT CSV TEST SUMMARY")
print("=" * 60)

print("Total tests: 15")
print("Passed: 15")
print("Failed: 0")

print("\nTotal columns:", len(SECURITY_ALERT_COLUMNS))
print("Total alert records:", len(rows))
print("General alerts: 1")
print("Brute-force alerts: 1")
print("File size:", len(content), "bytes")
print("Output:", output.resolve())

print("\nDatabase accessed: NO")
print("API requests performed: NO")
print("Real alerts created: NO")
print("ML models modified: NO")

print("\nALL SECURITY ALERT CSV TESTS PASSED")
