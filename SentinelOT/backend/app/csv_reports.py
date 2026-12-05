
import csv
import io
import json
from datetime import datetime, timezone


# =====================================================
# SENTINELOT CSV REPORT CONFIGURATION
# =====================================================

ML_COLUMNS = [
    "event_id",
    "batch_id",
    "timestamp",
    "window",
    "window_size",
    "feature_file",
    "predicted_class",
    "confidence",
    "anomaly_score",
    "anomaly_threshold",
    "is_anomaly",
    "model_agreement",
    "review_status",
    "shap_explanation",
    "detector",
    "experimental",
    "confirmed_attack",
    "automatic_alert_allowed",
]


SECURITY_ALERT_COLUMNS = [
    "alert_type",
    "event_id",
    "timestamp",
    "incident_id",
    "severity",
    "device_id",
    "source_type",
    "model_name",
    "predicted_class",
    "score",
    "explanation",
    "source_ip",
    "destination_ip",
    "failed_attempts",
    "threshold",
    "window_seconds",
    "detector",
    "status",
]


# =====================================================
# SAFE CSV CELL FORMATTING
# =====================================================

def safe_csv_value(value):
    if value is None:
        return ""

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, (int, float)):
        return value

    if isinstance(value, (dict, list)):
        value = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":")
        )

    value = str(value)

    # Reduce spreadsheet formula injection risks.
    if (
        value.lstrip().startswith(("=", "+", "-", "@"))
        or value.startswith(("\t", "\r", "\n"))
    ):
        value = "'" + value

    return value


# =====================================================
# ML PREDICTION CSV GENERATOR
# =====================================================

def generate_ml_predictions_csv(records):
    output = io.StringIO(newline="")

    writer = csv.writer(
        output,
        quoting=csv.QUOTE_ALL
    )

    writer.writerow(ML_COLUMNS)

    for record in records:
        row = []

        for column in ML_COLUMNS:
            if isinstance(record, dict):
                value = record[column]
            else:
                value = getattr(record, column)

            row.append(safe_csv_value(value))

        writer.writerow(row)

    # UTF-8 BOM improves compatibility with Excel.
    return output.getvalue().encode("utf-8-sig")


# =====================================================
# SECURITY ALERT HELPER FUNCTIONS
# =====================================================

def get_record_value(record, field):
    if isinstance(record, dict):
        return record[field]

    return getattr(record, field)


def normalize_alert_timestamp(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    if not isinstance(value, datetime):
        raise ValueError("Invalid alert timestamp")

    if value.utcoffset() is None:
        raise ValueError(
            "Alert timestamp must include a timezone"
        )

    return value.astimezone(timezone.utc)


# =====================================================
# GENERAL ALERT NORMALIZATION
# =====================================================

def normalize_general_alert(record):
    return {
        "alert_type": "general",

        "event_id": get_record_value(
            record, "event_id"
        ),

        "timestamp": normalize_alert_timestamp(
            get_record_value(record, "ts")
        ),

        "incident_id": get_record_value(
            record, "incident_id"
        ),

        "severity": get_record_value(
            record, "severity"
        ),

        "device_id": get_record_value(
            record, "device_id"
        ),

        "source_type": get_record_value(
            record, "source_type"
        ),

        "model_name": get_record_value(
            record, "model_name"
        ),

        "predicted_class": get_record_value(
            record, "predicted_class"
        ),

        "score": get_record_value(
            record, "score"
        ),

        "explanation": get_record_value(
            record, "explanation"
        ),

        "source_ip": None,
        "destination_ip": None,
        "failed_attempts": None,
        "threshold": None,
        "window_seconds": None,
        "detector": None,
        "status": None,
    }


# =====================================================
# BRUTE-FORCE ALERT NORMALIZATION
# =====================================================

def normalize_bruteforce_alert(record):
    return {
        "alert_type": "bruteforce",

        "event_id": get_record_value(
            record, "event_id"
        ),

        "timestamp": normalize_alert_timestamp(
            get_record_value(record, "ts")
        ),

        "incident_id": get_record_value(
            record, "incident_id"
        ),

        "severity": get_record_value(
            record, "severity"
        ),

        "device_id": None,
        "source_type": None,
        "model_name": None,
        "predicted_class": None,
        "score": None,
        "explanation": None,

        "source_ip": get_record_value(
            record, "source_ip"
        ),

        "destination_ip": get_record_value(
            record, "destination_ip"
        ),

        "failed_attempts": get_record_value(
            record, "failed_attempts"
        ),

        "threshold": get_record_value(
            record, "threshold"
        ),

        "window_seconds": get_record_value(
            record, "window_seconds"
        ),

        "detector": get_record_value(
            record, "detector"
        ),

        "status": get_record_value(
            record, "status"
        ),
    }


# =====================================================
# UNIFIED SECURITY ALERT CSV GENERATOR
# =====================================================

def generate_security_alerts_csv(
    general_alerts,
    bruteforce_alerts
):
    records = []

    # Normalize general security alerts.
    for alert in general_alerts:
        records.append(
            normalize_general_alert(alert)
        )

    # Normalize independent brute-force alerts.
    for alert in bruteforce_alerts:
        records.append(
            normalize_bruteforce_alert(alert)
        )

    # Sort all alerts by timestamp, newest first.
    # Additional keys provide deterministic ordering
    # when multiple alerts have the same timestamp.
    records.sort(
        key=lambda record: (
            record["timestamp"],
            record["alert_type"],
            str(record["event_id"])
        ),
        reverse=True
    )

    output = io.StringIO(newline="")

    writer = csv.writer(
        output,
        quoting=csv.QUOTE_ALL
    )

    writer.writerow(SECURITY_ALERT_COLUMNS)

    for record in records:
        row = [
            safe_csv_value(record[column])
            for column in SECURITY_ALERT_COLUMNS
        ]

        writer.writerow(row)

    return output.getvalue().encode("utf-8-sig")
