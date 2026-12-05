
import csv
import io
import json
import getpass
import urllib.request
import urllib.error
from pathlib import Path

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[2]

EXPECTED_COLUMNS = [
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


def main():

    print("=" * 60)
    print("SENTINELOT ML CSV API TEST")
    print("=" * 60)

    # Authenticate administrator
    username = input("Admin username: ")
    password = getpass.getpass("Admin password: ")

    payload = json.dumps({
        "username": username,
        "password": password
    }).encode("utf-8")

    request = urllib.request.Request(
        BASE + "/auth/login",
        data=payload,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request, timeout=15
    ) as response:
        login = json.loads(response.read())

    token = login.get("token") or login.get("access_token")

    assert token, "Authentication token missing"
    assert login.get("role") == "admin", "Admin account required"

    print("\nAuthentication: PASSED")

    # Request CSV export
    request = urllib.request.Request(
        BASE + "/reports/ml-predictions/csv",
        headers={
            "Authorization": f"Bearer {token}"
        }
    )

    with urllib.request.urlopen(
        request, timeout=60
    ) as response:

        status = response.status
        content_type = response.headers.get("Content-Type")
        disposition = response.headers.get("Content-Disposition")
        cache_control = response.headers.get("Cache-Control")
        record_count = response.headers.get("X-Record-Count")

        content = response.read()

    # Validate HTTP response
    assert status == 200
    assert (content_type or "").startswith("text/csv")
    assert "attachment" in (disposition or "")
    assert "no-store" in (cache_control or "")
    assert content.startswith(b"\xef\xbb\xbf")

    print("HTTP response validation: PASSED")
    print("UTF-8 BOM validation: PASSED")

    # Parse exported CSV
    reader = csv.DictReader(
        io.StringIO(content.decode("utf-8-sig"))
    )

    rows = list(reader)

    assert reader.fieldnames == EXPECTED_COLUMNS
    assert record_count is not None
    assert len(rows) == int(record_count)
    assert len(rows) <= 50000

    print("CSV schema validation: PASSED")
    print("Record count validation: PASSED")

    # Validate actual prediction records
    for row in rows:

        float(row["confidence"])
        float(row["anomaly_score"])
        float(row["anomaly_threshold"])

        explanation = json.loads(
            row["shap_explanation"]
        )

        assert isinstance(explanation, list)

        expected_anomaly = (
            float(row["anomaly_score"])
            < float(row["anomaly_threshold"])
        )

        assert row["is_anomaly"] == str(
            expected_anomaly
        ).lower()

        assert row["experimental"] == "true"
        assert row["confirmed_attack"] == "false"
        assert row["automatic_alert_allowed"] == "false"

    if rows:
        print("Numerical validation: PASSED")
        print("SHAP JSON validation: PASSED")
        print("Anomaly decision consistency: PASSED")
        print("ML safety flags: PASSED")
    else:
        print("Record-level validation: SKIPPED (empty export)")

    # Save exported report
    output = (
        ROOT / "lab" / "reports"
        / "api_ml_predictions.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_bytes(content)

    # Final results
    print("\n" + "=" * 60)
    print("ML CSV API TEST RESULTS")
    print("=" * 60)

    print("HTTP status:", status)
    print("Content type:", content_type)
    print("Content disposition:", disposition)
    print("Cache control:", cache_control)
    print("Total columns:", len(EXPECTED_COLUMNS))
    print("Exported records:", len(rows))
    print("File size:", len(content), "bytes")
    print("Output:", output.resolve())

    print("\nML CSV DOWNLOAD TEST: PASSED")


if __name__ == "__main__":

    try:
        main()

    except urllib.error.HTTPError as error:
        print("\nHTTP ERROR:", error.code)
        print(error.read().decode(
            "utf-8", errors="replace"
        ))
        raise SystemExit(1)

    except Exception as error:
        print("\nTEST FAILED:", error)
        raise SystemExit(1)

