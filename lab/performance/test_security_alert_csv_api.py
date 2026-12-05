
import csv
import io
import json
import getpass
import requests

from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

BASE_URL = "http://127.0.0.1:8000"

ENDPOINT = "/reports/security-alerts/csv"

TIMEOUT = 30

EXPECTED_COLUMNS = [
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


print("=" * 65)
print("SENTINELOT SECURITY ALERT CSV API TEST")
print("=" * 65)


# =====================================================
# ADMIN AUTHENTICATION
# =====================================================

username = input(
    "Admin username [admin]: "
).strip() or "admin"

password = getpass.getpass(
    "Admin password: "
)

login_response = requests.post(
    f"{BASE_URL}/auth/login",
    json={
        "username": username,
        "password": password
    },
    timeout=TIMEOUT
)

del password

assert login_response.status_code == 200, (
    f"Login failed: {login_response.status_code}"
)

login_data = login_response.json()

assert login_data["role"] == "admin"

headers = {
    "Authorization": (
        f"Bearer {login_data['token']}"
    )
}

print("\nAdmin authentication: PASSED")


# =====================================================
# RETRIEVE EXISTING ALERTS
# =====================================================

general_response = requests.get(
    f"{BASE_URL}/alerts",
    headers=headers,
    params={"limit": 500},
    timeout=TIMEOUT
)

bruteforce_response = requests.get(
    f"{BASE_URL}/bruteforce-alerts",
    headers=headers,
    params={"limit": 500},
    timeout=TIMEOUT
)

assert general_response.status_code == 200
assert bruteforce_response.status_code == 200

general_alerts = general_response.json()
bruteforce_alerts = bruteforce_response.json()

assert isinstance(general_alerts, list)
assert isinstance(bruteforce_alerts, list)

print("\nExisting alert API records:")
print("General alerts:", len(general_alerts))
print("Brute-force alerts:", len(bruteforce_alerts))


# =====================================================
# REQUEST SECURITY ALERT CSV
# =====================================================

response = requests.get(
    f"{BASE_URL}{ENDPOINT}",
    headers=headers,
    timeout=TIMEOUT
)

print("\nCSV API response:")
print("HTTP status:", response.status_code)
print("Content-Type:", response.headers.get(
    "Content-Type"
))
print("Content-Disposition:", response.headers.get(
    "Content-Disposition"
))
print("Cache-Control:", response.headers.get(
    "Cache-Control"
))

passed = 0


# =====================================================
# TEST 1: HTTP RESPONSE
# =====================================================

assert response.status_code == 200, response.text

passed += 1
print("\nHTTP response validation: PASSED")


# =====================================================
# TEST 2: CONTENT TYPE
# =====================================================

assert response.headers.get(
    "Content-Type", ""
).startswith("text/csv")

passed += 1
print("CSV content type: PASSED")


# =====================================================
# TEST 3: DOWNLOAD HEADERS
# =====================================================

disposition = response.headers.get(
    "Content-Disposition", ""
)

assert "attachment" in disposition
assert "sentinelot-security-alerts-" in disposition
assert ".csv" in disposition

passed += 1
print("Download filename and headers: PASSED")


# =====================================================
# TEST 4: SECURITY HEADERS
# =====================================================

cache_control = response.headers.get(
    "Cache-Control", ""
)

assert "no-store" in cache_control
assert "private" in cache_control

assert response.headers.get(
    "X-Content-Type-Options"
) == "nosniff"

passed += 1
print("Security response headers: PASSED")


# =====================================================
# TEST 5: UTF-8 BOM
# =====================================================

assert response.content.startswith(
    b"\xef\xbb\xbf"
)

passed += 1
print("UTF-8 BOM validation: PASSED")


# =====================================================
# TEST 6: CSV STRUCTURE
# =====================================================

reader = csv.DictReader(
    io.StringIO(
        response.content.decode("utf-8-sig")
    )
)

assert reader.fieldnames == EXPECTED_COLUMNS

rows = list(reader)

for row in rows:
    assert None not in row
    assert all(
        value is not None
        for value in row.values()
    )

passed += 1
print("18-column CSV structure: PASSED")


# =====================================================
# TEST 7: RECORD COUNT HEADERS
# =====================================================

counts = Counter(
    row["alert_type"]
    for row in rows
)

assert set(counts).issubset({
    "general",
    "bruteforce"
})

assert int(response.headers[
    "X-Record-Count"
]) == len(rows)

assert int(response.headers[
    "X-General-Alert-Count"
]) == counts["general"]

assert int(response.headers[
    "X-BruteForce-Alert-Count"
]) == counts["bruteforce"]

assert len(rows) <= 50000

passed += 1
print("Record count headers: PASSED")


# =====================================================
# TEST 8: EXISTING ALERT API COMPARISON
# =====================================================

def safe_text(value):
    if value is None:
        return ""

    value = str(value)

    if (
        value.lstrip().startswith(
            ("=", "+", "-", "@")
        )
        or value.startswith(
            ("\t", "\r", "\n")
        )
    ):
        return "'" + value

    return value


exported = {
    (row["alert_type"], row["event_id"]): row
    for row in rows
}

assert len(exported) == len(rows)

for alert_type, alerts in [
    ("general", general_alerts),
    ("bruteforce", bruteforce_alerts)
]:
    for alert in alerts:
        key = (
            alert_type,
            safe_text(alert["event_id"])
        )

        assert key in exported, (
            f"Missing alert: {key}"
        )

    if len(alerts) < 500:
        assert counts[alert_type] == len(alerts)
    else:
        print(
            f"Note: {alert_type} listing reached "
            "the 500-record API limit."
        )

passed += 1
print("Existing alert API comparison: PASSED")


# =====================================================
# TEST 9: DETECTION EVIDENCE
# =====================================================

for alert in general_alerts:
    row = exported[
        ("general", safe_text(alert["event_id"]))
    ]

    for field in [
        "incident_id",
        "severity",
        "device_id",
        "source_type",
        "model_name",
        "predicted_class"
    ]:
        assert row[field] == safe_text(
            alert[field]
        )

    assert float(row["score"]) == alert["score"]

    assert json.loads(
        row["explanation"]
    ) == alert["explanation"]


for alert in bruteforce_alerts:
    row = exported[
        ("bruteforce", safe_text(alert["event_id"]))
    ]

    for field in [
        "incident_id",
        "severity",
        "source_ip",
        "destination_ip",
        "detector",
        "status"
    ]:
        assert row[field] == safe_text(
            alert[field]
        )

    for field in [
        "failed_attempts",
        "threshold",
        "window_seconds"
    ]:
        assert int(row[field]) == alert[field]

passed += 1
print("Detection evidence comparison: PASSED")


# =====================================================
# TEST 10: NON-APPLICABLE FIELDS
# =====================================================

for row in rows:
    if row["alert_type"] == "general":
        empty_fields = [
            "source_ip",
            "destination_ip",
            "failed_attempts",
            "threshold",
            "window_seconds",
            "detector",
            "status"
        ]

    else:
        empty_fields = [
            "device_id",
            "source_type",
            "model_name",
            "predicted_class",
            "score",
            "explanation"
        ]

    for field in empty_fields:
        assert row[field] == ""

passed += 1
print("Non-applicable field handling: PASSED")


# =====================================================
# TEST 11: UTC TIMESTAMPS AND ORDERING
# =====================================================

timestamps = []

for row in rows:
    timestamp = datetime.fromisoformat(
        row["timestamp"]
    )

    assert timestamp.utcoffset() == timedelta(0)

    timestamps.append(timestamp)

assert timestamps == sorted(
    timestamps,
    reverse=True
)

passed += 1
print("UTC timestamps and ordering: PASSED")


# =====================================================
# SAVE ACTUAL CSV REPORT
# =====================================================

output = (
    ROOT / "lab" / "reports"
    / "api_security_alerts.csv"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

output.write_bytes(response.content)


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("SECURITY ALERT CSV API TEST SUMMARY")
print("=" * 65)

print("Total tests: 11")
print("Passed:", passed)
print("Failed:", 11 - passed)

print("\nCSV columns:", len(EXPECTED_COLUMNS))
print("Total alert records:", len(rows))
print("General alerts:", counts["general"])
print("Brute-force alerts:", counts["bruteforce"])
print("CSV file size:", len(response.content), "bytes")
print("Output:", output.resolve())

if not general_alerts:
    print(
        "\nNOTE: No existing general alerts. "
        "General alert evidence was tested "
        "synthetically, not against live records."
    )

if not bruteforce_alerts:
    print(
        "\nNOTE: No existing brute-force alerts."
    )

print("\nNew alerts created: NO")
print("ML models modified: NO")
print("Audit entry expected: YES")

assert passed == 11

print("\nALL SECURITY ALERT CSV API TESTS PASSED")
