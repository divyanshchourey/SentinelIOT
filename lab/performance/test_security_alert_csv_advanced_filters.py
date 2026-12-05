
import csv
import io
import getpass
import requests
import re

from collections import Counter
from datetime import datetime, timezone, timedelta

BASE_URL = "http://127.0.0.1:8000"
EXPORT_URL = f"{BASE_URL}/reports/security-alerts/csv"

ALERT_TYPES = ["general", "bruteforce"]
SEVERITIES = ["low", "medium", "high"]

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

passed = 0
failed = 0

print("=" * 65)
print("SENTINELOT - ADVANCED SECURITY ALERT CSV VALIDATION")
print("=" * 65)

# =====================================================
# AUTHENTICATION
# =====================================================

password = getpass.getpass("Enter admin password: ")

login = requests.post(
    f"{BASE_URL}/auth/login",
    json={
        "username": "admin",
        "password": password,
    },
    timeout=30,
)

del password

if login.status_code != 200:
    raise SystemExit(
        f"Login failed: HTTP {login.status_code}"
    )

headers = {
    "Authorization": f"Bearer {login.json()['token']}"
}

print("Admin authentication successful")


# =====================================================
# TEST UTILITIES
# =====================================================

def check(name, condition, details=""):
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name} {details}")
    else:
        failed += 1
        print(f"[FAIL] {name} {details}")


def fetch_csv(params=None):

    response = requests.get(
        EXPORT_URL,
        headers=headers,
        params=params or {},
        timeout=60,
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"Export failed: HTTP {response.status_code} "
            f"{response.text}"
        )

    if not response.headers.get(
        "Content-Type", ""
    ).startswith("text/csv"):
        raise RuntimeError(
            "Unexpected response content type"
        )

    reader = csv.DictReader(
        io.StringIO(
            response.content.decode("utf-8-sig")
        )
    )

    rows = list(reader)

    return response, reader.fieldnames, rows


def utc_date(row):

    timestamp = datetime.fromisoformat(
        row["timestamp"].replace("Z", "+00:00")
    )

    return timestamp.astimezone(
        timezone.utc
    ).date()


def verify_counts(response, rows):

    general_count = sum(
        row["alert_type"] == "general"
        for row in rows
    )

    bruteforce_count = sum(
        row["alert_type"] == "bruteforce"
        for row in rows
    )

    return (
        response.headers.get("X-Record-Count")
        == str(len(rows))

        and response.headers.get("X-General-Alert-Count")
        == str(general_count)

        and response.headers.get("X-BruteForce-Alert-Count")
        == str(bruteforce_count)

        and general_count + bruteforce_count
        == len(rows)
    )


def compare_filter(name, params, expected):

    response, columns, actual = fetch_csv(params)

    actual_records = Counter(
        tuple(row.get(column) for column in EXPECTED_COLUMNS)
        for row in actual
    )

    expected_records = Counter(
        tuple(row.get(column) for column in EXPECTED_COLUMNS)
        for row in expected
    )

    condition = (
        actual_records == expected_records
        and columns == EXPECTED_COLUMNS
        and verify_counts(response, actual)
    )

    check(
        name,
        condition,
        f"| expected={len(expected)}, actual={len(actual)}",
    )


def check_status(name, params, expected_status):

    response = requests.get(
        EXPORT_URL,
        headers=headers,
        params=params,
        timeout=60,
    )

    check(
        name,
        response.status_code == expected_status,
        f"| HTTP {response.status_code}",
    )


# =====================================================
# BASELINE DATASET
# =====================================================

response, baseline_columns, baseline = fetch_csv()

print("\nBASELINE DATASET")
print("-" * 65)

print(f"Total alerts: {len(baseline)}")
print(f"CSV columns: {len(baseline_columns)}")

check(
    "Baseline CSV structure",
    baseline_columns == EXPECTED_COLUMNS,
)

check(
    "Baseline count headers",
    verify_counts(response, baseline),
)

if not baseline:
    raise SystemExit(
        "No security alerts available for meaningful testing."
    )

print("\nAlert type distribution:")

for name, count in Counter(
    row["alert_type"] for row in baseline
).items():
    print(f"  {name}: {count}")

print("\nSeverity distribution:")

for name, count in Counter(
    row["severity"] for row in baseline
).items():
    print(f"  {name}: {count}")

incident_ids = sorted({
    row["incident_id"]
    for row in baseline
    if row["incident_id"]
})

print("\nIncident distribution:")

for incident_id, count in Counter(
    row["incident_id"] for row in baseline
).items():
    print(f"  {incident_id}: {count}")

check(
    "Existing incident IDs satisfy filter constraints",
    bool(incident_ids)
    and all(
        re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}",
            row["incident_id"],
        )
        for row in baseline
    ),
)

check(
    "Existing severity values are supported",
    all(
        row["severity"] in SEVERITIES
        for row in baseline
    ),
)


# =====================================================
# ALERT TYPE FILTERS
# =====================================================

print("\nALERT TYPE FILTERS")
print("-" * 65)

for alert_type in ALERT_TYPES:

    expected = [
        row for row in baseline
        if row["alert_type"] == alert_type
    ]

    compare_filter(
        f"Alert type: {alert_type}",
        {"alert_type": alert_type},
        expected,
    )


# =====================================================
# SEVERITY FILTERS
# =====================================================

print("\nSEVERITY FILTERS")
print("-" * 65)

for severity in SEVERITIES:

    expected = [
        row for row in baseline
        if row["severity"] == severity
    ]

    compare_filter(
        f"Severity: {severity}",
        {"severity": severity},
        expected,
    )


# =====================================================
# INCIDENT ID FILTERS
# =====================================================

print("\nINCIDENT ID FILTERS")
print("-" * 65)

for incident_id in incident_ids:

    expected = [
        row for row in baseline
        if row["incident_id"] == incident_id
    ]

    compare_filter(
        f"Incident: {incident_id}",
        {"incident_id": incident_id},
        expected,
    )


# =====================================================
# COMBINED FILTERS
# =====================================================

print("\nCOMBINED FILTERS")
print("-" * 65)

sample = baseline[0]

selected_type = sample["alert_type"]
selected_severity = sample["severity"]
selected_incident = sample["incident_id"]
selected_date = utc_date(sample)

compare_filter(
    "Alert type + severity",
    {
        "alert_type": selected_type,
        "severity": selected_severity,
    },
    [
        row for row in baseline
        if row["alert_type"] == selected_type
        and row["severity"] == selected_severity
    ],
)

compare_filter(
    "Alert type + incident",
    {
        "alert_type": selected_type,
        "incident_id": selected_incident,
    },
    [
        row for row in baseline
        if row["alert_type"] == selected_type
        and row["incident_id"] == selected_incident
    ],
)

compare_filter(
    "Severity + incident",
    {
        "severity": selected_severity,
        "incident_id": selected_incident,
    },
    [
        row for row in baseline
        if row["severity"] == selected_severity
        and row["incident_id"] == selected_incident
    ],
)

compare_filter(
    "Date + alert type",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "alert_type": selected_type,
    },
    [
        row for row in baseline
        if utc_date(row) == selected_date
        and row["alert_type"] == selected_type
    ],
)

compare_filter(
    "Date + severity",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "severity": selected_severity,
    },
    [
        row for row in baseline
        if utc_date(row) == selected_date
        and row["severity"] == selected_severity
    ],
)

compare_filter(
    "Date + incident",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "incident_id": selected_incident,
    },
    [
        row for row in baseline
        if utc_date(row) == selected_date
        and row["incident_id"] == selected_incident
    ],
)

compare_filter(
    "All five filters",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "alert_type": selected_type,
        "severity": selected_severity,
        "incident_id": selected_incident,
    },
    [
        row for row in baseline
        if utc_date(row) == selected_date
        and row["alert_type"] == selected_type
        and row["severity"] == selected_severity
        and row["incident_id"] == selected_incident
    ],
)


# =====================================================
# EMPTY RESULT VALIDATION
# =====================================================

print("\nEMPTY RESULT VALIDATION")
print("-" * 65)

future_date = max(
    utc_date(row) for row in baseline
) + timedelta(days=365)

compare_filter(
    "Future date with advanced filters",
    {
        "start_date": future_date.isoformat(),
        "alert_type": selected_type,
        "severity": selected_severity,
    },
    [],
)

unknown_incident = "nonexistent-test-incident"

while unknown_incident in incident_ids:
    unknown_incident += "-x"

compare_filter(
    "Unknown incident ID",
    {"incident_id": unknown_incident},
    [],
)


# =====================================================
# INVALID PARAMETER VALIDATION
# =====================================================

print("\nINVALID PARAMETER VALIDATION")
print("-" * 65)

invalid_tests = [
    (
        "Invalid alert type",
        {"alert_type": "unknown"},
        422,
    ),
    (
        "Invalid severity",
        {"severity": "critical"},
        422,
    ),
    (
        "Incorrect severity capitalization",
        {"severity": "HIGH"},
        422,
    ),
    (
        "Incorrect alert type capitalization",
        {"alert_type": "General"},
        422,
    ),
    (
        "Empty alert type",
        {"alert_type": ""},
        422,
    ),
    (
        "Empty severity",
        {"severity": ""},
        422,
    ),
    (
        "Empty incident ID",
        {"incident_id": ""},
        422,
    ),
    (
        "Incident ID exceeding maximum length",
        {"incident_id": "a" * 101},
        422,
    ),
    (
        "Incident ID containing invalid characters",
        {"incident_id": "invalid/id"},
        422,
    ),
    (
        "Reversed date range with advanced filter",
        {
            "start_date": "2026-12-31",
            "end_date": "2026-01-01",
            "severity": selected_severity,
        },
        400,
    ),
    (
        "Invalid date with advanced filter",
        {
            "start_date": "invalid-date",
            "alert_type": selected_type,
        },
        422,
    ),
    (
        "Maximum end date overflow protection",
        {
            "end_date": "9999-12-31",
            "alert_type": selected_type,
        },
        400,
    ),
]

for name, params, expected_status in invalid_tests:
    check_status(
        name,
        params,
        expected_status,
    )


# =====================================================
# DATA INTEGRITY REGRESSION
# =====================================================

print("\nDATA INTEGRITY REGRESSION")
print("-" * 65)

check(
    "Only supported security alert sources",
    all(
        row["alert_type"] in ALERT_TYPES
        for row in baseline
    ),
)

check(
    "Unique event IDs within each alert source",
    len({
        (row["alert_type"], row["event_id"])
        for row in baseline
    }) == len(baseline),
)

compare_filter(
    "Baseline security alert dataset unchanged",
    {},
    baseline,
)


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("FINAL VALIDATION SUMMARY")
print("=" * 65)

print(f"Total checks : {passed + failed}")
print(f"Passed       : {passed}")
print(f"Failed       : {failed}")

if failed == 0:
    print(
        "RESULT: ALL ADVANCED SECURITY ALERT "
        "CSV FILTER TESTS PASSED"
    )
else:
    print("RESULT: VALIDATION FAILED")

print("=" * 65)

raise SystemExit(1 if failed else 0)
