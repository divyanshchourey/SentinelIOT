
import getpass
import requests

from collections import Counter
from datetime import datetime, timezone, timedelta

BASE_URL = "http://127.0.0.1:8000"
INCIDENT_URL = f"{BASE_URL}/incidents"

STATUSES = ["open", "investigating", "resolved"]
SEVERITIES = ["low", "medium", "high"]

passed = 0
failed = 0

print("=" * 65)
print("SENTINELOT - ADVANCED INCIDENT FILTER VALIDATION")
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


def fetch_incidents(params=None):

    response = requests.get(
        INCIDENT_URL,
        headers=headers,
        params=params or {},
        timeout=30,
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"Request failed: HTTP {response.status_code} "
            f"{response.text}"
        )

    rows = response.json()

    if not isinstance(rows, list):
        raise RuntimeError(
            "Expected a JSON list of incidents"
        )

    return rows


def utc_date(row):

    timestamp = datetime.fromisoformat(
        row["created_at"].replace("Z", "+00:00")
    )

    if timestamp.utcoffset() is None:
        raise RuntimeError(
            "Incident timestamp has no timezone"
        )

    return timestamp.astimezone(
        timezone.utc
    ).date()


def updated_time(row):

    return datetime.fromisoformat(
        row["updated_at"].replace("Z", "+00:00")
    )


def compare_filter(name, params, expected):

    actual = fetch_incidents(params)

    check(
        name,
        actual == expected,
        f"| expected={len(expected)}, actual={len(actual)}",
    )


def check_status(name, params, expected_status):

    response = requests.get(
        INCIDENT_URL,
        headers=headers,
        params=params,
        timeout=30,
    )

    check(
        name,
        response.status_code == expected_status,
        f"| HTTP {response.status_code}",
    )


# =====================================================
# BASELINE DATASET
# =====================================================

baseline = fetch_incidents()

print("\nBASELINE DATASET")
print("-" * 65)

print(f"Total incidents: {len(baseline)}")

if not baseline:
    raise SystemExit(
        "No incidents available for meaningful testing."
    )

if len(baseline) >= 200:
    raise SystemExit(
        "Baseline may be truncated by the 200-record limit. "
        "Use a smaller date range for validation."
    )

required_fields = {
    "id",
    "title",
    "severity",
    "status",
    "device_id",
    "created_at",
    "updated_at",
    "alert_count",
}

check(
    "Existing incident response structure",
    all(
        required_fields.issubset(row)
        for row in baseline
    ),
)

check(
    "Unique incident IDs",
    len({row["id"] for row in baseline})
    == len(baseline),
)

check(
    "Supported incident status values",
    all(
        row["status"] in STATUSES
        for row in baseline
    ),
)

check(
    "Supported incident severity values",
    all(
        row["severity"] in SEVERITIES
        for row in baseline
    ),
)

print("\nStatus distribution:")

for status, count in Counter(
    row["status"] for row in baseline
).items():
    print(f"  {status}: {count}")

print("\nSeverity distribution:")

for severity, count in Counter(
    row["severity"] for row in baseline
).items():
    print(f"  {severity}: {count}")

print("\nIncident alert counts:")

for row in baseline:
    print(
        f"  {row['id']} | "
        f"{row['status']} | "
        f"{row['severity']} | "
        f"alerts={row['alert_count']}"
    )


# =====================================================
# STATUS FILTERS
# =====================================================

print("\nSTATUS FILTERS")
print("-" * 65)

for status in STATUSES:

    compare_filter(
        f"Status: {status}",
        {"status": status},
        [
            row for row in baseline
            if row["status"] == status
        ],
    )


# =====================================================
# SEVERITY FILTERS
# =====================================================

print("\nSEVERITY FILTERS")
print("-" * 65)

for severity in SEVERITIES:

    compare_filter(
        f"Severity: {severity}",
        {"severity": severity},
        [
            row for row in baseline
            if row["severity"] == severity
        ],
    )


# =====================================================
# DATE FILTERS
# =====================================================

print("\nUTC DATE FILTERS")
print("-" * 65)

dates = sorted({
    utc_date(row)
    for row in baseline
})

first_date = dates[0]
last_date = dates[-1]

sample = baseline[0]

selected_date = utc_date(sample)
selected_status = sample["status"]
selected_severity = sample["severity"]

compare_filter(
    "Single UTC date",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
    },
    [
        row for row in baseline
        if utc_date(row) == selected_date
    ],
)

compare_filter(
    "Full date range",
    {
        "start_date": first_date.isoformat(),
        "end_date": last_date.isoformat(),
    },
    baseline,
)

compare_filter(
    "Start date only",
    {"start_date": last_date.isoformat()},
    [
        row for row in baseline
        if utc_date(row) >= last_date
    ],
)

compare_filter(
    "End date only",
    {"end_date": first_date.isoformat()},
    [
        row for row in baseline
        if utc_date(row) <= first_date
    ],
)


# =====================================================
# COMBINED FILTERS
# =====================================================

print("\nCOMBINED FILTERS")
print("-" * 65)

compare_filter(
    "Status + severity",
    {
        "status": selected_status,
        "severity": selected_severity,
    },
    [
        row for row in baseline
        if row["status"] == selected_status
        and row["severity"] == selected_severity
    ],
)

compare_filter(
    "Date + status",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "status": selected_status,
    },
    [
        row for row in baseline
        if utc_date(row) == selected_date
        and row["status"] == selected_status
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
    "All four filters",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "status": selected_status,
        "severity": selected_severity,
    },
    [
        row for row in baseline
        if utc_date(row) == selected_date
        and row["status"] == selected_status
        and row["severity"] == selected_severity
    ],
)


# =====================================================
# EMPTY RESULT VALIDATION
# =====================================================

print("\nEMPTY RESULT VALIDATION")
print("-" * 65)

future_date = last_date + timedelta(days=365)

compare_filter(
    "Future date returns empty list",
    {"start_date": future_date.isoformat()},
    [],
)

compare_filter(
    "Future date with combined filters",
    {
        "start_date": future_date.isoformat(),
        "status": selected_status,
        "severity": selected_severity,
    },
    [],
)


# =====================================================
# INVALID PARAMETER VALIDATION
# =====================================================

print("\nINVALID PARAMETER VALIDATION")
print("-" * 65)

invalid_tests = [
    (
        "Invalid status",
        {"status": "unknown"},
        422,
    ),
    (
        "Invalid severity",
        {"severity": "critical"},
        422,
    ),
    (
        "Incorrect status capitalization",
        {"status": "OPEN"},
        422,
    ),
    (
        "Incorrect severity capitalization",
        {"severity": "HIGH"},
        422,
    ),
    (
        "Empty status",
        {"status": ""},
        422,
    ),
    (
        "Empty severity",
        {"severity": ""},
        422,
    ),
    (
        "Reversed date range",
        {
            "start_date": "2026-12-31",
            "end_date": "2026-01-01",
        },
        400,
    ),
    (
        "Invalid start date",
        {"start_date": "invalid-date"},
        422,
    ),
    (
        "Invalid end date",
        {"end_date": "invalid-date"},
        422,
    ),
    (
        "Maximum end date overflow protection",
        {"end_date": "9999-12-31"},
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
# RESPONSE REGRESSION
# =====================================================

print("\nRESPONSE REGRESSION")
print("-" * 65)

expected_order = sorted(
    baseline,
    key=lambda row: (
        updated_time(row),
        row["id"],
    ),
    reverse=True,
)

check(
    "Stable descending incident ordering",
    baseline == expected_order,
)

check(
    "Valid alert count values",
    all(
        type(row["alert_count"]) is int
        and row["alert_count"] >= 0
        for row in baseline
    ),
)

check(
    "Incident response respects maximum limit",
    len(baseline) <= 200,
)

compare_filter(
    "Baseline incident dataset unchanged",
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
        "RESULT: ALL ADVANCED INCIDENT "
        "FILTER TESTS PASSED"
    )
else:
    print("RESULT: VALIDATION FAILED")

print("=" * 65)

raise SystemExit(1 if failed else 0)
