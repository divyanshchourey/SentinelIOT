
import csv
import io
import getpass
import requests

from collections import Counter
from datetime import datetime, timezone, timedelta

BASE_URL = "http://127.0.0.1:8000"
EXPORT_URL = f"{BASE_URL}/reports/ml-predictions/csv"

CLASSES = [
    "Benign",
    "DDoS",
    "DoS",
    "Mirai",
    "Reconnaissance",
    "Spoofing",
    "Web-based",
    "BruteForce",
]

AGREEMENTS = [
    "Both suspicious",
    "XGBoost only",
    "Isolation Forest only",
    "Both benign",
]

passed = 0
failed = 0

print("=" * 65)
print("SENTINELOT - ADVANCED ML CSV FILTER VALIDATION")
print("=" * 65)

# Authenticate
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
        raise RuntimeError("Unexpected response content type")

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

    return timestamp.astimezone(timezone.utc).date()


def compare_filter(name, params, expected):
    response, columns, actual = fetch_csv(params)

    actual_records = Counter(
        tuple(row.get(column) for column in baseline_columns)
        for row in actual
    )

    expected_records = Counter(
        tuple(row.get(column) for column in baseline_columns)
        for row in expected
    )

    condition = (
        actual_records == expected_records
        and columns == baseline_columns
        and response.headers.get("X-Record-Count")
        == str(len(actual))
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
# BASELINE
# =====================================================

response, baseline_columns, baseline = fetch_csv()

print("\nBASELINE DATASET")
print("-" * 65)
print(f"Total records: {len(baseline)}")
print(f"CSV columns: {len(baseline_columns)}")

check(
    "Baseline CSV structure",
    len(baseline_columns) == 18
    and response.headers.get("X-Record-Count")
    == str(len(baseline)),
)

if not baseline:
    raise SystemExit(
        "No ML records available for meaningful filter testing."
    )

print("\nPredicted class distribution:")

for name, count in Counter(
    row["predicted_class"] for row in baseline
).items():
    print(f"  {name}: {count}")

print("\nModel agreement distribution:")

for name, count in Counter(
    row["model_agreement"] for row in baseline
).items():
    print(f"  {name}: {count}")


# =====================================================
# PREDICTED CLASS FILTERS
# =====================================================

print("\nPREDICTED CLASS FILTERS")
print("-" * 65)

for predicted_class in CLASSES:

    expected = [
        row for row in baseline
        if row["predicted_class"] == predicted_class
    ]

    compare_filter(
        f"Class: {predicted_class}",
        {"predicted_class": predicted_class},
        expected,
    )


# =====================================================
# MODEL AGREEMENT FILTERS
# =====================================================

print("\nMODEL AGREEMENT FILTERS")
print("-" * 65)

for agreement in AGREEMENTS:

    expected = [
        row for row in baseline
        if row["model_agreement"] == agreement
    ]

    compare_filter(
        f"Agreement: {agreement}",
        {"model_agreement": agreement},
        expected,
    )


# =====================================================
# COMBINED FILTERS
# =====================================================

print("\nCOMBINED FILTERS")
print("-" * 65)

sample = baseline[0]

selected_class = sample["predicted_class"]
selected_agreement = sample["model_agreement"]
selected_date = utc_date(sample)

expected = [
    row for row in baseline
    if row["predicted_class"] == selected_class
    and row["model_agreement"] == selected_agreement
]

compare_filter(
    "Class + agreement",
    {
        "predicted_class": selected_class,
        "model_agreement": selected_agreement,
    },
    expected,
)

expected = [
    row for row in baseline
    if row["predicted_class"] == selected_class
    and utc_date(row) == selected_date
]

compare_filter(
    "Date + class",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "predicted_class": selected_class,
    },
    expected,
)

expected = [
    row for row in baseline
    if row["model_agreement"] == selected_agreement
    and utc_date(row) == selected_date
]

compare_filter(
    "Date + agreement",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "model_agreement": selected_agreement,
    },
    expected,
)

expected = [
    row for row in baseline
    if row["predicted_class"] == selected_class
    and row["model_agreement"] == selected_agreement
    and utc_date(row) == selected_date
]

compare_filter(
    "All four filters",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat(),
        "predicted_class": selected_class,
        "model_agreement": selected_agreement,
    },
    expected,
)


# =====================================================
# EMPTY RESULT
# =====================================================

print("\nEMPTY RESULT VALIDATION")
print("-" * 65)

future_date = max(
    utc_date(row) for row in baseline
) + timedelta(days=365)

compare_filter(
    "Valid filters with no matching records",
    {
        "start_date": future_date.isoformat(),
        "predicted_class": selected_class,
        "model_agreement": selected_agreement,
    },
    [],
)


# =====================================================
# INVALID PARAMETERS
# =====================================================

print("\nINVALID PARAMETER VALIDATION")
print("-" * 65)

check_status(
    "Invalid predicted class",
    {"predicted_class": "InvalidClass"},
    422,
)

check_status(
    "Invalid model agreement",
    {"model_agreement": "InvalidAgreement"},
    422,
)

check_status(
    "Incorrect class capitalization",
    {"predicted_class": "benign"},
    422,
)

check_status(
    "Empty predicted class",
    {"predicted_class": ""},
    422,
)

check_status(
    "Empty model agreement",
    {"model_agreement": ""},
    422,
)

check_status(
    "Reversed date range with advanced filter",
    {
        "start_date": "2026-12-31",
        "end_date": "2026-01-01",
        "predicted_class": selected_class,
    },
    400,
)

check_status(
    "Invalid date with advanced filter",
    {
        "start_date": "invalid-date",
        "predicted_class": selected_class,
    },
    422,
)


# =====================================================
# ML SAFETY REGRESSION
# =====================================================

print("\nML SAFETY REGRESSION")
print("-" * 65)

check(
    "All predictions remain experimental",
    all(
        row["experimental"] == "true"
        for row in baseline
    ),
)

check(
    "No confirmed attack flags",
    all(
        row["confirmed_attack"] == "false"
        for row in baseline
    ),
)

check(
    "Automatic ML alerts remain disabled",
    all(
        row["automatic_alert_allowed"] == "false"
        for row in baseline
    ),
)

# Ensure dataset did not change during testing
compare_filter(
    "Baseline dataset unchanged",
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
    print("RESULT: ALL ADVANCED ML CSV FILTER TESTS PASSED")
else:
    print("RESULT: VALIDATION FAILED")

print("=" * 65)

raise SystemExit(1 if failed else 0)
