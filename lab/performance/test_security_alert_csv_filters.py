
import csv
import io
import getpass
import requests

from datetime import datetime, date, timedelta


BASE_URL = "http://127.0.0.1:8000"

ENDPOINT = (
    f"{BASE_URL}/reports/security-alerts/csv"
)

TIMEOUT = 30

results = []


print("=" * 65)
print("SENTINELOT SECURITY ALERT CSV FILTER TEST")
print("=" * 65)


# =====================================================
# ADMIN AUTHENTICATION
# =====================================================

username = input(
    "Admin username [admin]: "
).strip() or "admin"

password = getpass.getpass("Admin password: ")

login_response = requests.post(
    f"{BASE_URL}/auth/login",
    json={
        "username": username,
        "password": password
    },
    timeout=TIMEOUT
)

del password

assert login_response.status_code == 200

login_data = login_response.json()

assert login_data["role"] == "admin"

headers = {
    "Authorization": (
        f"Bearer {login_data['token']}"
    )
}

print("\nAdmin authentication: PASSED")


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def parse_csv(response):
    assert response.headers.get(
        "Content-Type", ""
    ).startswith("text/csv")

    assert response.content.startswith(
        b"\xef\xbb\xbf"
    )

    reader = csv.DictReader(
        io.StringIO(
            response.content.decode("utf-8-sig")
        )
    )

    assert reader.fieldnames is not None
    assert len(reader.fieldnames) == 18

    rows = list(reader)

    assert int(
        response.headers["X-Record-Count"]
    ) == len(rows)

    assert int(
        response.headers["X-General-Alert-Count"]
    ) == sum(
        row["alert_type"] == "general"
        for row in rows
    )

    assert int(
        response.headers["X-BruteForce-Alert-Count"]
    ) == sum(
        row["alert_type"] == "bruteforce"
        for row in rows
    )

    return rows


def record_date(row):
    return datetime.fromisoformat(
        row["timestamp"]
    ).date()


def run_test(
    name,
    params,
    expected_status,
    expected_rows=None
):
    response = requests.get(
        ENDPOINT,
        headers=headers,
        params=params,
        timeout=TIMEOUT
    )

    passed = (
        response.status_code == expected_status
    )

    actual_count = None

    if passed and expected_status == 200:
        rows = parse_csv(response)

        actual_count = len(rows)

        # Compare complete CSV records, not just counts.
        passed = rows == expected_rows

    elif passed:
        passed = not response.headers.get(
            "Content-Type", ""
        ).startswith("text/csv")

    results.append({
        "name": name,
        "passed": passed,
        "expected_status": expected_status,
        "actual_status": response.status_code
    })

    print(
        f"{name}: "
        f"{'PASSED' if passed else 'FAILED'} "
        f"(HTTP {response.status_code})"
    )

    if actual_count is not None:
        print(
            f"  Expected records: "
            f"{len(expected_rows)}"
        )
        print(
            f"  Actual records: {actual_count}"
        )


# =====================================================
# RETRIEVE BASELINE CSV
# =====================================================

baseline_response = requests.get(
    ENDPOINT,
    headers=headers,
    timeout=TIMEOUT
)

assert baseline_response.status_code == 200

baseline_rows = parse_csv(
    baseline_response
)

assert baseline_rows, (
    "No existing alerts available for "
    "date filtering tests"
)

available_dates = sorted({
    record_date(row)
    for row in baseline_rows
})

first_date = available_dates[0]
last_date = available_dates[-1]

selected_date = last_date

future_date = last_date + timedelta(days=365)

print("\nBaseline alert records:", len(baseline_rows))

print("Available UTC dates:")

for available_date in available_dates:
    count = sum(
        record_date(row) == available_date
        for row in baseline_rows
    )

    print(
        f"  {available_date}: "
        f"{count} alerts"
    )

print("\nFirst alert date:", first_date)
print("Last alert date:", last_date)
print("Selected test date:", selected_date)

print("\n" + "-" * 65)


# =====================================================
# TEST 1: SINGLE-DAY FILTER
# =====================================================

single_day_rows = [
    row for row in baseline_rows
    if record_date(row) == selected_date
]

run_test(
    "Single-day filter",
    {
        "start_date": selected_date.isoformat(),
        "end_date": selected_date.isoformat()
    },
    200,
    single_day_rows
)


# =====================================================
# TEST 2: COMPLETE DATE RANGE
# =====================================================

run_test(
    "Complete date range",
    {
        "start_date": first_date.isoformat(),
        "end_date": last_date.isoformat()
    },
    200,
    baseline_rows
)


# =====================================================
# TEST 3: START DATE ONLY
# =====================================================

start_only_rows = [
    row for row in baseline_rows
    if record_date(row) >= selected_date
]

run_test(
    "Start date only",
    {
        "start_date": selected_date.isoformat()
    },
    200,
    start_only_rows
)


# =====================================================
# TEST 4: END DATE ONLY
# =====================================================

end_only_rows = [
    row for row in baseline_rows
    if record_date(row) <= first_date
]

run_test(
    "End date only",
    {
        "end_date": first_date.isoformat()
    },
    200,
    end_only_rows
)


# =====================================================
# TEST 5: EMPTY FUTURE DATE RANGE
# =====================================================

run_test(
    "Empty future date range",
    {
        "start_date": future_date.isoformat(),
        "end_date": future_date.isoformat()
    },
    200,
    []
)


# =====================================================
# TEST 6: REVERSED DATE RANGE
# =====================================================

run_test(
    "Reversed date range rejection",
    {
        "start_date": future_date.isoformat(),
        "end_date": first_date.isoformat()
    },
    400
)


# =====================================================
# TEST 7: INVALID DATE FORMAT
# =====================================================

run_test(
    "Invalid date format rejection",
    {
        "start_date": "invalid-date"
    },
    422
)


# =====================================================
# TEST 8: DATE OVERFLOW PROTECTION
# =====================================================

run_test(
    "Maximum end date rejection",
    {
        "end_date": date.max.isoformat()
    },
    400
)


# =====================================================
# TEST 9: EXCLUDE ALL EXISTING ALERTS
# =====================================================

previous_date = first_date - timedelta(days=1)

run_test(
    "Exclude all existing alerts",
    {
        "end_date": previous_date.isoformat()
    },
    200,
    []
)


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("SECURITY ALERT CSV FILTER TEST SUMMARY")
print("=" * 65)

passed_count = sum(
    result["passed"]
    for result in results
)

failed_count = len(results) - passed_count

for result in results:
    status = (
        "PASSED"
        if result["passed"]
        else "FAILED"
    )

    print(
        f"{result['name']:<38} "
        f"{status}"
    )

print("\nTotal tests:", len(results))
print("Passed:", passed_count)
print("Failed:", failed_count)

print("\nBaseline alert records:", len(baseline_rows))
print("Distinct UTC alert dates:", len(available_dates))
print("Expected successful export audit entries: 7")

if len(available_dates) == 1:
    print(
        "\nNOTE: All existing alerts occur on "
        "one UTC date. Multi-day populated "
        "range coverage remains limited."
    )

print("\nNew detection alerts created: NO")
print("ML models modified: NO")

assert failed_count == 0, (
    "One or more date filtering tests failed"
)

print("\nALL SECURITY ALERT CSV FILTER TESTS PASSED")
