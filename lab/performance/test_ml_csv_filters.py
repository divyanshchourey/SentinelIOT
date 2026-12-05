
import csv
import io
import json
import getpass
import urllib.request
import urllib.error
import urllib.parse
from datetime import datetime, timezone, timedelta

BASE = "http://127.0.0.1:8000"
ENDPOINT = "/reports/ml-predictions/csv"

results = []


def login():

    username = input("Admin username [admin]: ").strip() or "admin"
    password = getpass.getpass("Admin password: ")

    payload = json.dumps({
        "username": username,
        "password": password
    }).encode("utf-8")

    request = urllib.request.Request(
        BASE + "/auth/login",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=15) as response:
        data = json.loads(response.read())

    assert data.get("role") == "admin"

    token = data.get("token") or data.get("access_token")

    assert token

    return token


def fetch_csv(token, params=None):

    url = BASE + ENDPOINT

    if params:
        url += "?" + urllib.parse.urlencode(params)

    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}"}
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:

            content = response.read().decode("utf-8-sig")

            reader = csv.DictReader(io.StringIO(content))
            rows = list(reader)

            assert reader.fieldnames is not None
            assert len(reader.fieldnames) == 18

            assert len(rows) == int(
                response.headers["X-Record-Count"]
            )

            return response.status, rows

    except urllib.error.HTTPError as error:
        return error.code, []


def prediction_date(row):

    timestamp = datetime.fromisoformat(
        row["timestamp"].replace("Z", "+00:00")
    )

    assert timestamp.tzinfo is not None

    return timestamp.astimezone(timezone.utc).date()


def check(name, condition):

    results.append(bool(condition))

    print(
        f"{name}: "
        f"{'PASSED' if condition else 'FAILED'}"
    )


def main():

    print("=" * 60)
    print("SENTINELOT ML CSV DATE FILTER TEST")
    print("=" * 60)

    token = login()

    print("\nAuthentication: PASSED")

    # Retrieve baseline records
    status, baseline = fetch_csv(token)

    assert status == 200
    assert baseline, "No predictions available for testing"

    dates = sorted({
        prediction_date(row)
        for row in baseline
    })

    first_date = dates[0]
    last_date = dates[-1]

    print("\nBaseline records:", len(baseline))
    print("Earliest prediction date:", first_date)
    print("Latest prediction date:", last_date)
    print("Timezone: UTC\n")

    # Test 1: Single-day export
    status, rows = fetch_csv(token, {
        "start_date": str(first_date),
        "end_date": str(first_date)
    })

    expected_ids = {
        row["event_id"] for row in baseline
        if prediction_date(row) == first_date
    }

    actual_ids = {
        row["event_id"] for row in rows
    }

    check(
        "Single-day filtering",
        status == 200 and actual_ids == expected_ids
    )

    print("  Exported records:", len(rows))

    # Test 2: Complete date range
    status, rows = fetch_csv(token, {
        "start_date": str(first_date),
        "end_date": str(last_date)
    })

    check(
        "Complete date range",
        status == 200 and
        {r["event_id"] for r in rows} ==
        {r["event_id"] for r in baseline}
    )

    # Test 3: Start date only
    status, rows = fetch_csv(token, {
        "start_date": str(last_date)
    })

    expected_ids = {
        row["event_id"] for row in baseline
        if prediction_date(row) >= last_date
    }

    check(
        "Start-date-only filtering",
        status == 200 and
        {r["event_id"] for r in rows} == expected_ids
    )

    # Test 4: End date only
    status, rows = fetch_csv(token, {
        "end_date": str(first_date)
    })

    expected_ids = {
        row["event_id"] for row in baseline
        if prediction_date(row) <= first_date
    }

    check(
        "End-date-only filtering",
        status == 200 and
        {r["event_id"] for r in rows} == expected_ids
    )

    # Test 5: Empty date range
    future_date = max(
        last_date,
        datetime.now(timezone.utc).date()
    ) + timedelta(days=365)

    status, rows = fetch_csv(token, {
        "start_date": str(future_date),
        "end_date": str(future_date)
    })

    check(
        "Empty date range",
        status == 200 and len(rows) == 0
    )

    # Test 6: Reversed date range
    status, _ = fetch_csv(token, {
        "start_date": str(future_date),
        "end_date": str(first_date)
    })

    check("Invalid date range rejection", status == 400)

    # Test 7: Invalid date format
    status, _ = fetch_csv(token, {
        "start_date": "invalid-date"
    })

    check("Invalid date format rejection", status == 422)

    # Test 8: Date overflow protection
    status, _ = fetch_csv(token, {
        "end_date": "9999-12-31"
    })

    check("Date overflow protection", status == 400)

    print("\n" + "=" * 60)
    print("DATE FILTER TEST SUMMARY")
    print("=" * 60)

    print("Total tests:", len(results))
    print("Passed:", sum(results))
    print("Failed:", len(results) - sum(results))

    if all(results):
        print("\nALL ML CSV DATE FILTER TESTS PASSED")
    else:
        print("\nDATE FILTER VALIDATION FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
