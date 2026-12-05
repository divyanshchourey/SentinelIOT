
import getpass
import requests

from collections import Counter
from datetime import datetime, timezone

BASE_URL = "http://127.0.0.1:8000"
INCIDENT_URL = f"{BASE_URL}/incidents"

passed = 0
failed = 0

print("=" * 65)
print("SENTINELOT - INCIDENT FILTER REGRESSION")
print("=" * 65)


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


def authenticate(username):

    password = getpass.getpass(
        f"Enter {username} password: "
    )

    response = requests.post(
        f"{BASE_URL}/auth/login",
        json={
            "username": username,
            "password": password,
        },
        timeout=30,
    )

    del password

    if response.status_code != 200:
        raise SystemExit(
            f"{username} login failed: "
            f"HTTP {response.status_code}"
        )

    data = response.json()

    if data.get("role") != username:
        raise SystemExit(
            f"Unexpected role for {username}"
        )

    print(
        f"{username.capitalize()} "
        "authentication successful"
    )

    return {
        "Authorization": f"Bearer {data['token']}"
    }


def fetch_list(path, headers, params=None):

    response = requests.get(
        f"{BASE_URL}{path}",
        headers=headers,
        params=params or {},
        timeout=30,
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"{path}: HTTP {response.status_code}"
        )

    data = response.json()

    if not isinstance(data, list):
        raise RuntimeError(
            f"{path}: Expected JSON list"
        )

    return data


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
    ).date().isoformat()


# =====================================================
# UNAUTHENTICATED ACCESS
# =====================================================

print("\nUNAUTHENTICATED ACCESS")
print("-" * 65)

response = requests.get(
    INCIDENT_URL,
    params={"severity": "high"},
    timeout=30,
)

check(
    "Unauthenticated filtered incident access",
    response.status_code == 401,
    f"| HTTP {response.status_code}",
)


# =====================================================
# INVALID TOKEN ACCESS
# =====================================================

print("\nINVALID TOKEN ACCESS")
print("-" * 65)

response = requests.get(
    INCIDENT_URL,
    headers={
        "Authorization": "Bearer invalid-test-token"
    },
    params={"severity": "high"},
    timeout=30,
)

check(
    "Invalid token filtered incident access",
    response.status_code == 401,
    f"| HTTP {response.status_code}",
)


# =====================================================
# ADMIN ACCESS AND BASELINE
# =====================================================

print("\nADMIN ACCESS")
print("-" * 65)

admin_headers = authenticate("admin")

baseline = fetch_list(
    "/incidents",
    admin_headers,
)

if not baseline:
    raise SystemExit(
        "No incidents available for validation."
    )

if len(baseline) >= 200:
    raise SystemExit(
        "Incident baseline may be truncated."
    )

check(
    "Admin incident access",
    isinstance(baseline, list),
    f"| incidents={len(baseline)}",
)

sample = baseline[0]

selected_date = utc_date(sample)

filter_params = {
    "status": sample["status"],
    "severity": sample["severity"],
    "start_date": selected_date,
    "end_date": selected_date,
}

expected_filtered = [
    row for row in baseline
    if row["status"] == sample["status"]
    and row["severity"] == sample["severity"]
    and utc_date(row) == selected_date
]

admin_filtered = fetch_list(
    "/incidents",
    admin_headers,
    filter_params,
)

check(
    "Admin combined filter access",
    admin_filtered == expected_filtered,
    f"| incidents={len(admin_filtered)}",
)


# =====================================================
# ANALYST ACCESS
# =====================================================

print("\nANALYST ACCESS")
print("-" * 65)

analyst_headers = authenticate("analyst")

analyst_incidents = fetch_list(
    "/incidents",
    analyst_headers,
)

check(
    "Analyst incident access",
    analyst_incidents == baseline,
    f"| incidents={len(analyst_incidents)}",
)

analyst_filtered = fetch_list(
    "/incidents",
    analyst_headers,
    filter_params,
)

check(
    "Analyst combined filter access",
    analyst_filtered == expected_filtered,
    f"| incidents={len(analyst_filtered)}",
)


# =====================================================
# VIEWER ACCESS
# =====================================================

print("\nVIEWER ACCESS")
print("-" * 65)

viewer_headers = authenticate("viewer")

viewer_incidents = fetch_list(
    "/incidents",
    viewer_headers,
)

check(
    "Viewer incident access",
    viewer_incidents == baseline,
    f"| incidents={len(viewer_incidents)}",
)

viewer_filtered = fetch_list(
    "/incidents",
    viewer_headers,
    filter_params,
)

check(
    "Viewer combined filter access",
    viewer_filtered == expected_filtered,
    f"| incidents={len(viewer_filtered)}",
)


# =====================================================
# INDEPENDENT ALERT COUNT VALIDATION
# =====================================================

print("\nINDEPENDENT ALERT COUNT VALIDATION")
print("-" * 65)

general_alerts = fetch_list(
    "/alerts",
    admin_headers,
    {"limit": 500},
)

bruteforce_alerts = fetch_list(
    "/bruteforce-alerts",
    admin_headers,
    {"limit": 500},
)

if (
    len(general_alerts) >= 500
    or len(bruteforce_alerts) >= 500
):
    raise SystemExit(
        "Alert listing may be truncated. "
        "Independent counts cannot be verified."
    )

print(f"General alerts: {len(general_alerts)}")
print(f"Brute-force alerts: {len(bruteforce_alerts)}")

general_counts = Counter(
    row["incident_id"]
    for row in general_alerts
)

bruteforce_counts = Counter(
    row["incident_id"]
    for row in bruteforce_alerts
)

combined_counts = (
    general_counts + bruteforce_counts
)

for incident in baseline:

    incident_id = incident["id"]

    expected = combined_counts.get(
        incident_id,
        0,
    )

    actual = incident["alert_count"]

    check(
        f"Independent alert count: {incident_id}",
        actual == expected,
        (
            f"| general={general_counts[incident_id]}, "
            f"bruteforce={bruteforce_counts[incident_id]}, "
            f"expected={expected}, actual={actual}"
        ),
    )

check(
    "Total incident alert count consistency",
    sum(
        row["alert_count"]
        for row in baseline
    )
    == sum(
        combined_counts.get(row["id"], 0)
        for row in baseline
    ),
)

check(
    "Filtered incident alert counts preserved",
    all(
        row["alert_count"]
        == combined_counts.get(row["id"], 0)
        for row in admin_filtered
    ),
)


# =====================================================
# DATA INTEGRITY REGRESSION
# =====================================================

print("\nDATA INTEGRITY REGRESSION")
print("-" * 65)

final_baseline = fetch_list(
    "/incidents",
    admin_headers,
)

check(
    "Incident dataset unchanged",
    final_baseline == baseline,
    (
        f"| expected={len(baseline)}, "
        f"actual={len(final_baseline)}"
    ),
)

final_general = fetch_list(
    "/alerts",
    admin_headers,
    {"limit": 500},
)

final_bruteforce = fetch_list(
    "/bruteforce-alerts",
    admin_headers,
    {"limit": 500},
)

check(
    "General alert dataset unchanged",
    final_general == general_alerts,
)

check(
    "Brute-force alert dataset unchanged",
    final_bruteforce == bruteforce_alerts,
)


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("FINAL REGRESSION SUMMARY")
print("=" * 65)

print(f"Total checks : {passed + failed}")
print(f"Passed       : {passed}")
print(f"Failed       : {failed}")

if failed == 0:
    print(
        "RESULT: ALL INCIDENT FILTER "
        "REGRESSION TESTS PASSED"
    )
else:
    print("RESULT: REGRESSION FAILED")

print("=" * 65)

raise SystemExit(1 if failed else 0)
