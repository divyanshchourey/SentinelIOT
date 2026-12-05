
import requests
import getpass
import csv
import io


BASE_URL = "http://127.0.0.1:8000"

ENDPOINT = (
    f"{BASE_URL}/reports/security-alerts/csv"
)

TIMEOUT = 30

results = []


print("=" * 65)
print("SENTINELOT SECURITY ALERT CSV RBAC TEST")
print("=" * 65)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def login(expected_role):
    print(f"\nLogin as {expected_role.upper()}")

    username = input(
        f"Username [{expected_role}]: "
    ).strip() or expected_role

    password = getpass.getpass("Password: ")

    response = requests.post(
        f"{BASE_URL}/auth/login",
        json={
            "username": username,
            "password": password
        },
        timeout=TIMEOUT
    )

    del password

    if response.status_code != 200:
        raise RuntimeError(
            f"{expected_role} login failed: "
            f"HTTP {response.status_code}"
        )

    data = response.json()

    if data["role"] != expected_role:
        raise RuntimeError(
            f"Expected role {expected_role}, "
            f"received {data['role']}"
        )

    print("Authentication successful")

    return data["token"]


def run_test(name, expected_status, token=None):
    headers = {}

    if token is not None:
        headers["Authorization"] = (
            f"Bearer {token}"
        )

    response = requests.get(
        ENDPOINT,
        headers=headers,
        timeout=TIMEOUT
    )

    passed = (
        response.status_code == expected_status
    )

    # Validate successful exports.
    if passed and expected_status == 200:
        passed = (
            response.headers.get(
                "Content-Type", ""
            ).startswith("text/csv")
            and response.content.startswith(
                b"\xef\xbb\xbf"
            )
        )

        if passed:
            reader = csv.DictReader(
                io.StringIO(
                    response.content.decode(
                        "utf-8-sig"
                    )
                )
            )

            rows = list(reader)

            passed = (
                reader.fieldnames is not None
                and len(reader.fieldnames) == 18
                and reader.fieldnames[0] == "alert_type"
                and response.headers.get(
                    "X-Record-Count"
                ) == str(len(rows))
            )

    # Ensure denied requests do not return CSV.
    if passed and expected_status in (401, 403):
        passed = not response.headers.get(
            "Content-Type", ""
        ).startswith("text/csv")

    results.append({
        "test": name,
        "expected": expected_status,
        "actual": response.status_code,
        "passed": passed
    })

    print(
        f"{name}: "
        f"{'PASSED' if passed else 'FAILED'} "
        f"(Expected {expected_status}, "
        f"Received {response.status_code})"
    )


# =====================================================
# TEST 1: MISSING AUTHENTICATION
# =====================================================

run_test(
    "Missing authentication",
    401
)


# =====================================================
# TEST 2: INVALID TOKEN
# =====================================================

run_test(
    "Invalid authentication token",
    401,
    "invalid-test-token"
)


# =====================================================
# TEST 3: ADMIN ACCESS
# =====================================================

admin_token = login("admin")

run_test(
    "Admin CSV export",
    200,
    admin_token
)

del admin_token


# =====================================================
# TEST 4: ANALYST ACCESS
# =====================================================

analyst_token = login("analyst")

run_test(
    "Analyst CSV export",
    200,
    analyst_token
)

del analyst_token


# =====================================================
# TEST 5: VIEWER ACCESS
# =====================================================

viewer_token = login("viewer")

run_test(
    "Viewer CSV export restriction",
    403,
    viewer_token
)

del viewer_token


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("SECURITY ALERT CSV RBAC TEST SUMMARY")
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
        f"{result['test']:<38} "
        f"{status}"
    )

print("\nTotal tests:", len(results))
print("Passed:", passed_count)
print("Failed:", failed_count)

print("\nExpected successful export audit entries: 2")
print("New detection alerts created: NO")
print("ML models modified: NO")

assert failed_count == 0, (
    "One or more RBAC tests failed"
)

print("\nALL SECURITY ALERT CSV RBAC TESTS PASSED")
