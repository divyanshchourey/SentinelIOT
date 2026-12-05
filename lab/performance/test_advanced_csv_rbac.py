
import csv
import io
import getpass
import requests

BASE_URL = "http://127.0.0.1:8000"

ENDPOINTS = [
    {
        "name": "ML CSV",
        "path": "/reports/ml-predictions/csv",
        "params": {
            "predicted_class": "Spoofing",
            "model_agreement": "Both suspicious",
        },
    },
    {
        "name": "Security Alert CSV",
        "path": "/reports/security-alerts/csv",
        "params": {
            "alert_type": "bruteforce",
            "severity": "high",
        },
    },
]

passed = 0
failed = 0

print("=" * 65)
print("SENTINELOT - ADVANCED CSV RBAC REGRESSION")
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

    print(f"{username.capitalize()} authentication successful")

    return {
        "Authorization": f"Bearer {data['token']}"
    }


def verify_csv(response, endpoint):

    if not response.headers.get(
        "Content-Type", ""
    ).startswith("text/csv"):
        return False

    reader = csv.DictReader(
        io.StringIO(
            response.content.decode("utf-8-sig")
        )
    )

    rows = list(reader)

    if len(reader.fieldnames or []) != 18:
        return False

    if response.headers.get("X-Record-Count") != str(len(rows)):
        return False

    # Verify that authorized exports respect filters
    for row in rows:

        for field, expected in endpoint["params"].items():

            if row.get(field) != expected:
                return False

    return True


def test_access(
    identity,
    headers,
    expected_status
):

    for endpoint in ENDPOINTS:

        response = requests.get(
            f"{BASE_URL}{endpoint['path']}",
            params=endpoint["params"],
            headers=headers,
            timeout=60,
        )

        condition = (
            response.status_code == expected_status
        )

        if expected_status == 200 and condition:

            condition = verify_csv(
                response,
                endpoint,
            )

        elif expected_status in (401, 403):

            condition = (
                condition
                and not response.headers.get(
                    "Content-Type", ""
                ).startswith("text/csv")
                and "Content-Disposition"
                not in response.headers
            )

        check(
            f"{identity} - {endpoint['name']}",
            condition,
            (
                f"| expected={expected_status}, "
                f"actual={response.status_code}"
            ),
        )


# =====================================================
# UNAUTHENTICATED ACCESS
# =====================================================

print("\nUNAUTHENTICATED ACCESS")
print("-" * 65)

test_access(
    "Unauthenticated",
    {},
    401,
)


# =====================================================
# INVALID TOKEN ACCESS
# =====================================================

print("\nINVALID TOKEN ACCESS")
print("-" * 65)

test_access(
    "Invalid token",
    {
        "Authorization": "Bearer invalid-test-token"
    },
    401,
)


# =====================================================
# ADMIN ACCESS
# =====================================================

print("\nADMIN ACCESS")
print("-" * 65)

admin_headers = authenticate("admin")

test_access(
    "Admin",
    admin_headers,
    200,
)


# =====================================================
# ANALYST ACCESS
# =====================================================

print("\nANALYST ACCESS")
print("-" * 65)

analyst_headers = authenticate("analyst")

test_access(
    "Analyst",
    analyst_headers,
    200,
)


# =====================================================
# VIEWER ACCESS
# =====================================================

print("\nVIEWER ACCESS")
print("-" * 65)

viewer_headers = authenticate("viewer")

test_access(
    "Viewer",
    viewer_headers,
    403,
)


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("FINAL RBAC REGRESSION SUMMARY")
print("=" * 65)

print(f"Total checks : {passed + failed}")
print(f"Passed       : {passed}")
print(f"Failed       : {failed}")

if failed == 0:
    print("RESULT: ALL ADVANCED CSV RBAC TESTS PASSED")
else:
    print("RESULT: RBAC REGRESSION FAILED")

print("=" * 65)

raise SystemExit(1 if failed else 0)
