
import json
import getpass
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8000"
ENDPOINT = "/reports/ml-predictions/csv"

results = []


def login(expected_role):

    print(f"\n--- {expected_role.upper()} LOGIN ---")

    username = input(
        f"Username [{expected_role}]: "
    ).strip() or expected_role

    password = getpass.getpass("Password: ")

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
        data = json.loads(response.read())

    assert data.get("role") == expected_role, (
        f"Expected {expected_role}, "
        f"received {data.get('role')}"
    )

    token = data.get("token") or data.get("access_token")

    assert token, "Authentication token missing"

    print("Authentication: PASSED")

    return token


def test_access(name, expected_status, token=None):

    headers = {}

    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(
        BASE + ENDPOINT,
        headers=headers,
        method="GET"
    )

    try:
        with urllib.request.urlopen(
            request, timeout=60
        ) as response:

            actual_status = response.status
            content = response.read()

            if actual_status == 200:
                assert response.headers.get(
                    "Content-Type", ""
                ).startswith("text/csv")

                assert content.startswith(
                    b"\xef\xbb\xbf"
                )

    except urllib.error.HTTPError as error:
        actual_status = error.code

    passed = actual_status == expected_status

    results.append({
        "test": name,
        "expected": expected_status,
        "actual": actual_status,
        "passed": passed
    })

    print(
        f"{name}: "
        f"{'PASSED' if passed else 'FAILED'} "
        f"(Expected {expected_status}, "
        f"received {actual_status})"
    )


def main():

    print("=" * 60)
    print("SENTINELOT ML CSV RBAC TEST")
    print("=" * 60)

    # Test 1: No authentication
    test_access(
        "Unauthenticated access",
        401
    )

    # Test 2: Invalid authentication
    test_access(
        "Invalid token access",
        401,
        "invalid-test-token"
    )

    # Test 3: Administrator
    admin_token = login("admin")

    test_access(
        "Admin CSV export",
        200,
        admin_token
    )

    # Test 4: Analyst
    analyst_token = login("analyst")

    test_access(
        "Analyst CSV export",
        200,
        analyst_token
    )

    # Test 5: Viewer
    viewer_token = login("viewer")

    test_access(
        "Viewer CSV export",
        403,
        viewer_token
    )

    passed = sum(
        result["passed"] for result in results
    )

    print("\n" + "=" * 60)
    print("RBAC TEST SUMMARY")
    print("=" * 60)

    for result in results:
        status = (
            "PASSED" if result["passed"]
            else "FAILED"
        )

        print(f"{result['test']}: {status}")

    print("\nTotal tests:", len(results))
    print("Passed:", passed)
    print("Failed:", len(results) - passed)

    if passed == len(results):
        print("\nALL ML CSV RBAC TESTS PASSED")
    else:
        print("\nRBAC VALIDATION FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
