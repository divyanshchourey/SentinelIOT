
import json
import getpass
import urllib.request
import urllib.error
import uuid

BASE = "http://127.0.0.1:8000"
INCIDENT_ID = "b46b1f63"

results = []


def login(role):

    print(f"\n--- {role.upper()} LOGIN ---")

    username = input("Username: ")
    password = getpass.getpass("Password: ")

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

    with urllib.request.urlopen(
        request, timeout=15
    ) as response:
        data = json.loads(response.read())

    token = data.get("access_token") or data.get("token")

    assert token, "Authentication token missing"

    return token


def test(name, expected, token=None, iid=INCIDENT_ID):

    headers = {}

    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(
        BASE + f"/incidents/{iid}/report/pdf",
        headers=headers
    )

    try:

        with urllib.request.urlopen(
            request, timeout=30
        ) as response:

            status = response.status
            content = response.read()

            if status == 200:
                assert content.startswith(b"%PDF-")
                assert content.rstrip().endswith(b"%%EOF")
                assert response.headers.get(
                    "Content-Type"
                ) == "application/pdf"

    except urllib.error.HTTPError as error:
        status = error.code

    passed = status == expected

    results.append(passed)

    print(
        f"{name}: "
        f"Expected={expected}, "
        f"Actual={status}, "
        f"{'PASSED' if passed else 'FAILED'}"
    )


print("=" * 60)
print("SENTINELOT PDF RBAC TEST")
print("=" * 60)

# Unauthenticated request
test(
    "Unauthenticated access",
    401
)

# Administrator tests
admin_token = login("admin")

test(
    "Admin PDF access",
    200,
    admin_token
)

test(
    "Nonexistent incident",
    404,
    admin_token,
    iid=str(uuid.uuid4())
)

# Analyst test
analyst_token = login("analyst")

test(
    "Analyst PDF access",
    200,
    analyst_token
)

# Viewer test
viewer_token = login("viewer")

test(
    "Viewer PDF access",
    403,
    viewer_token
)

print("\n" + "=" * 60)
print("RBAC TEST SUMMARY")
print("=" * 60)

print("Total tests:", len(results))
print("Passed:", sum(results))
print("Failed:", len(results) - sum(results))
print("All tests passed:", all(results))

if not all(results):
    raise SystemExit(1)
