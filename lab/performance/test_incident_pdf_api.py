import json
import urllib.request
import urllib.error
import urllib.parse
import getpass
from pathlib import Path

BASE = "http://127.0.0.1:8000"

ROOT = Path(__file__).resolve().parents[2]


def main():

    print("=" * 60)
    print("SENTINELOT PDF API TEST")
    print("=" * 60)

    # Authentication
    username = input("Admin username: ")
    password = getpass.getpass("Admin password: ")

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

    with urllib.request.urlopen(request) as response:
        login = json.loads(response.read())

    token = login.get("access_token") or login.get("token")

    assert token, "Authentication token not found"

    headers = {
        "Authorization": f"Bearer {token}"
    }

    print("\nAuthentication: PASSED")

    # Retrieve existing incidents
    request = urllib.request.Request(
        BASE + "/incidents",
        headers=headers
    )

    with urllib.request.urlopen(request) as response:
        incidents = json.loads(response.read())

    assert isinstance(incidents, list)
    assert incidents, "No incidents available"

    print("\nAVAILABLE INCIDENTS")

    for index, incident in enumerate(incidents, 1):
        print(
            index,
            incident["id"],
            incident.get("title"),
            incident.get("severity")
        )

    selection = int(input("\nSelect incident number: "))

    assert 1 <= selection <= len(incidents), \
        "Invalid incident selection"

    iid = incidents[selection - 1]["id"]

    encoded_id = urllib.parse.quote(
        str(iid), safe=""
    )

    # Download incident PDF
    request = urllib.request.Request(
        BASE + f"/incidents/{encoded_id}/report/pdf",
        headers=headers
    )

    with urllib.request.urlopen(request) as response:

        status = response.status

        content_type = response.headers.get(
            "Content-Type"
        )

        disposition = response.headers.get(
            "Content-Disposition"
        )

        cache_control = response.headers.get(
            "Cache-Control"
        )

        pdf_bytes = response.read()

    # Validate response
    assert status == 200
    assert content_type == "application/pdf"
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    assert "attachment" in (disposition or "")
    assert "no-store" in (cache_control or "")

    # Save downloaded PDF
    output = (
        ROOT / "lab" / "reports"
        / "api_incident_report.pdf"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_bytes(pdf_bytes)

    print("\n" + "=" * 60)
    print("PDF API TEST RESULTS")
    print("=" * 60)

    print("Incident ID:", iid)
    print("HTTP status:", status)
    print("Content type:", content_type)
    print("Content disposition:", disposition)
    print("Cache control:", cache_control)
    print("PDF header validation: PASSED")
    print("PDF EOF validation: PASSED")
    print("PDF size:", len(pdf_bytes), "bytes")
    print("Output:", output.resolve())

    print("\nAUTHENTICATED PDF DOWNLOAD: PASSED")


if __name__ == "__main__":

    try:
        main()

    except urllib.error.HTTPError as error:
        print("\nHTTP ERROR:", error.code)
        print(error.read().decode(
            "utf-8", errors="replace"
        ))
        raise SystemExit(1)

    except Exception as error:
        print("\nTEST FAILED:", error)
        raise SystemExit(1)