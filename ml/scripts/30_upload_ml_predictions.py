
from pathlib import Path
import argparse
import json
import urllib.request
import urllib.error
from dotenv import dotenv_values

# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = ROOT / "SentinelOT" / ".env"

REPORT_PATH = (
    ROOT / "lab" / "reports" /
    "live_hybrid_predictions.jsonl"
)

API_URL = "http://127.0.0.1:8000/events/ml"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise ValueError("Limit must be positive")

    if not ENV_PATH.is_file():
        raise FileNotFoundError(ENV_PATH)

    if not REPORT_PATH.is_file():
        raise FileNotFoundError(REPORT_PATH)

    api_key = dotenv_values(ENV_PATH).get("INGEST_KEY")

    if not api_key:
        raise RuntimeError("INGEST_KEY not found")

    print("=" * 65)
    print("SENTINELOT - ML PREDICTION UPLOADER")
    print("=" * 65)
    print("Mode: Experimental predictions only")
    print("Automatic ML alerts: DISABLED")
    print("Report:", REPORT_PATH)
    print("API:", API_URL)
    print()

    stored = 0
    duplicates = 0
    failed = 0
    processed = 0

    with REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            if (
                args.limit is not None
                and processed >= args.limit
            ):
                break

            processed += 1

            try:

                prediction = json.loads(line)

                # Enforce experimental monitoring policy.
                if (
                    prediction.get("experimental") is not True
                    or prediction.get("confirmed_attack") is not False
                    or prediction.get("automatic_alert_allowed") is not False
                ):
                    raise ValueError(
                        "Prediction violates experimental policy"
                    )

                payload = json.dumps(
                    prediction,
                    allow_nan=False
                ).encode("utf-8")

                request = urllib.request.Request(
                    API_URL,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": api_key
                    },
                    method="POST"
                )

                with urllib.request.urlopen(
                    request, timeout=15
                ) as response:

                    result = json.loads(
                        response.read().decode("utf-8")
                    )

                status = result.get("status")

                if status == "stored":
                    stored += 1

                elif status == "duplicate":
                    duplicates += 1

                else:
                    raise RuntimeError(
                        f"Unexpected response: {status}"
                    )

                print(
                    f"[{processed:04d}] "
                    f"{prediction['predicted_class']:<16} "
                    f"| {status.upper()}"
                )

            except urllib.error.HTTPError as error:

                failed += 1

                print(
                    f"[FAILED] Line {line_number}: "
                    f"HTTP {error.code}"
                )

                print(
                    error.read().decode(
                        "utf-8", errors="replace"
                    )
                )

                if error.code in (401, 403):
                    print("Authentication failed. Stopping.")
                    break

            except urllib.error.URLError as error:

                failed += 1
                print(f"[FAILED] API unavailable: {error.reason}")
                break

            except Exception as error:

                failed += 1
                print(f"[FAILED] Line {line_number}: {error}")

    print()
    print("=" * 65)
    print("UPLOAD SUMMARY")
    print("=" * 65)

    print("Processed  :", processed)
    print("Stored     :", stored)
    print("Duplicates :", duplicates)
    print("Failed     :", failed)

    if failed == 0 and processed > 0:
        print("ML PREDICTION UPLOAD: SUCCESS")
    else:
        print("ML PREDICTION UPLOAD: REVIEW REQUIRED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
