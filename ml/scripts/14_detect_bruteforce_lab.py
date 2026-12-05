
"""
SentinelOT - Independent BruteForce Detection Engine
-----------------------------------------------------
Processes laboratory-generated TShark CSV data.

Detection:
- HTTP 401 responses
- Per-client failed authentication counts
- Configurable sliding time window
- Independent rule-based alert generation
- JSON report output

This module does not modify the existing ML models.
"""

import csv
import json
import argparse

from pathlib import Path
from collections import defaultdict, deque
from datetime import datetime, timezone


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "lab"
    / "captures"
    / "live"
    / "bruteforce_packet_features.csv"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "lab"
    / "reports"
    / "bruteforce_lab_detection.json"
)

THRESHOLD = 5
WINDOW_SECONDS = 60
AUTH_SERVER_PORT = "8080"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def utc_timestamp(epoch):
    return datetime.fromtimestamp(
        epoch, tz=timezone.utc
    ).isoformat()


def normalize(value):
    return str(value or "").strip().strip('"')


# --------------------------------------------------
# DETECTION ENGINE
# --------------------------------------------------

def detect_bruteforce(input_file, output_file):

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_file}"
        )

    failed_attempts = defaultdict(deque)
    request_counts = defaultdict(int)

    total_packets = 0
    total_401 = 0
    alerts = []

    with input_file.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "frame.time_epoch",
            "ip.src",
            "ip.dst",
            "tcp.srcport",
            "tcp.dstport",
            "http.request.method",
            "http.response.code",
        }

        available = set(reader.fieldnames or [])

        missing = required - available

        if missing:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing)}"
            )

        for row in reader:

            total_packets += 1

            timestamp = normalize(
                row.get("frame.time_epoch")
            )

            if not timestamp:
                continue

            try:
                current_time = float(timestamp)
            except ValueError:
                continue

            source_ip = normalize(row.get("ip.src"))
            destination_ip = normalize(row.get("ip.dst"))

            source_port = normalize(
                row.get("tcp.srcport")
            )

            destination_port = normalize(
                row.get("tcp.dstport")
            )

            method = normalize(
                row.get("http.request.method")
            )

            response_code = normalize(
                row.get("http.response.code")
            )

            # Count authentication POST requests.
            if (
                method == "POST"
                and destination_port == AUTH_SERVER_PORT
            ):
                request_counts[source_ip] += 1

            # HTTP responses originate from port 8080.
            # Therefore, the destination IP is the client.
            if (
                response_code == "401"
                and source_port == AUTH_SERVER_PORT
            ):

                client_ip = destination_ip

                if not client_ip:
                    continue

                total_401 += 1

                history = failed_attempts[client_ip]

                # Maintain a sliding 60-second window.
                while (
                    history
                    and current_time - history[0] > WINDOW_SECONDS
                ):
                    history.popleft()

                history.append(current_time)

                # Alert when threshold is first reached.
                if len(history) == THRESHOLD:

                    alerts.append({
                        "alert_type": "BRUTEFORCE",
                        "severity": "HIGH",
                        "source_ip": client_ip,
                        "failed_attempts": len(history),
                        "threshold": THRESHOLD,
                        "window_seconds": WINDOW_SECONDS,
                        "timestamp": utc_timestamp(
                            current_time
                        ),
                        "status": "DETECTED"
                    })

    # --------------------------------------------------
    # BUILD REPORT
    # --------------------------------------------------

    clients = set(request_counts) | set(failed_attempts)

    client_results = {}

    for ip in sorted(clients):

        client_results[ip] = {
            "authentication_requests": request_counts[ip],
            "failed_responses_401": len(failed_attempts[ip]),
            "detection_status": (
                "BRUTEFORCE_DETECTED"
                if any(
                    alert["source_ip"] == ip
                    for alert in alerts
                )
                else "NORMAL"
            )
        }

    report = {
        "project": "SentinelOT",
        "module": "Independent BruteForce Detection",
        "detection_method": "Sliding Window Rule-Based",
        "input_file": str(input_file),
        "configuration": {
            "threshold": THRESHOLD,
            "window_seconds": WINDOW_SECONDS,
            "authentication_server_port": AUTH_SERVER_PORT
        },
        "statistics": {
            "total_csv_rows": total_packets,
            "total_post_requests": sum(request_counts.values()),
            "total_http_401_responses": total_401,
            "total_alerts": len(alerts),
            "unique_clients": len(clients)
        },
        "clients": client_results,
        "alerts": alerts
    }

    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output_file.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # --------------------------------------------------
    # CONSOLE OUTPUT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("SENTINELOT - BRUTEFORCE DETECTION RESULTS")
    print("=" * 60)

    print(f"CSV rows       : {total_packets}")
    print(f"POST requests  : {sum(request_counts.values())}")
    print(f"HTTP 401       : {total_401}")
    print(f"Unique clients : {len(clients)}")
    print(f"Alerts         : {len(alerts)}")

    print("\nCLIENT RESULTS")

    for ip, result in client_results.items():

        print(
            f"{ip} | "
            f"Requests: {result['authentication_requests']} | "
            f"401: {result['failed_responses_401']} | "
            f"Status: {result['detection_status']}"
        )

    print("\nALERTS")

    if alerts:
        for alert in alerts:
            print(
                f"[{alert['severity']}] "
                f"{alert['alert_type']} | "
                f"IP: {alert['source_ip']} | "
                f"Attempts: {alert['failed_attempts']}"
            )
    else:
        print("No BruteForce activity detected.")

    print("\nREPORT SAVED:")
    print(output_file)

    print("=" * 60)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SentinelOT Independent BruteForce Detector"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    args = parser.parse_args()

    try:
        detect_bruteforce(
            args.input,
            args.output
        )

    except Exception as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)
