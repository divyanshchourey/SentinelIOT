
"""
SentinelOT - Live Independent BruteForce Detector

Monitors live HTTP 401 responses using TShark.
Uses a sliding time window to detect repeated failures.

Designed for the authorized SentinelOT two-laptop lab.
"""

import argparse
import csv
import json
import subprocess
import sys
import os
import hashlib
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from dotenv import load_dotenv

from pathlib import Path
from collections import defaultdict, deque
from datetime import datetime, timezone


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_TSHARK = Path(
    r"C:\Program Files\Wireshark\tshark.exe"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "lab"
    / "reports"
    / "live_bruteforce_alerts.json"
)

THRESHOLD = 5
WINDOW_SECONDS = 60
SERVER_PORT = "8080"


# -------------------------------------------------
# REPORT MANAGEMENT
# -------------------------------------------------

def publish_alert(alert):
    """Deliver a detected lab alert to the local SentinelOT API."""
    payload = {
        "ts": alert["timestamp"],
        "source_ip": alert["source_ip"],
        "destination_ip": alert["server_ip"],
        "failed_attempts": alert["failed_attempts"],
        "threshold": alert["threshold"],
        "window_seconds": alert["window_seconds"],
        "severity": alert["severity"].lower(),
        "detector": "independent_bruteforce",
    }
    payload["event_id"] = "bf-" + hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    alert["event_id"] = payload["event_id"]
    request = Request(
        "http://127.0.0.1:8000/events/bruteforce",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "x-api-key": os.environ["INGEST_KEY"]},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=3) as response:
                result = json.load(response)
            if result.get("status") not in ("stored", "duplicate"):
                raise ValueError("Unexpected API response")
            alert["delivery_status"] = result["status"]
            print("[API]", result["status"], payload["event_id"])
            return
        except HTTPError as exc:
            print("[API] HTTP", exc.code)
            if exc.code < 500 and exc.code != 429:
                break
        except (URLError, OSError, ValueError) as exc:
            print("[API] Delivery failed:", type(exc).__name__)
        if attempt < 2:
            time.sleep(attempt + 1)
    alert["delivery_status"] = "failed"
    print("[API] Alert retained in local report; delivery not confirmed.")


def save_report(output_file, events, alerts, packet_count):

    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    report = {
        "project": "SentinelOT",
        "module": "Live Independent BruteForce Detector",
        "method": "TShark + Sliding Window",
        "configuration": {
            "threshold": THRESHOLD,
            "window_seconds": WINDOW_SECONDS,
            "server_port": SERVER_PORT
        },
        "statistics": {
            "observed_401_responses": packet_count,
            "total_alerts": len(alerts)
        },
        "events": events,
        "alerts": alerts,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with output_file.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)


# -------------------------------------------------
# LIVE DETECTOR
# -------------------------------------------------

def monitor(interface, client_ip, tshark, output_file):

    env_path = PROJECT_ROOT / "SentinelOT" / ".env"

    print(f"Loading configuration from: {env_path}")

    if not env_path.is_file():
        raise FileNotFoundError(f".env not found: {env_path}")

    load_dotenv(env_path, override=True)

    if not os.getenv("INGEST_KEY"):
        raise RuntimeError("INGEST_KEY missing from project .env")

    if not tshark.exists():
        raise FileNotFoundError(
            f"TShark not found: {tshark}"
        )

    display_filter = (
        f"tcp.srcport == {SERVER_PORT} "
        f"&& http.response.code == 401"
    )

    if client_ip:
        display_filter += f" && ip.dst == {client_ip}"

    command = [
        str(tshark),
        "-n",
        "-l",
        "-i", str(interface),
        "-Y", display_filter,
        "-T", "fields",
        "-E", "separator=,",
        "-E", "quote=d",
        "-e", "frame.time_epoch",
        "-e", "ip.src",
        "-e", "ip.dst",
        "-e", "tcp.srcport",
        "-e", "http.response.code"
    ]

    attempts = defaultdict(deque)
    alerted = set()

    events = []
    alerts = []

    packet_count = 0

    print("\n" + "=" * 60)
    print("SENTINELOT - LIVE BRUTEFORCE DETECTOR")
    print("=" * 60)

    print(f"Interface       : {interface}")
    print(f"Client filter   : {client_ip or 'All clients'}")
    print(f"Server port     : {SERVER_PORT}")
    print(f"Threshold       : {THRESHOLD}")
    print(f"Window          : {WINDOW_SECONDS} seconds")
    print(f"Output          : {output_file}")

    print("\nStarting live monitoring...")
    print("Press CTRL+C to stop.\n")

    process = None

    try:

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )

        reader = csv.reader(process.stdout)

        for row in reader:

            if len(row) < 5:
                continue

            timestamp, server_ip, source_ip, source_port, code = (
                value.strip().strip('"')
                for value in row[:5]
            )

            if code != "401":
                continue

            if source_port != SERVER_PORT:
                continue

            if not timestamp or not source_ip:
                continue

            try:
                current_time = float(timestamp)
            except ValueError:
                continue

            packet_count += 1

            history = attempts[source_ip]

            # Remove attempts outside the time window.
            while (
                history
                and current_time - history[0] > WINDOW_SECONDS
            ):
                history.popleft()

            if len(history) < THRESHOLD:
                alerted.discard(source_ip)
            history.append(current_time)

            count = len(history)

            event = {
                "source_ip": source_ip,
                "server_ip": server_ip,
                "response_code": 401,
                "attempts_in_window": count,
                "timestamp": datetime.fromtimestamp(
                    current_time,
                    tz=timezone.utc
                ).isoformat()
            }

            events.append(event)

            print(
                f"[401] Client: {source_ip} | "
                f"Attempts: {count}/{THRESHOLD}"
            )

            # Generate one alert when threshold is crossed.
            if count >= THRESHOLD and source_ip not in alerted:

                alert = {
                    "alert_type": "BRUTEFORCE",
                    "severity": "HIGH",
                    "source_ip": source_ip,
                    "server_ip": server_ip,
                    "failed_attempts": count,
                    "threshold": THRESHOLD,
                    "window_seconds": WINDOW_SECONDS,
                    "timestamp": event["timestamp"],
                    "status": "DETECTED"
                }

                alerts.append(alert)
                alerted.add(source_ip)
                alert["delivery_status"] = "pending"
                save_report(output_file, events, alerts, packet_count)
                publish_alert(alert)

                print("\n" + "!" * 60)
                print("SENTINELOT SECURITY ALERT")
                print("!" * 60)

                print("Attack Type : BRUTEFORCE")
                print(f"Source IP   : {source_ip}")
                print(f"Attempts    : {count}")
                print("Severity    : HIGH")
                print("Status      : DETECTED")

                print("!" * 60 + "\n")

            # Allow a new alert if the previous burst expires.
            if count < THRESHOLD:
                alerted.discard(source_ip)

            save_report(
                output_file,
                events,
                alerts,
                packet_count
            )

    except KeyboardInterrupt:
        print("\nMonitoring stopped by user.")

    finally:

        if process is not None:

            process.terminate()

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

        save_report(
            output_file,
            events,
            alerts,
            packet_count
        )

        print("\nFINAL LIVE DETECTION SUMMARY")
        print(f"401 responses : {packet_count}")
        print(f"Alerts        : {len(alerts)}")
        print(f"Report        : {output_file}")


# -------------------------------------------------
# MAIN
# -------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SentinelOT Live BruteForce Detector"
    )

    parser.add_argument(
        "--interface",
        required=True,
        help="TShark Wi-Fi interface number"
    )

    parser.add_argument(
        "--client-ip",
        default="192.168.29.60",
        help="Authorized laboratory client IP"
    )

    parser.add_argument(
        "--tshark",
        type=Path,
        default=DEFAULT_TSHARK
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    args = parser.parse_args()

    try:
        monitor(
            interface=args.interface,
            client_ip=args.client_ip,
            tshark=args.tshark,
            output_file=args.output
        )

    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
