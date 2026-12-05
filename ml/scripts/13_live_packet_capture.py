
"""
SentinelOT - Live Packet Capture Module
Uses Wireshark TShark to capture live network traffic.

Output:
    lab/captures/live/*.pcapng
    lab/captures/live/*_protocols.txt
    lab/captures/live/*_metadata.json
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CAPTURE_DIR = PROJECT_ROOT / "lab" / "captures" / "live"

DEFAULT_TSHARK = Path(
    r"C:\Program Files\Wireshark\tshark.exe"
)


# ---------------------------------------------------------
# FIND TSHARK
# ---------------------------------------------------------

def find_tshark(custom_path=None):

    if custom_path:
        path = Path(custom_path)
        if path.is_file():
            return str(path)
        raise FileNotFoundError(
            f"TShark not found: {custom_path}"
        )

    discovered = shutil.which("tshark")

    if discovered:
        return discovered

    if DEFAULT_TSHARK.is_file():
        return str(DEFAULT_TSHARK)

    raise FileNotFoundError(
        "TShark not found. Install Wireshark or "
        "provide its executable path."
    )


# ---------------------------------------------------------
# LIST AVAILABLE NETWORK INTERFACES
# ---------------------------------------------------------

def list_interfaces(tshark):

    result = subprocess.run(
        [tshark, "-D"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr or "Unable to list interfaces."
        )

    return result.stdout.splitlines()


# ---------------------------------------------------------
# AUTOMATIC WI-FI INTERFACE DETECTION
# ---------------------------------------------------------

def detect_wifi_interface(tshark):

    interfaces = list_interfaces(tshark)

    print("\nAvailable network interfaces:")

    for line in interfaces:
        print(" ", line)

    for line in interfaces:

        match = re.match(r"^\s*(\d+)\.", line)

        if not match:
            continue

        if re.search(
            r"\((?:Wi-Fi|WiFi)\)\s*$",
            line,
            re.IGNORECASE
        ):
            interface_id = match.group(1)

            print(
                f"\nSelected Wi-Fi interface: {interface_id}"
            )

            return interface_id

    raise RuntimeError(
        "Wi-Fi interface was not detected. "
        "Use --interface to specify an interface."
    )


# ---------------------------------------------------------
# START LIVE CAPTURE
# ---------------------------------------------------------

def capture_packets(
    tshark,
    interface,
    duration,
    output_file
):

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    command = [
        tshark,
        "-i", str(interface),
        "-a", f"duration:{duration}",
        "-w", str(output_file)
    ]

    print("\n" + "=" * 60)
    print("SENTINEL OT - LIVE PACKET CAPTURE")
    print("=" * 60)

    print(f"Interface : {interface}")
    print(f"Duration  : {duration} seconds")
    print(f"Output    : {output_file}")

    print("\nStarting capture...\n")

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=duration + 60
        )

        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print(result.stderr)

        if result.returncode != 0:
            raise RuntimeError(
                "TShark capture failed. "
                "Check permissions and interface selection."
            )

        if not output_file.exists():
            raise RuntimeError(
                "Capture file was not created."
            )

        if output_file.stat().st_size == 0:
            raise RuntimeError(
                "Capture file is empty."
            )

        print("\nCapture completed successfully.")

        return output_file.stat().st_size

    except subprocess.TimeoutExpired as exc:

        raise RuntimeError(
            "Capture timed out. Check TShark status."
        ) from exc


# ---------------------------------------------------------
# GENERATE PROTOCOL HIERARCHY
# ---------------------------------------------------------

def generate_protocol_statistics(
    tshark,
    capture_file
):

    print("\nGenerating protocol statistics...")

    command = [
        tshark,
        "-r", str(capture_file),
        "-q",
        "-z", "io,phs"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr or
            "Protocol statistics generation failed."
        )

    report = result.stdout

    report_file = capture_file.with_name(
        capture_file.stem + "_protocols.txt"
    )

    report_file.write_text(
        report,
        encoding="utf-8"
    )

    print("\nPROTOCOL HIERARCHY")
    print("=" * 60)
    print(report)

    return report_file


# ---------------------------------------------------------
# SAVE CAPTURE METADATA
# ---------------------------------------------------------

def save_metadata(
    capture_file,
    interface,
    duration,
    file_size,
    report_file
):

    metadata = {
        "project": "SentinelOT",
        "capture_type": "live",
        "interface": interface,
        "duration_seconds": duration,
        "capture_timestamp": datetime.now().astimezone().isoformat(),
        "capture_file": str(capture_file),
        "capture_size_bytes": file_size,
        "protocol_report": str(report_file),
        "status": "completed"
    }

    metadata_file = capture_file.with_name(
        capture_file.stem + "_metadata.json"
    )

    metadata_file.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    return metadata_file


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="SentinelOT live packet capture"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Capture duration in seconds (default: 30)"
    )

    parser.add_argument(
        "--interface",
        type=str,
        default=None,
        help="Network interface ID or device name"
    )

    parser.add_argument(
        "--tshark",
        type=str,
        default=None,
        help="Custom TShark executable path"
    )

    args = parser.parse_args()

    if args.duration < 1 or args.duration > 3600:
        parser.error(
            "Duration must be between 1 and 3600 seconds."
        )

    try:

        tshark = find_tshark(args.tshark)

        print("TShark:", tshark)

        if args.interface:
            interface = args.interface
        else:
            interface = detect_wifi_interface(tshark)

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        capture_file = CAPTURE_DIR / (
            f"sentinelot_live_{timestamp}.pcapng"
        )

        file_size = capture_packets(
            tshark,
            interface,
            args.duration,
            capture_file
        )

        report_file = generate_protocol_statistics(
            tshark,
            capture_file
        )

        metadata_file = save_metadata(
            capture_file,
            interface,
            args.duration,
            file_size,
            report_file
        )

        print("\n" + "=" * 60)
        print("SENTINEL OT CAPTURE COMPLETED")
        print("=" * 60)

        print("PCAPNG :", capture_file)
        print("REPORT :", report_file)
        print("METADATA:", metadata_file)
        print("SIZE   :", file_size, "bytes")

        print("\nNext step: Packet feature extraction.")

    except (FileNotFoundError, RuntimeError,
            subprocess.SubprocessError, OSError) as error:

        print("\nERROR:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
