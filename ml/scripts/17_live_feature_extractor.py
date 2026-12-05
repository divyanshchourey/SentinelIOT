
from pathlib import Path
import argparse
import subprocess
import csv
import time

# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TSHARK = Path(
    r"C:\Program Files\Wireshark\tshark.exe"
)

OUTPUT_DIR = PROJECT_ROOT / "lab" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "frame.number",
    "frame.time_epoch",
    "frame.len",
    "frame.protocols",
    "ip.src",
    "ip.dst",
    "ip.proto",
    "ip.hdr_len",
    "ip.ttl",
    "ip.len",
    "tcp.srcport",
    "tcp.dstport",
    "tcp.hdr_len",
    "tcp.len",
    "tcp.flags.fin",
    "tcp.flags.syn",
    "tcp.flags.reset",
    "tcp.flags.push",
    "tcp.flags.ack",
    "tcp.flags.ece",
    "tcp.flags.cwr",
    "udp.srcport",
    "udp.dstport",
    "udp.length",
    "http.response.code",
    "frame.cap_len",
    "eth.type"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--interface",
        required=True
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=30
    )

    parser.add_argument(
        "--client-ip",
        default=None
    )

    args = parser.parse_args()

    if not TSHARK.is_file():
        raise FileNotFoundError(
            f"TShark not found: {TSHARK}"
        )

    if args.duration <= 0:
        raise ValueError("Duration must be positive")

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    output_path = (
        OUTPUT_DIR / f"raw_packets_{timestamp}.csv"
    )

    command = [
        str(TSHARK),
        "-i", args.interface,
        "-a", f"duration:{args.duration}",
        "-n",
        "-l",
        "-T", "fields",
        "-E", "separator=,",
        "-E", "quote=d",
        "-E", "occurrence=f"
    ]

    if args.client_ip:
        command.extend([
            "-f", f"host {args.client_ip}"
        ])

    for field in FIELDS:
        command.extend(["-e", field])

    print("=" * 65)
    print("SENTINELOT - LIVE NETWORK FEATURE COLLECTOR")
    print("=" * 65)

    print("Interface :", args.interface)
    print("Duration  :", args.duration, "seconds")
    print("Client IP :", args.client_ip or "All")
    print("Fields    :", len(FIELDS))
    print("Output    :", output_path)

    print("\nStarting packet collection...\n")

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1
    )

    packet_count = 0

    try:

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)
            writer.writerow(FIELDS)

            for row in csv.reader(process.stdout):

                if len(row) != len(FIELDS):
                    continue

                writer.writerow(row)

                packet_count += 1

                if packet_count % 100 == 0:
                    print(
                        f"[CAPTURE] {packet_count} packets"
                    )

    except KeyboardInterrupt:

        print("\nCapture stopped by user.")

    finally:

        if process.poll() is None:
            process.terminate()

        return_code = process.wait()

    print("\n" + "=" * 65)
    print("CAPTURE SUMMARY")
    print("=" * 65)

    print("Packets captured :", packet_count)
    print("Raw fields       :", len(FIELDS))
    print("Exit code        :", return_code)
    print("CSV saved at     :", output_path)

    if packet_count == 0:
        print("WARNING: No packets captured.")

    elif return_code != 0:
        print("WARNING: Capture ended with a nonzero exit code.")

    else:
        print("RAW FEATURE COLLECTION COMPLETE")


if __name__ == "__main__":
    main()
