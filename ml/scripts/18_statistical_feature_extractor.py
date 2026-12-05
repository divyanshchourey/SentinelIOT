
from pathlib import Path
import json
import argparse

import numpy as np
import pandas as pd

# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "lab" / "features"

SCHEMA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "artifacts"
    / "candidate_feature_schema.json"
)

WINDOW_SECONDS = 5

FLAGS = {
    "fin": "tcp.flags.fin",
    "syn": "tcp.flags.syn",
    "rst": "tcp.flags.reset",
    "psh": "tcp.flags.push",
    "ack": "tcp.flags.ack",
    "ece": "tcp.flags.ece",
    "cwr": "tcp.flags.cwr"
}

PROTOCOLS = {
    "HTTP": {"http", "http2"},
    "HTTPS": {"tls", "ssl"},
    "DNS": {"dns"},
    "Telnet": {"telnet"},
    "SMTP": {"smtp"},
    "SSH": {"ssh"},
    "IRC": {"irc"},
    "TCP": {"tcp"},
    "UDP": {"udp"},
    "DHCP": {"dhcp", "bootp"},
    "ARP": {"arp"},
    "ICMP": {"icmp"},
    "IGMP": {"igmp"},
    "IPv": {"ip"},
    "LLC": {"llc"}
}

# =========================================================
# LOAD FEATURE SCHEMA
# =========================================================

with SCHEMA_PATH.open("r", encoding="utf-8") as f:
    schema = json.load(f)

FEATURES = schema["candidate_features"]

if len(FEATURES) != 38:
    raise ValueError("Expected exactly 38 features")

# =========================================================
# INPUT FILE
# =========================================================

parser = argparse.ArgumentParser()

parser.add_argument("--input", type=Path)

args = parser.parse_args()

if args.input:
    input_file = args.input
else:
    files = list(FEATURE_DIR.glob("raw_packets_*.csv"))

    if not files:
        raise FileNotFoundError("No raw packet CSV found")

    input_file = max(
        files,
        key=lambda p: p.stat().st_mtime
    )

print("=" * 65)
print("SENTINELOT - STATISTICAL FEATURE EXTRACTION")
print("=" * 65)

print("Input:", input_file)

df = pd.read_csv(input_file, dtype=str)

print("Raw packets:", len(df))
print("Raw fields :", len(df.columns))

# =========================================================
# VALIDATE REQUIRED COLUMNS
# =========================================================

required = [
    "frame.time_epoch",
    "frame.len",
    "frame.protocols",
    "ip.src",
    "ip.dst",
    "ip.proto",
    "ip.hdr_len",
    "ip.ttl",
    "tcp.hdr_len",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport"
] + list(FLAGS.values())

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(
        f"Missing raw fields: {sorted(missing)}"
    )

# =========================================================
# CLEAN PACKET DATA
# =========================================================

numeric_columns = [
    "frame.time_epoch",
    "frame.len",
    "ip.proto",
    "ip.hdr_len",
    "ip.ttl",
    "tcp.hdr_len",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

original_count = len(df)

# Initial prototype supports IPv4 flows.
df = df.dropna(subset=[
    "frame.time_epoch",
    "frame.len",
    "ip.src",
    "ip.dst",
    "ip.proto",
    "ip.ttl",
    "ip.hdr_len",
    "frame.protocols"
]).copy()

df = df[
    np.isfinite(df["frame.time_epoch"])
    & np.isfinite(df["frame.len"])
    & (df["frame.len"] > 0)
].copy()

if df.empty:
    raise ValueError("No usable IPv4 packets")

print("Usable packets :", len(df))
print("Skipped packets:", original_count - len(df))

# =========================================================
# TCP FLAG NORMALIZATION
# =========================================================

for name, field in FLAGS.items():

    values = (
        df[field]
        .fillna("0")
        .str.strip()
        .str.lower()
    )

    allowed = {
        "0", "1", "false", "true",
        "0x0000", "0x0001"
    }

    if not values.isin(allowed).all():
        raise ValueError(
            f"Unexpected TCP flag format: {field}"
        )

    df[name + "_flag"] = values.isin(
        {"1", "true", "0x0001"}
    ).astype(int)

# =========================================================
# CREATE BIDIRECTIONAL FLOW IDENTIFIERS
# =========================================================

def flow_key(row):

    protocol = int(row["ip.proto"])

    if protocol == 6:
        src_port = row["tcp.srcport"]
        dst_port = row["tcp.dstport"]

    elif protocol == 17:
        src_port = row["udp.srcport"]
        dst_port = row["udp.dstport"]

    else:
        src_port = 0
        dst_port = 0

    if pd.isna(src_port) or pd.isna(dst_port):
        return None

    endpoint_a = (
        str(row["ip.src"]),
        int(src_port)
    )

    endpoint_b = (
        str(row["ip.dst"]),
        int(dst_port)
    )

    first, second = sorted([
        endpoint_a,
        endpoint_b
    ])

    return (
        f"{first[0]}:{first[1]}|"
        f"{second[0]}:{second[1]}|"
        f"{protocol}"
    )


df["flow_id"] = df.apply(flow_key, axis=1)

df = df.dropna(subset=["flow_id"]).copy()

if df.empty:
    raise ValueError("No complete flow identifiers")

df = df.sort_values("frame.time_epoch")

df["window_id"] = (
    df["frame.time_epoch"] // WINDOW_SECONDS
).astype("int64")

# =========================================================
# STATISTICAL FEATURE EXTRACTION
# =========================================================

def extract_features(group):

    group = group.sort_values("frame.time_epoch")

    lengths = group["frame.len"].to_numpy(
        dtype=float
    )

    timestamps = group[
        "frame.time_epoch"
    ].to_numpy(dtype=float)

    packet_count = len(group)

    protocol = int(group["ip.proto"].iloc[0])

    # Provisional combined network/transport header size.
    transport_headers = np.zeros(packet_count)

    if protocol == 6:
        if group["tcp.hdr_len"].isna().any():
            return None

        transport_headers = group[
            "tcp.hdr_len"
        ].to_numpy(dtype=float)

    elif protocol == 17:
        transport_headers[:] = 8

    headers = (
        group["ip.hdr_len"].to_numpy(dtype=float)
        + transport_headers
    )

    protocol_tokens = set()

    for value in group["frame.protocols"]:
        protocol_tokens.update(
            str(value).lower().split(":")
        )

    result = {
        "Header_Length": float(np.mean(headers)),
        "Protocol Type": protocol,
        "Time_To_Live": float(
            group["ip.ttl"].mean()
        ),
        "Rate": packet_count / WINDOW_SECONDS
    }

    # Flag presence
    for flag in FLAGS:
        result[f"{flag}_flag_number"] = int(
            group[f"{flag}_flag"].max()
        )

    # Flag counts
    for flag in ["ack", "syn", "fin", "rst"]:
        result[f"{flag}_count"] = int(
            group[f"{flag}_flag"].sum()
        )

    # Protocol indicators
    for name, tokens in PROTOCOLS.items():
        result[name] = int(
            bool(tokens & protocol_tokens)
        )

    # Packet size statistics
    result["Tot sum"] = float(np.sum(lengths))
    result["Min"] = float(np.min(lengths))
    result["Max"] = float(np.max(lengths))
    result["AVG"] = float(np.mean(lengths))
    result["Std"] = float(np.std(lengths))
    result["Tot size"] = float(np.sum(lengths))
    result["Variance"] = float(np.var(lengths))

    # Mean inter-arrival time in seconds
    result["IAT"] = float(
        np.mean(np.diff(timestamps))
    )

    return result


# =========================================================
# PROCESS FLOW WINDOWS
# =========================================================

records = []
metadata = []

skipped_windows = 0

groups = df.groupby(
    ["flow_id", "window_id"],
    sort=False
)

for (flow_id, window_id), group in groups:

    # At least two packets are required for IAT.
    if len(group) < 2:
        skipped_windows += 1
        continue

    features = extract_features(group)

    if features is None:
        skipped_windows += 1
        continue

    if set(features) != set(FEATURES):
        raise ValueError("Feature schema mismatch")

    records.append(features)

    metadata.append({
        "flow_id": flow_id,
        "window_start": int(
            window_id * WINDOW_SECONDS
        ),
        "packet_count": len(group),
        "compatibility_verified": False
    })

if not records:
    raise ValueError(
        "No usable flow windows generated"
    )

# =========================================================
# VALIDATE OUTPUT
# =========================================================

feature_df = pd.DataFrame(
    records,
    columns=FEATURES
)

metadata_df = pd.DataFrame(metadata)

assert list(feature_df.columns) == FEATURES
assert feature_df.shape[1] == 38

if not np.isfinite(
    feature_df.to_numpy(dtype=float)
).all():
    raise ValueError(
        "Non-finite feature values detected"
    )

# =========================================================
# SAVE OUTPUT
# =========================================================

output_file = FEATURE_DIR / (
    f"experimental_features_{input_file.stem}.csv"
)

metadata_file = FEATURE_DIR / (
    f"flow_metadata_{input_file.stem}.csv"
)

feature_df.to_csv(output_file, index=False)
metadata_df.to_csv(metadata_file, index=False)

print("\n" + "=" * 65)
print("FEATURE EXTRACTION SUMMARY")
print("=" * 65)

print("Generated rows :", len(feature_df))
print("Feature count  :", feature_df.shape[1])
print("Skipped windows:", skipped_windows)
print("Missing values :", feature_df.isna().sum().sum())

print("\nFeature sample:")
print(feature_df.head(5).to_string(index=False))

print("\nFeature CSV :", output_file)
print("Metadata CSV:", metadata_file)

print("\nPASS: Column order verified")
print("PASS: All feature values finite")
print("PASS: 38 candidate features generated")

print("\nWARNING: Experimental feature definitions.")
print("Training compatibility is NOT verified.")
print("Do not use for automatic ML alerts yet.")
