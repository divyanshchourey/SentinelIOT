
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "ml" / "reference"
    / "CICIoT2023" / "pcap2csv"
)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

sys.path.insert(0, str(SOURCE))

import dpkt
import pandas
import numpy
import scipy
import scapy
import tqdm

from Feature_extraction import Feature_extraction

extractor = Feature_extraction()

print("=" * 55)
print("SENTINELOT ORIGINAL EXTRACTOR TEST")
print("=" * 55)

print("DPKT:", dpkt.__version__)
print("Pandas:", pandas.__version__)
print("NumPy:", numpy.__version__)
print("Scipy:", scipy.__version__)
print("Scapy:", scapy.__version__)

print("Original Feature_extraction class:", "SUCCESS")
print("Original method:", hasattr(extractor, "pcap_evaluation"))

print("Original columns:", len(extractor.columns))
print("Packet aggregation: 10 packets")

print("\nORIGINAL EXTRACTOR READY")
