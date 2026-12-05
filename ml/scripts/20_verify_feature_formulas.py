
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq

# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    ROOT / "ml" / "dataset" / "processed"
    / "model_ready" / "isolation_forest"
    / "benign_train.parquet"
)

REPORT_DIR = (
    ROOT / "ml" / "reports" / "live_validation"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MAX_ROWS = 100_000

print("=" * 65)
print("SENTINELOT - FEATURE FORMULA VERIFICATION")
print("=" * 65)

# =====================================================
# LOAD TRAINING SAMPLE
# =====================================================

columns = [
    "Rate",
    "IAT",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "ack_flag_number",
    "fin_count",
    "syn_count",
    "rst_count",
    "ack_count",
    "Tot sum",
    "Tot size",
    "AVG",
    "Std",
    "Variance",
    "Min",
    "Max",
    "IPv",
    "LLC"
]

parquet = pq.ParquetFile(TRAIN_PATH)

batch = next(
    parquet.iter_batches(
        batch_size=MAX_ROWS,
        columns=columns
    )
)

df = batch.to_pandas()

print("Training rows:", len(df))

results = {}

# =====================================================
# COMPARE FEATURE RELATIONSHIPS
# =====================================================

def compare(name, actual, expected):

    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)

    valid = (
        np.isfinite(actual)
        & np.isfinite(expected)
    )

    actual = actual[valid]
    expected = expected[valid]

    if len(actual) == 0:
        print(name, ": No valid records")
        return

    matched = np.isclose(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-7
    )

    percentage = float(
        np.mean(matched) * 100
    )

    results[name] = {
        "rows": int(len(actual)),
        "match_percentage": percentage,
        "mean_absolute_error": float(
            np.mean(np.abs(actual - expected))
        )
    }

    print(f"{name}: {percentage:.4f}% match")


# =====================================================
# TEST 1: TCP FLAG RELATIONSHIPS
# =====================================================

print("\n[TEST 1 - TCP FLAGS]")

for flag in ["fin", "syn", "rst", "ack"]:

    count = df[f"{flag}_count"]

    # Exclude zero counts to avoid inflated matches.
    mask = count > 0

    compare(
        f"{flag}_flag_number = {flag}_count / 10",
        df.loc[mask, f"{flag}_flag_number"],
        count[mask] / 10
    )

# =====================================================
# TEST 2: PACKET SIZE RELATIONSHIPS
# =====================================================

print("\n[TEST 2 - PACKET SIZE]")

compare(
    "Tot size = AVG",
    df["Tot size"],
    df["AVG"]
)

compare(
    "Tot sum = AVG * 10",
    df["Tot sum"],
    df["AVG"] * 10
)

# =====================================================
# TEST 3: VARIANCE
# =====================================================

print("\n[TEST 3 - VARIANCE]")

mask = df["Std"] > 0

compare(
    "Variance = Std squared",
    df.loc[mask, "Variance"],
    df.loc[mask, "Std"] ** 2
)

# =====================================================
# TEST 4: RATE AND IAT
# =====================================================

print("\n[TEST 4 - RATE AND IAT]")

mask = df["IAT"] > 0

compare(
    "Rate = 1 / IAT",
    df.loc[mask, "Rate"],
    1 / df.loc[mask, "IAT"]
)

product = (
    df.loc[mask, "Rate"]
    * df.loc[mask, "IAT"]
)

print("\nRate multiplied by IAT:")
print(product.describe().to_string())

# =====================================================
# TEST 5: PROTOCOL INDICATORS
# =====================================================

print("\n[TEST 5 - PROTOCOL INDICATORS]")

compare(
    "LLC = IPv",
    df["LLC"],
    df["IPv"]
)

# =====================================================
# SAVE REPORT
# =====================================================

output = (
    REPORT_DIR
    / "feature_formula_verification.json"
)

with output.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 65)
print("FORMULA VERIFICATION COMPLETE")
print("Report:", output)
print("=" * 65)

print("\nNOTE:")
print("These tests identify numerical relationships.")
print("They do not establish the complete original")
print("packet extraction methodology.")
