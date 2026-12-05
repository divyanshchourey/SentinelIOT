
from pathlib import Path
import json
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"

SCHEMA_PATH = ARTIFACT_DIR / "candidate_feature_schema.json"
XGB_PATH = MODEL_DIR / "sentinelot_xgboost.json"

print("=" * 65)
print("SENTINELOT - ML ARTIFACT VALIDATION")
print("=" * 65)

# Load feature schema
with SCHEMA_PATH.open("r", encoding="utf-8") as file:
    schema = json.load(file)

features = schema["candidate_features"]

print("\n[FEATURE SCHEMA]")
print("Total features:", len(features))

assert len(features) == 38, "Unexpected feature count"
assert len(features) == len(set(features)), "Duplicate features"

for index, feature in enumerate(features, start=1):
    print(f"{index:02d}. {feature}")

# Load trained XGBoost model
print("\n[XGBOOST MODEL]")

model = xgb.Booster()
model.load_model(str(XGB_PATH))
model.set_param({"device": "cpu"})

print("Model loaded successfully")
print("Model feature count:", model.num_features())

assert model.num_features() == len(features), (
    "Feature count mismatch"
)

model_features = model.feature_names

if model_features is None:
    print("WARNING: Model has no stored feature names.")
    print("Feature order requires external verification.")
elif model_features == features:
    print("PASS: Feature names and order match exactly.")
else:
    print("FAIL: Feature names or order do not match.")
    print("Model features:", model_features)
    raise ValueError("Feature schema mismatch")

# Check Isolation Forest artifacts
print("\n[ISOLATION FOREST ARTIFACTS]")

for filename in [
    "sentinelot_isolation_forest.joblib",
    "sentinelot_isolation_forest_bundle.joblib"
]:
    path = MODEL_DIR / filename

    print(
        filename,
        "FOUND" if path.is_file() else "MISSING"
    )

print("\n[XGBOOST CONFIGURATION]")

config = json.loads(model.save_config())
learner = config["learner"]

print("Model parameters:")
print(learner.get("learner_model_param", {}))

print("Objective:")
print(learner.get("objective", {}).get("name"))

print("Best iteration:", model.attr("best_iteration"))

print("\n" + "=" * 65)
print("ARTIFACT INSPECTION COMPLETE")
print("=" * 65)
