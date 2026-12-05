import json
import joblib
import xgboost as xgb
from pathlib import Path

root = Path("ml/artifacts/models")

print("=" * 60)
print("SENTINELOT MODEL CONFIGURATION ANALYSIS")
print("=" * 60)

bundle = joblib.load(
    root / "sentinelot_isolation_forest_bundle.joblib"
)

model = bundle["model"]

print("\nISOLATION FOREST")
print("-" * 40)

params = model.get_params()

for key in [
    "n_estimators",
    "max_samples",
    "max_features",
    "contamination",
    "bootstrap",
    "n_jobs",
    "random_state"
]:
    print(f"{key}: {params.get(key)}")

print("Actual estimators:", len(model.estimators_))
print("Feature count:", model.n_features_in_)
print("Threshold:", bundle["anomaly_threshold"])

print("\nXGBOOST")
print("-" * 40)

booster = xgb.Booster()
booster.load_model(
    str(root / "sentinelot_xgboost.json")
)

print("Total boosting rounds:", booster.num_boosted_rounds())
print("Best iteration:", booster.attr("best_iteration"))
print("Feature count:", booster.num_features())

print("\nMODEL CONFIGURATION INSPECTION COMPLETE")
