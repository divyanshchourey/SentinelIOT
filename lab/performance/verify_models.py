import json
import joblib
import xgboost as xgb
from pathlib import Path

root = Path("ml/artifacts")
models = root / "models"

schema = json.loads(
    (root / "candidate_feature_schema.json").read_text()
)

features = schema["candidate_features"]

booster = xgb.Booster()
booster.load_model(str(models / "sentinelot_xgboost.json"))

bundle = joblib.load(
    models / "sentinelot_isolation_forest_bundle.joblib"
)

isolation = bundle["model"]

print("XGBoost features:", booster.num_features())
print("Isolation Forest features:", isolation.n_features_in_)
print("Schema features:", len(features))
print("XGBoost feature order:", booster.feature_names == features)
print("Isolation feature order:", list(isolation.feature_names_in_) == features)
print("Boosting rounds:", booster.num_boosted_rounds())
print("Isolation threshold:", bundle["anomaly_threshold"])

assert booster.num_features() == 38
assert isolation.n_features_in_ == 38
assert booster.feature_names == features
assert list(isolation.feature_names_in_) == features

print("\nMODEL VERIFICATION SUCCESSFUL")
