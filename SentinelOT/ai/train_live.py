"""Train Isolation Forest on recorded normal behaviour. Run from project root."""
import sys, pandas as pd, joblib
from sklearn.ensemble import IsolationForest
sys.path.insert(0, "collector")
from features import COLS

df = pd.read_csv("ai/data/baseline.csv")
df = df[df.msg_rate > 0]
print(f"training on {len(df)} baseline windows")
if len(df) < 60:
    print("WARNING: fewer than ~60 windows (5 min). Record longer for a stable baseline.")
model = IsolationForest(n_estimators=200, contamination=0.01, random_state=42).fit(df[COLS])
joblib.dump({"model": model, "mean": df[COLS].mean().to_dict(), "std": df[COLS].std().to_dict()},
            "ai/artifacts/iforest_live.joblib")
print("saved ai/artifacts/iforest_live.joblib")
