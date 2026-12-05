"""Benchmark path: XGBoost vs logistic-regression baseline + SHAP.
python ai/train_benchmark.py --csv ai/data/ciciot_sample.csv     (needs a 'label' column)
python ai/train_benchmark.py --demo                              (synthetic data, to test the pipeline)
Benchmark results are NOT live-traffic results."""
import argparse, json, time
import numpy as np, pandas as pd, xgboost as xgb, shap
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--csv")
ap.add_argument("--demo", action="store_true")
ap.add_argument("--push", action="store_true", help="send results to the dashboard Model Lab")
a = ap.parse_args()

if a.demo:
    rng = np.random.default_rng(0)
    parts = []
    for lab, (mu, sd) in {"Benign": (1, 1), "DDoS": (6, 2), "Recon": (3, 1.5)}.items():
        d = pd.DataFrame(rng.normal(mu, sd, (1500, 6)), columns=[f"f{i}" for i in range(6)])
        d["label"] = lab
        parts.append(d)
    df = pd.concat(parts)
else:
    df = pd.read_csv(a.csv).dropna()
    # Group CICIoT2023's 34 attack types into ~8 families before this step (see README).

le = LabelEncoder()
y = le.fit_transform(df["label"])
X = df.drop(columns=["label"])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(Xtr, ytr)
print("baseline macro F1:", round(f1_score(yte, base.predict(Xte), average="macro"), 4))

model = xgb.XGBClassifier(tree_method="hist", n_estimators=300, max_depth=8, learning_rate=0.1).fit(Xtr, ytr)
t0 = time.time()
pred = model.predict(Xte)
ms = (time.time() - t0) / len(Xte) * 1000
print("XGBoost macro F1:", round(f1_score(yte, pred, average="macro"), 4), f"| {ms:.4f} ms/record")
print(classification_report(yte, pred, target_names=le.classes_))
print(confusion_matrix(yte, pred))

model.save_model("ai/artifacts/xgboost_model.json")
json.dump({"features": list(X.columns), "classes": list(le.classes_)}, open("ai/artifacts/feature_config.json", "w"))
sv = shap.TreeExplainer(model).shap_values(Xte.iloc[:200])
sv = np.array(sv)
imp = np.abs(sv).mean(axis=tuple(i for i in range(sv.ndim) if sv.shape[i] != len(X.columns) or i == 0)) \
    if sv.ndim == 3 and sv.shape[-1] == len(X.columns) else np.abs(sv).reshape(-1, len(X.columns)).mean(axis=0)
top = sorted(zip(X.columns, imp), key=lambda t: -t[1])[:10]
print("Top SHAP features:", [(n, round(float(v), 4)) for n, v in top])

if a.push:
    import os, requests
    rep = classification_report(yte, pred, target_names=le.classes_, output_dict=True, zero_division=0)
    body = {"name": "xgboost_synthetic_demo" if a.demo else "xgboost_ciciot2023",
            "dataset": "synthetic demo data (pipeline test only)" if a.demo else a.csv,
            "macro_f1": float(f1_score(yte, pred, average="macro")),
            "baseline_f1": float(f1_score(yte, base.predict(Xte), average="macro")),
            "ms_per_record": float(ms),
            "metrics": {"classes": list(le.classes_),
                        "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in le.classes_},
                        "confusion": confusion_matrix(yte, pred).tolist(),
                        "top_shap": [[n, float(v)] for n, v in top]}}
    r = requests.post(os.getenv("API_URL", "http://localhost:8000") + "/benchmarks",
                      headers={"x-api-key": os.getenv("INGEST_KEY", "change-me")}, json=body, timeout=10)
    print("pushed to dashboard:", r.status_code)
