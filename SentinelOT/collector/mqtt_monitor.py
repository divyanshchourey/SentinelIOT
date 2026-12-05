"""Usage: python collector/mqtt_monitor.py record|detect
record -> append per-window features of normal behaviour to ai/data/baseline.csv
detect -> score each window with Isolation Forest and POST alerts to the backend"""
import sys, os, time, uuid, threading, datetime as dt
from collections import defaultdict
import requests, joblib, pandas as pd
import paho.mqtt.client as mqtt

sys.path.insert(0, os.path.dirname(__file__))
from features import window_features, COLS, WINDOW

BROKER = os.getenv("MQTT_HOST", "localhost")
API = os.getenv("API_URL", "http://localhost:8000")
KEY = os.getenv("INGEST_KEY", "change-me")
BASELINE = "ai/data/baseline.csv"
buf, known, lock = defaultdict(list), set(), threading.Lock()


def on_connect(c, u, f, rc, p=None):
    c.subscribe("lab/+/telemetry")


def on_message(c, u, m):
    dev = m.topic.split("/")[1]
    with lock:
        buf[dev].append((time.time(), len(m.payload)))
        known.add(dev)


def explain(f, art):
    out = {}
    for c in COLS:
        z = (f[c] - art["mean"][c]) / (art["std"][c] or 1e-6)
        out[c] = {"value": round(f[c], 3), "baseline_mean": round(art["mean"][c], 3), "z": round(z, 2)}
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1]["z"])))


def post(path, body):
    try:
        requests.post(f"{API}{path}", headers={"x-api-key": KEY}, json=body, timeout=3)
    except requests.RequestException as e:
        print("backend unreachable:", e)


def main(mode):
    cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    cl.on_connect, cl.on_message = on_connect, on_message
    cl.connect(BROKER, 1883)
    cl.loop_start()
    art = joblib.load("ai/artifacts/iforest_live.joblib") if mode == "detect" else None
    print(f"[{mode}] listening on lab/+/telemetry, window={WINDOW}s")
    while True:
        time.sleep(WINDOW)
        with lock:
            snap = {d: list(buf[d]) for d in known}
            buf.clear()
        for dev, items in snap.items():
            f = window_features(items)
            if mode == "record":
                if f["msg_rate"] == 0:
                    continue
                new = not os.path.exists(BASELINE)
                pd.DataFrame([{"device_id": dev, **f}]).to_csv(BASELINE, mode="a", header=new, index=False)
                print("recorded", dev, f)
                continue
            post("/telemetry", {"device_id": dev, "msg_rate": f["msg_rate"], "bytes_rate": f["bytes_rate"]})
            if f["msg_rate"] == 0:
                continue
            x = pd.DataFrame([f])[COLS]
            score = float(art["model"].decision_function(x)[0])
            if art["model"].predict(x)[0] == -1:
                sev = "high" if score < -0.15 else "medium"
                post("/events", {
                    "event_id": str(uuid.uuid4()),
                    "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "device_id": dev, "source_type": "mqtt_window",
                    "model_name": "isolation_forest_v1", "predicted_class": "anomaly",
                    "score": score, "severity": sev, "explanation": explain(f, art)})
                print("ALERT", dev, sev, round(score, 3))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "detect")
