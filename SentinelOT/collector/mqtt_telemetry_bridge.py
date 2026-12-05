"""Live MQTT telemetry bridge for ESP32/DHT11 and lab MQTT sensors.

Subscribes to Mosquitto topics (sentinelot/+/+/telemetry and lab/+/telemetry),
computes sliding-window message/byte rates, and forwards live sensor fields
(temperature_c, humidity_percent, message_count, test_mode, topic) to the
SentinelOT backend /telemetry endpoint so the Devices tab updates in real time.
"""

from collections import defaultdict, deque
import json
import os
from pathlib import Path
import threading
import time

from dotenv import load_dotenv
import paho.mqtt.client as mqtt
import requests

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
if ENV_PATH.is_file():
    load_dotenv(ENV_PATH, override=False)

MQTT_HOST = os.getenv("MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
INGEST_KEY = os.getenv("INGEST_KEY", "change-me")
RATE_WINDOW_SECONDS = float(os.getenv("MQTT_RATE_WINDOW", "15"))

_lock = threading.Lock()
_windows: dict[str, deque[tuple[float, int]]] = defaultdict(deque)


def _compute_rates(device_id: str, payload_size: int) -> tuple[float, float]:
    now = time.time()
    cutoff = now - RATE_WINDOW_SECONDS
    with _lock:
        q = _windows[device_id]
        q.append((now, payload_size))
        while q and q[0][0] < cutoff:
            q.popleft()
        span = max(RATE_WINDOW_SECONDS, (q[-1][0] - q[0][0]) if len(q) > 1 else RATE_WINDOW_SECONDS)
        msg_rate = len(q) / span
        bytes_rate = sum(size for _, size in q) / span
    return round(msg_rate, 3), round(bytes_rate, 2)


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[mqtt-bridge] connected to {MQTT_HOST}:{MQTT_PORT} (rc={reason_code})", flush=True)
    client.subscribe("sentinelot/+/+/telemetry")
    client.subscribe("lab/+/telemetry")


def on_message(client, userdata, msg):
    raw = msg.payload.decode("utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        print(f"[mqtt-bridge] ignoring non-JSON payload on {msg.topic}: {raw}", flush=True)
        return

    if not isinstance(data, dict):
        return

    topic_parts = msg.topic.split("/")
    fallback_id = topic_parts[2] if len(topic_parts) >= 4 else (topic_parts[1] if len(topic_parts) >= 2 else "unknown")
    device_id = str(data.get("device_id") or fallback_id)

    msg_rate, bytes_rate = _compute_rates(device_id, len(msg.payload))

    temp = data.get("temperature_c", data.get("temperature"))
    hum = data.get("humidity_percent", data.get("humidity"))
    msg_count = data.get("message_count", data.get("seq"))
    test_mode = data.get("test_mode")

    body = {
        "device_id": device_id,
        "msg_rate": msg_rate,
        "bytes_rate": bytes_rate,
        "topic": msg.topic,
    }
    if temp is not None:
        body["temperature_c"] = float(temp)
    if hum is not None:
        body["humidity_percent"] = float(hum)
    if msg_count is not None:
        body["message_count"] = int(msg_count)
    if test_mode is not None:
        body["test_mode"] = bool(test_mode)

    try:
        resp = requests.post(
            f"{API_URL}/telemetry",
            headers={"x-api-key": INGEST_KEY},
            json=body,
            timeout=5,
        )
        resp.raise_for_status()
        print(
            f"[mqtt-bridge] {device_id} | T={body.get('temperature_c')}C H={body.get('humidity_percent')}% "
            f"count={body.get('message_count')} -> {resp.status_code}",
            flush=True,
        )
    except requests.RequestException as exc:
        print(f"[mqtt-bridge] failed to post telemetry for {device_id}: {exc}", flush=True)


def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
    print(f"[mqtt-bridge] listening on {MQTT_HOST}:{MQTT_PORT} -> {API_URL}/telemetry", flush=True)
    client.loop_forever()


if __name__ == "__main__":
    main()
