"""Software stand-in for an ESP32 (no hardware needed).
python collector/simulate_esp32.py --device esp32_01 --interval 5      # normal
python collector/simulate_esp32.py --device esp32_01 --interval 0.5    # anomaly demo"""
import argparse, json, random, time
import paho.mqtt.client as mqtt

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="esp32_01")
ap.add_argument("--interval", type=float, default=5.0)
ap.add_argument("--host", default="localhost")
a = ap.parse_args()
c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
c.connect(a.host, 1883)
c.loop_start()
seq = 0
while True:
    msg = {"device_id": a.device, "temperature": round(28 + random.uniform(-1, 1), 1),
           "humidity": round(60 + random.uniform(-3, 3), 1), "seq": seq}
    c.publish(f"lab/{a.device}/telemetry", json.dumps(msg))
    seq += 1
    time.sleep(a.interval * random.uniform(0.95, 1.05))
