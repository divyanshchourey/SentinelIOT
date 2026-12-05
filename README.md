# SentinelOT — IoT/OT Security Monitoring & Hybrid ML Lab

**SentinelOT** is a full-stack IoT/OT security monitoring, anomaly detection, and machine learning research platform. It combines live MQTT device telemetry monitoring (including real ESP32-S3 + DHT11 hardware), an independent rule-based HTTP BruteForce detector, an experimental hybrid CICIoT2023 ML pipeline (XGBoost + Isolation Forest + SHAP), and a real-time React/FastAPI/PostgreSQL security console.

---

## Architecture

| Layer | Stack & Role |
| :--- | :--- |
| **Frontend** | React 18 + TypeScript + Vite (`SentinelOT/frontend/`). Includes **Overview**, **Threats**, **Incidents**, **Devices**, **BruteForce**, **ML Monitoring**, **Model lab**, **Reports**, and admin-only **Audit log**, updated live via WebSocket (`/ws`). |
| **Backend** | FastAPI + SQLAlchemy + Psycopg (`SentinelOT/backend/app/main.py`). Provides JWT + Argon2id RBAC (`admin`, `analyst`, `viewer`), rate-limited login, `x-api-key` event ingestion, incident grouping, WebSocket broadcasts, and PDF/CSV report exports. |
| **Database** | PostgreSQL 16 (`SentinelOT/database/schema.sql`). Stores `users`, `alerts`, `incidents`, `notes`, `devices`, `audit_log`, `model_runs`, `bruteforce_alerts`, and `ml_predictions`. |
| **MQTT & Firmware** | Eclipse Mosquitto (`SentinelOT/infra/mosquitto.conf`), ESP32 Arduino sketch (`SentinelOT/firmware/esp32_mqtt/esp32_mqtt.ino`), software simulator (`SentinelOT/collector/simulate_esp32.py`), live anomaly collector (`mqtt_monitor.py`), and live sensor bridge (`mqtt_telemetry_bridge.py`). |
| **BruteForce Detector** | Independent TShark sliding-window HTTP `401` detector (`ml/scripts/15_live_bruteforce_detector_integrated.py`) + API bridge (`SentinelOT/collector/push_bruteforce_alerts.py`). Kept separate from CICIoT2023 ML classifiers. |
| **Hybrid ML Pipeline** | CICIoT2023 preprocessing, feature ablation, 8-class XGBoost + Benign-trained Isolation Forest + SHAP explainability (`ml/scripts/01_*` to `38_*`). Live ML predictions are advisory (`experimental=True`, `confirmed_attack=False`, `automatic_alert_allowed=False`). |

---

## Repository Structure

```text
SentinelOT_Full_Stack_Starter/
├── SentinelOT/                 # Full-stack web application, Docker stack, collectors & firmware
│   ├── ai/                     # Live MQTT Isolation Forest & offline benchmark scripts
│   ├── backend/                # FastAPI server, PDF/CSV report generators, requirements
│   ├── collector/              # MQTT monitor, ESP32 simulator, live telemetry & BruteForce bridges
│   ├── database/               # PostgreSQL schema documentation
│   ├── docs/                   # API & topic contracts
│   ├── firmware/               # ESP32 MQTT sketch
│   ├── frontend/               # React + TypeScript + Vite dashboard
│   ├── infra/                  # Mosquitto configuration
│   └── tests/                  # Collector feature unit tests
├── ml/                         # CICIoT2023 ML training, ablation, SHAP & live detection scripts
│   ├── artifacts/              # Feature schemas, label mappings, trained models
│   ├── reports/                # Training, diagnostics, ablation & SHAP evaluation reports
│   └── scripts/                # Numbered pipeline scripts (01_inspect_dataset .. 38_attack_demonstration)
└── lab/                        # Two-laptop lab auth server, benchmarks & API/RBAC integration tests
    ├── auth_test/              # Controlled HTTP 401 lab authentication target
    └── performance/            # Inference/parallelism benchmarks & API/RBAC test scripts
```

---

## Quick Start

### 1. Configure Environment
Copy `SentinelOT/.env.example` to `SentinelOT/.env` and set private values for `POSTGRES_USER`, `POSTGRES_PASSWORD`, `DATABASE_URL`, `INGEST_KEY`, and `JWT_SECRET` (`INGEST_KEY` and `JWT_SECRET` must be distinct and at least 32 bytes).

### 2. Start Database & Backend
**Option A — Docker Compose** (from `SentinelOT/`):
```powershell
docker compose up -d --build
```

**Option B — Local PostgreSQL + Python venv**:
```powershell
cd SentinelOT\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt argon2-cffi reportlab python-dotenv
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Health check: `http://127.0.0.1:8000/health`
- Interactive API docs: `http://127.0.0.1:8000/docs`

### 3. Start Frontend
```powershell
cd SentinelOT\frontend
npm install
npm run dev -- --host 0.0.0.0
```
Open `http://localhost:5173/` in your browser.

---

## Live Hardware Telemetry (ESP32-S3 + DHT11)
To stream live temperature, humidity, and message counts from an ESP32/DHT11 publishing JSON to `sentinelot/+/+/telemetry` on Mosquitto (`1883`):

```powershell
SentinelOT\backend\.venv\Scripts\python.exe SentinelOT\collector\mqtt_telemetry_bridge.py
```

The bridge computes sliding-window message/byte rates and forwards live readings to `POST /telemetry`, updating the **Devices** tab in real time over WebSocket.

---

## BruteForce & ML Pipelines

- **Push BruteForce alerts** from a lab report:
  ```powershell
  python SentinelOT\collector\push_bruteforce_alerts.py --file lab\reports\live_bruteforce_alerts.json
  ```
- **Run unit tests**:
  ```powershell
  cd SentinelOT
  python -m pytest tests\test_features.py -v
  ```

---

## Notes & Limitations
- This is a research and two-laptop lab prototype, not a production SOC.
- The BruteForce detector monitors unencrypted HTTP `401` responses on the controlled lab auth server (`lab/auth_test/auth_test_server.py`) and does not inspect HTTPS traffic.
- Hybrid ML predictions (`POST /events/ml`) are strictly advisory for analyst review and do not auto-create security incidents.

