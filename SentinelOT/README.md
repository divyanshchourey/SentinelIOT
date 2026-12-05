# SentinelOT — Integrated Two-Laptop Lab

This package preserves the dashboard and backend supplied in the original `sentinelot.zip` and extends them with a separately stored, independently detected BruteForce alert stream.

## Architecture

- Frontend: React 18 + TypeScript + Vite (`frontend/`)
- Backend: FastAPI + SQLAlchemy (`backend/`)
- Database: PostgreSQL 16 (`docker-compose.yml`)
- Existing OT telemetry: MQTT/Mosquitto collector and device simulator
- Existing AI/model lab: offline benchmark workflow (kept separate from live detections)
- BruteForce: independent rule-based detector; events are ingested into PostgreSQL and broadcast over the existing WebSocket
- Live dashboard: existing Overview, Threats, Incidents, Devices, Model lab, Audit log, plus a BruteForce page

## Important data distinction

The independent BruteForce detector is based on observed HTTP 401 responses from the controlled lab authentication service. It is not a CICIoT2023 classifier and does not feed its results into XGBoost or Isolation Forest. CICIoT2023 model predictions and lab BruteForce alerts remain separate evidence sources.

## 1. Start database and backend (Laptop 2 / dashboard host)

Install Docker Desktop and ensure Docker Engine is running.

1. Copy `.env.example` to `.env`.
2. Replace `POSTGRES_PASSWORD`, `INGEST_KEY`, and `JWT_SECRET` with private random values.
3. Run:

```powershell
docker compose up -d --build
docker compose ps
```

Backend health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Interactive API documentation: http://127.0.0.1:8000/docs

Database tables are created by SQLAlchemy on backend startup. Existing tables are retained. New table: `bruteforce_alerts`.

## 2. Start frontend

Install Node.js 20+ and npm.

```powershell
cd frontend
npm install
npm run build
npm run dev -- --host 0.0.0.0
```

Open http://localhost:5173 on the dashboard host. To open it from Laptop 1, use `http://<LAPTOP_2_IP>:5173` (same trusted private lab Wi-Fi). The backend CORS configuration currently permits localhost origins; for remote browser access, add the exact frontend origin to `allow_origins` in `backend/app/main.py` before use.

Development accounts (change before non-lab use):
- `admin` / `Admin@123`
- `analyst` / `Analyst@123`
- `viewer` / `Viewer@123`

## 3. Existing BruteForce detector hand-off

The detector on Laptop 2 writes `lab/reports/live_bruteforce_alerts.json`. Use the provided bridge script to submit those alert records to the API:

```powershell
python -m pip install -r collector/requirements.txt
$env:INGEST_KEY = "<same INGEST_KEY from .env>"
python collector/push_bruteforce_alerts.py --file lab/reports/live_bruteforce_alerts.json --destination-ip 192.168.29.134
```

The bridge sends each alert to `POST /events/bruteforce`. The API:
- validates the threshold, time window and severity;
- deduplicates by event ID;
- stores the event in `bruteforce_alerts`;
- creates/groups an incident in the existing `incidents` table;
- writes an audit entry;
- broadcasts `bruteforce_alert` over the existing `/ws` WebSocket.

The dashboard's BruteForce page reads `GET /bruteforce-alerts`; WebSocket updates trigger refreshes.

## 4. API contract

`POST /events/bruteforce` requires `x-api-key` and JSON:

```json
{
  "event_id": "unique-event-id",
  "ts": "2026-11-25T12:00:00Z",
  "source_ip": "192.168.29.60",
  "destination_ip": "192.168.29.134",
  "failed_attempts": 8,
  "threshold": 5,
  "window_seconds": 60,
  "severity": "high",
  "detector": "independent_bruteforce"
}
```

Authenticated dashboard endpoint: `GET /bruteforce-alerts?limit=100`.

## 5. Two-laptop lab roles

- Laptop 1: controlled traffic generator / test client.
- Laptop 2: Wireshark/TShark capture, authentication test server, live detector, backend, PostgreSQL and dashboard (unless you deliberately move the dashboard host).
- Both machines should use a private trusted network. Do not expose the test authentication service, API, database or development dashboard to the public internet.

## 6. Shut down

```powershell
docker compose down
```

This preserves database volume. `docker compose down -v` deletes the PostgreSQL volume and all stored lab data; use only when intentionally resetting the database.

## Notes / limitations

- The original app schema and UI are preserved; BruteForce alerts use a dedicated table to avoid misrepresenting IPs as registered IoT device IDs.
- Existing MQTT/telemetry and offline benchmark flows remain available.
- The BruteForce detector's HTTP 401 method applies only to the controlled HTTP lab service. It will not inspect encrypted HTTPS login bodies or arbitrary authentication protocols.
- This is a research/lab prototype, not a production SOC. Before production use, add migrations (Alembic), stronger account provisioning, secrets management, rate limiting, HTTPS, WebSocket authentication hardening, retention policies and automated integration tests.
