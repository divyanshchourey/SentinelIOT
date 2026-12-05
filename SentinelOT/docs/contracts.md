# Contracts
Topic: `lab/<device_id>/telemetry`, JSON `{"device_id","temperature","humidity","seq"}`
POST /events (x-api-key): event_id, ts, device_id, source_type, model_name, predicted_class, score, severity, explanation
POST /telemetry (x-api-key): device_id, msg_rate, bytes_rate
PATCH /alerts/{id}: status (open|acknowledged|resolved), note
WS /ws/alerts messages: {type: alert|alert_update|device, data}
