-- SentinelOT BruteForce extension schema (PostgreSQL 16)
-- The backend's SQLAlchemy metadata creates all application tables at startup.
-- This file documents the new dedicated table and its relationship to incidents.
CREATE TABLE IF NOT EXISTS bruteforce_alerts (
    event_id VARCHAR PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL,
    source_ip VARCHAR NOT NULL,
    destination_ip VARCHAR NOT NULL,
    failed_attempts INTEGER NOT NULL CHECK (failed_attempts >= 1),
    threshold INTEGER NOT NULL CHECK (threshold >= 1),
    window_seconds INTEGER NOT NULL CHECK (window_seconds >= 1),
    severity VARCHAR NOT NULL DEFAULT 'high',
    detector VARCHAR NOT NULL DEFAULT 'independent_bruteforce',
    status VARCHAR NOT NULL DEFAULT 'open',
    incident_id VARCHAR NOT NULL REFERENCES incidents(id)
);
CREATE INDEX IF NOT EXISTS ix_bruteforce_alerts_ts ON bruteforce_alerts(ts);
CREATE INDEX IF NOT EXISTS ix_bruteforce_alerts_source_ip ON bruteforce_alerts(source_ip);
CREATE INDEX IF NOT EXISTS ix_bruteforce_alerts_incident_id ON bruteforce_alerts(incident_id);
