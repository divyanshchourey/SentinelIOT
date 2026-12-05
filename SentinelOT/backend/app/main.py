"""SentinelOT backend v2: auth + roles, alerts, incidents, devices, audit, benchmark runs, live WebSocket."""

import os, hmac, hashlib, secrets, uuid, datetime as dt

from collections import defaultdict, deque
from threading import Lock
from time import monotonic
import re
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, InvalidHashError
from fastapi import Request
from typing import Literal
from sqlalchemy.exc import IntegrityError
from fastapi import Query

import jwt

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Header, HTTPException, Depends

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import PlainTextResponse, Response
from .pdf_reports import (
    generate_incident_pdf,
    generate_security_assessment_pdf,
)

from .csv_reports import (
    generate_ml_predictions_csv,
    ML_COLUMNS,
    generate_security_alerts_csv,
)

from pydantic import BaseModel, Field, ConfigDict

from sqlalchemy import create_engine, String, Float, Integer, Boolean, DateTime, JSON, Text, select, func, case, text

from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session

# Load the project-level .env (SentinelOT/.env) when this file is

# backend/app/main.py. Also support backend/.env for alternate layouts.

from pathlib import Path

from dotenv import load_dotenv

_THIS_FILE = Path(__file__).resolve()

_ENV_CANDIDATES = [

    _THIS_FILE.parents[2] / ".env",  # SentinelOT/.env

    _THIS_FILE.parents[1] / ".env",  # SentinelOT/backend/.env

]

for _env_path in _ENV_CANDIDATES:

    if _env_path.is_file():

        load_dotenv(_env_path, override=True)

        break

DB_URL = os.getenv("DATABASE_URL")

if not DB_URL:

    raise RuntimeError(

        "DATABASE_URL is not set. Add it to SentinelOT/.env or backend/.env."

    )

INGEST_KEY = os.getenv("INGEST_KEY")

SECRET = os.getenv("JWT_SECRET")

if not INGEST_KEY or not SECRET:

    raise RuntimeError("INGEST_KEY and JWT_SECRET must be set in the environment.")

# Fail fast if an obsolete/default account is still configured.

if "sentinel:" in DB_URL or "sentinel@" in DB_URL:

    raise RuntimeError(

        "DATABASE_URL still uses the obsolete 'sentinel' PostgreSQL role. "

        "Set it to the existing PostgreSQL role (normally 'postgres')."

    )

engine = create_engine(DB_URL, pool_pre_ping=True)

SEV = {"low": 0, "medium": 1, "high": 2}

INC_STATUS = {"open", "investigating", "resolved"}

def now():

    return dt.datetime.now(dt.timezone.utc)

class Base(DeclarativeBase):

    pass

class User(Base):

    __tablename__ = "users"

    username: Mapped[str] = mapped_column(String, primary_key=True)

    password_hash: Mapped[str] = mapped_column(String)

    role: Mapped[str] = mapped_column(String)  # admin | analyst | viewer

class Alert(Base):  # immutable detection evidence

    __tablename__ = "alerts"

    event_id: Mapped[str] = mapped_column(String, primary_key=True)  # dedupes retries

    ts: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)

    device_id: Mapped[str] = mapped_column(String, index=True)

    source_type: Mapped[str] = mapped_column(String)

    model_name: Mapped[str] = mapped_column(String)

    predicted_class: Mapped[str] = mapped_column(String)

    score: Mapped[float] = mapped_column(Float)

    severity: Mapped[str] = mapped_column(String)

    explanation: Mapped[dict] = mapped_column(JSON)

    incident_id: Mapped[str] = mapped_column(String, index=True)

class Incident(Base):

    __tablename__ = "incidents"

    id: Mapped[str] = mapped_column(String, primary_key=True)

    title: Mapped[str] = mapped_column(String)

    device_id: Mapped[str] = mapped_column(String, index=True)

    severity: Mapped[str] = mapped_column(String)

    status: Mapped[str] = mapped_column(String, default="open")

    assignee: Mapped[str] = mapped_column(String, default="")

    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))

    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))

    resolved_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class Note(Base):

    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    incident_id: Mapped[str] = mapped_column(String, index=True)

    author: Mapped[str] = mapped_column(String)

    ts: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))

    text: Mapped[str] = mapped_column(Text)

class Device(Base):

    __tablename__ = "devices"

    device_id: Mapped[str] = mapped_column(String, primary_key=True)

    last_seen: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))

    msg_rate: Mapped[float] = mapped_column(Float, default=0)

    bytes_rate: Mapped[float] = mapped_column(Float, default=0)

    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)

    humidity_percent: Mapped[float | None] = mapped_column(Float, nullable=True)

    message_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    test_mode: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    topic: Mapped[str | None] = mapped_column(String, nullable=True)

class AuditLog(Base):

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    ts: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))

    actor: Mapped[str] = mapped_column(String)

    action: Mapped[str] = mapped_column(String)

    target: Mapped[str] = mapped_column(String, index=True)

    detail: Mapped[str] = mapped_column(Text, default="")

class ModelRun(Base):  # offline benchmark results, never live traffic

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    ts: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))

    name: Mapped[str] = mapped_column(String)

    dataset: Mapped[str] = mapped_column(String)

    macro_f1: Mapped[float] = mapped_column(Float)

    baseline_f1: Mapped[float] = mapped_column(Float)

    ms_per_record: Mapped[float] = mapped_column(Float)

    metrics: Mapped[dict] = mapped_column(JSON)

class BruteForceAlert(Base):

    __tablename__ = "bruteforce_alerts"

    event_id: Mapped[str] = mapped_column(String, primary_key=True)

    ts: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)

    source_ip: Mapped[str] = mapped_column(String, index=True)

    destination_ip: Mapped[str] = mapped_column(String)

    failed_attempts: Mapped[int] = mapped_column()

    threshold: Mapped[int] = mapped_column()

    window_seconds: Mapped[int] = mapped_column()

    severity: Mapped[str] = mapped_column(String, default="high")

    detector: Mapped[str] = mapped_column(String, default="independent_bruteforce")

    status: Mapped[str] = mapped_column(String, default="open")

    incident_id: Mapped[str] = mapped_column(String, index=True)

# =====================================================

# EXPERIMENTAL HYBRID ML PREDICTIONS

# =====================================================

class MLPrediction(Base):

    __tablename__ = "ml_predictions"

    event_id: Mapped[str] = mapped_column(

        String, primary_key=True

    )

    batch_id: Mapped[str] = mapped_column(

        String, index=True

    )

    timestamp: Mapped[dt.datetime] = mapped_column(

        DateTime(timezone=True), index=True

    )

    window: Mapped[int] = mapped_column()

    window_size: Mapped[int] = mapped_column()

    feature_file: Mapped[str] = mapped_column(String)

    predicted_class: Mapped[str] = mapped_column(

        String, index=True

    )

    confidence: Mapped[float] = mapped_column(Float)

    anomaly_score: Mapped[float] = mapped_column(Float)

    anomaly_threshold: Mapped[float] = mapped_column(Float)

    is_anomaly: Mapped[bool] = mapped_column()

    model_agreement: Mapped[str] = mapped_column(

        String, index=True

    )

    review_status: Mapped[str] = mapped_column(String)

    shap_explanation: Mapped[list] = mapped_column(JSON)

    detector: Mapped[str] = mapped_column(

        String, default="hybrid_ml"

    )

    experimental: Mapped[bool] = mapped_column(

        default=True

    )

    confirmed_attack: Mapped[bool] = mapped_column(

        default=False

    )

    automatic_alert_allowed: Mapped[bool] = mapped_column(

        default=False

    )

Base.metadata.create_all(engine)

with engine.begin() as _conn:
    for _ddl in (
        "ALTER TABLE devices ADD COLUMN IF NOT EXISTS temperature_c DOUBLE PRECISION",
        "ALTER TABLE devices ADD COLUMN IF NOT EXISTS humidity_percent DOUBLE PRECISION",
        "ALTER TABLE devices ADD COLUMN IF NOT EXISTS message_count INTEGER",
        "ALTER TABLE devices ADD COLUMN IF NOT EXISTS test_mode BOOLEAN",
        "ALTER TABLE devices ADD COLUMN IF NOT EXISTS topic VARCHAR",
    ):
        _conn.execute(text(_ddl))

PASSWORD_HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4, hash_len=32, salt_len=16)
DUMMY_HASH = PASSWORD_HASHER.hash(secrets.token_hex(32))
JWT_ISSUER = "sentinelot"
JWT_AUDIENCE = "sentinelot-dashboard"
JWT_MINUTES = int(os.getenv("JWT_MINUTES", "480"))
if not 1 <= JWT_MINUTES <= 480:
    raise RuntimeError("JWT_MINUTES must be between 1 and 480")
if len(SECRET.encode()) < 32 or len(INGEST_KEY.encode()) < 32 or SECRET == INGEST_KEY:
    raise RuntimeError("Configure distinct strong JWT and ingestion secrets")


def hash_pw(p):
    return PASSWORD_HASHER.hash(p)


def check_pw(p, stored):
    try:
        if stored.startswith("$argon2id$"):
            return PASSWORD_HASHER.verify(stored, p)
        if re.fullmatch(r"[0-9a-f]{16}\$[0-9a-f]{128}", stored):
            salt = stored.split("$", 1)[0]
            digest = hashlib.scrypt(p.encode(), salt=salt.encode(), n=2**14, r=8, p=1).hex()
            return hmac.compare_digest(f"{salt}${digest}", stored)
    except (VerificationError, InvalidHashError, ValueError):
        pass
    return False

# No automatic default account creation. Existing accounts are preserved.

def to_dict(o):

    return {c.name: (getattr(o, c.name).isoformat() if isinstance(getattr(o, c.name), dt.datetime) else getattr(o, c.name))

            for c in o.__table__.columns}

def audit(s, actor, action, target, detail=""):

    s.add(AuditLog(ts=now(), actor=actor, action=action, target=target, detail=detail))

def decode(tok):
    try:
        claims = jwt.decode(tok, SECRET, algorithms=["HS256"], issuer=JWT_ISSUER,
                            audience=JWT_AUDIENCE, options={"require": ["sub", "role", "exp", "iat", "iss", "aud"]})
    except jwt.PyJWTError:
        raise HTTPException(401, "Session expired. Sign in again.")
    with Session(engine) as session:
        user = session.get(User, claims["sub"])
        if not user or user.role not in {"admin", "analyst", "viewer"} or user.role != claims["role"]:
            raise HTTPException(401, "Session invalid. Sign in again.")
    return claims

def current(authorization: str = Header(None)):

    if not authorization or not authorization.startswith("Bearer "):

        raise HTTPException(401, "Not signed in")

    return decode(authorization[7:])

def need(*roles):

    def dep(u=Depends(current)):

        if u["role"] not in roles:

            raise HTTPException(403, "Your role cannot do this")

        return u

    return dep

def check_key(key):

    if not key or not hmac.compare_digest(key.encode(), INGEST_KEY.encode()):

        raise HTTPException(401, "Invalid or missing x-api-key")

class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)

class AlertIn(BaseModel):

    event_id: str

    ts: dt.datetime

    device_id: str

    source_type: str

    model_name: str

    predicted_class: str

    score: float

    severity: str

    explanation: dict

class TelemetryIn(BaseModel):

    device_id: str

    msg_rate: float = 0.0

    bytes_rate: float = 0.0

    temperature_c: float | None = None

    humidity_percent: float | None = None

    message_count: int | None = None

    test_mode: bool | None = None

    topic: str | None = None

class BruteForceIn(BaseModel):

    event_id: str

    ts: dt.datetime

    source_ip: str

    destination_ip: str

    failed_attempts: int

    threshold: int = 5

    window_seconds: int = 60

    severity: str = "high"

    detector: str = "independent_bruteforce"


# Experimental ML request schemas
class SHAPContribution(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    feature: str
    value: float
    shap_value: float


class MLPredictionIn(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    event_id: str = Field(min_length=1, max_length=100)
    batch_id: str = Field(min_length=1, max_length=100)
    timestamp: dt.datetime
    window: int = Field(ge=1)
    window_size: Literal[10, 100]
    feature_file: str = Field(max_length=255)
    predicted_class: Literal["Benign", "DDoS", "DoS", "Mirai", "Reconnaissance", "Spoofing", "Web-based", "BruteForce"]
    confidence: float = Field(ge=0, le=1)
    anomaly_score: float
    anomaly_threshold: float
    is_anomaly: bool
    model_agreement: Literal["Both suspicious", "XGBoost only", "Isolation Forest only", "Both benign"]
    review_status: str
    shap_explanation: list[SHAPContribution] = Field(default_factory=list, max_length=38)
    detector: Literal["hybrid_ml"] = "hybrid_ml"
    experimental: Literal[True] = True
    confirmed_attack: Literal[False] = False
    automatic_alert_allowed: Literal[False] = False


class IncidentUpdate(BaseModel):

    status: str | None = None

    assignee: str | None = None

class NoteIn(BaseModel):

    text: str

class RunIn(BaseModel):

    name: str

    dataset: str

    macro_f1: float

    baseline_f1: float

    ms_per_record: float

    metrics: dict

app = FastAPI(title="SentinelOT")

CORS_ORIGINS = [x.strip() for x in os.getenv(

    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"

).split(",") if x.strip()]

app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,

                   allow_methods=["*"], allow_headers=["*"])

clients: set[WebSocket] = set()

login_attempts = {}
login_lock = Lock()
LOGIN_WINDOW = 300
LOGIN_MAX_KEYS = 4096


def reserve_login(username, ip):
    # Count all attempts, including concurrent requests, before hashing.
    t = monotonic()
    keys = [("user", username.casefold()), ("ip", ip)]
    with login_lock:
        for key in list(login_attempts):
            q = login_attempts[key]
            while q and t - q[0] >= LOGIN_WINDOW:
                q.popleft()
            if not q:
                del login_attempts[key]
        if len(login_attempts) + sum(k not in login_attempts for k in keys) > LOGIN_MAX_KEYS:
            raise HTTPException(429, "Too many attempts. Wait 5 minutes.")
        for key, limit in zip(keys, (5, 20)):
            if len(login_attempts.get(key, ())) >= limit:
                raise HTTPException(429, "Too many attempts. Wait 5 minutes.", headers={"Retry-After": "300"})
        for key in keys:
            login_attempts.setdefault(key, deque()).append(t)


async def broadcast(msg):

    for ws in list(clients):

        try:

            await ws.send_json(msg)

        except Exception:

            clients.discard(ws)

@app.get("/health")

def health():

    return {"status": "ok"}

@app.post("/auth/login")

def login(b: LoginIn, request: Request):
    reserve_login(b.username, request.client.host if request.client else "unknown")
    with Session(engine) as s:
        u = s.get(User, b.username)
        valid = check_pw(b.password, u.password_hash if u else DUMMY_HASH)
        if not u or not valid or u.role not in {"admin", "analyst", "viewer"}:
            audit(s, b.username, "login_failed", b.username)
            s.commit()
            raise HTTPException(401, "Invalid username or password")
        if not u.password_hash.startswith("$argon2id$") or PASSWORD_HASHER.check_needs_rehash(u.password_hash):
            u.password_hash = hash_pw(b.password)
        username, role = u.username, u.role
        audit(s, username, "login", username)
        s.commit()
        issued = now()
        tok = jwt.encode({"sub": username, "role": role, "iat": issued,
                          "exp": issued + dt.timedelta(minutes=JWT_MINUTES),
                          "iss": JWT_ISSUER, "aud": JWT_AUDIENCE}, SECRET, algorithm="HS256")
        return {"token": tok, "username": username, "role": role}

@app.post("/events")

async def ingest(alert: AlertIn, x_api_key: str = Header(None)):

    check_key(x_api_key)

    with Session(engine) as s:

        if s.get(Alert, alert.event_id):

            return {"status": "duplicate"}

        inc = s.scalars(select(Incident).where(

            Incident.device_id == alert.device_id, Incident.status != "resolved",

            Incident.updated_at > now() - dt.timedelta(minutes=10)).order_by(Incident.updated_at.desc())).first()

        if not inc:  # group alerts from the same device within 10 minutes into one incident

            inc = Incident(id=uuid.uuid4().hex[:8], title=f"Anomalous behaviour on {alert.device_id}",

                           device_id=alert.device_id, severity=alert.severity, status="open",

                           assignee="", created_at=now(), updated_at=now())

            s.add(inc)

            audit(s, "system", "incident_opened", inc.id, f"device={alert.device_id}")

        elif SEV.get(alert.severity, 0) > SEV.get(inc.severity, 0):

            inc.severity = alert.severity

        inc.updated_at = now()

        row = Alert(**alert.model_dump(), incident_id=inc.id)

        s.add(row)

        s.commit()

        s.refresh(row)

        s.refresh(inc)

        a, i = to_dict(row), to_dict(inc)

    await broadcast({"type": "alert", "data": a})  # persisted first, then broadcast

    await broadcast({"type": "incident", "data": i})

    return {"status": "stored", "incident_id": i["id"]}

@app.post("/events/bruteforce")

async def ingest_bruteforce(alert: BruteForceIn, x_api_key: str = Header(None)):

    check_key(x_api_key)

    if alert.failed_attempts < alert.threshold or alert.threshold < 1 or alert.window_seconds < 1:

        raise HTTPException(422, "Alert does not meet the configured detection threshold")

    if alert.severity not in SEV:

        raise HTTPException(422, "severity must be low, medium, or high")

    with Session(engine) as s:

        existing = s.get(BruteForceAlert, alert.event_id)

        if existing:

            return {"status": "duplicate", "event_id": alert.event_id}

        grouping_key = f"{alert.source_ip}->{alert.destination_ip}"

        inc = s.scalars(select(Incident).where(

            Incident.device_id == grouping_key, Incident.status != "resolved",

            Incident.updated_at > now() - dt.timedelta(minutes=10)

        ).order_by(Incident.updated_at.desc())).first()

        if not inc:

            inc = Incident(

                id=uuid.uuid4().hex[:8],

                title=f"BruteForce activity from {alert.source_ip}",

                device_id=grouping_key, severity=alert.severity, status="open",

                assignee="", created_at=now(), updated_at=now()

            )

            s.add(inc)

            audit(s, "system", "incident_opened", inc.id, f"bruteforce source={alert.source_ip}")

        else:

            inc.updated_at = now()

            if SEV.get(alert.severity, 0) > SEV.get(inc.severity, 0):

                inc.severity = alert.severity

        row = BruteForceAlert(

            **alert.model_dump(), incident_id=inc.id, status="open"

        )

        s.add(row)

        audit(s, "system", "bruteforce_detected", inc.id,

              f"source={alert.source_ip}; attempts={alert.failed_attempts}/{alert.threshold}")

        s.commit()

        payload = {c.name: (getattr(row, c.name).isoformat() if isinstance(getattr(row, c.name), dt.datetime) else getattr(row, c.name))

                   for c in row.__table__.columns}

        incident_payload = to_dict(inc)

    await broadcast({"type": "bruteforce_alert", "data": payload})

    await broadcast({"type": "incident", "data": incident_payload})

    return {"status": "stored", "event_id": alert.event_id, "incident_id": incident_payload["id"]}

@app.get("/bruteforce-alerts")

def list_bruteforce_alerts(limit: int = 100, u=Depends(current)):

    with Session(engine) as s:

        rows = s.scalars(select(BruteForceAlert).order_by(BruteForceAlert.ts.desc()).limit(min(limit, 500)))

        return [{c.name: (getattr(r, c.name).isoformat() if isinstance(getattr(r, c.name), dt.datetime) else getattr(r, c.name))

                 for c in r.__table__.columns} for r in rows]

# Experimental hybrid ML APIs (never create alerts or incidents)
@app.post("/events/ml")
async def ingest_ml_prediction(prediction: MLPredictionIn, x_api_key: str = Header(None)):
    check_key(x_api_key)
    if prediction.timestamp.utcoffset() is None:
        raise HTTPException(422, "Timestamp must include a timezone")
    is_anomaly = prediction.anomaly_score < prediction.anomaly_threshold
    suspicious = prediction.predicted_class != "Benign"
    agreement = ("Both suspicious" if is_anomaly else "XGBoost only") if suspicious else ("Isolation Forest only" if is_anomaly else "Both benign")
    if prediction.is_anomaly != is_anomaly or prediction.model_agreement != agreement:
        raise HTTPException(422, "Inconsistent anomaly status or model agreement")
    data = prediction.model_dump()
    data.update(experimental=True, confirmed_attack=False, automatic_alert_allowed=False,
                timestamp=prediction.timestamp.astimezone(dt.timezone.utc),
                review_status={"Both suspicious": "Dual-model review", "Both benign": "No immediate review"}.get(agreement, "Single-model review"))
    with Session(engine) as s:
        if s.get(MLPrediction, prediction.event_id):
            return {"status": "duplicate", "event_id": prediction.event_id}
        row = MLPrediction(**data)
        s.add(row)
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            if s.get(MLPrediction, prediction.event_id):
                return {"status": "duplicate", "event_id": prediction.event_id}
            raise
        s.refresh(row)
        payload = to_dict(row)
    await broadcast({"type": "ml_prediction", "data": payload})
    return {"status": "stored", "event_id": prediction.event_id, "model_agreement": agreement,
            "experimental": True, "confirmed_attack": False, "automatic_alert_allowed": False}


@app.get("/ml-predictions")
def list_ml_predictions(limit: int = Query(100, ge=1, le=500), predicted_class: str | None = None,
                        model_agreement: str | None = None, batch_id: str | None = None, u=Depends(current)):
    with Session(engine) as s:
        q = select(MLPrediction)
        for column, value in [(MLPrediction.predicted_class, predicted_class),
                              (MLPrediction.model_agreement, model_agreement), (MLPrediction.batch_id, batch_id)]:
            if value:
                q = q.where(column == value)
        q = q.order_by(MLPrediction.timestamp.desc(), MLPrediction.event_id.desc()).limit(limit)
        return [to_dict(row) for row in s.scalars(q)]


@app.get("/ml-summary")
def ml_summary(u=Depends(current)):
    """Return 24-hour ML analytics using SQL aggregates and a narrow SHAP read.

    The aggregate query avoids loading every prediction ORM object. SHAP JSON is
    still aggregated in Python because its JSON-array expansion is database-
    dialect-specific; only that single column is fetched for the time window.
    """
    end = now()
    since = end - dt.timedelta(hours=24)
    class_names = [
        "Benign", "DDoS", "DoS", "Mirai", "Reconnaissance",
        "Spoofing", "Web-based", "BruteForce",
    ]
    agreement_names = [
        "Both suspicious", "XGBoost only", "Isolation Forest only", "Both benign",
    ]
    classes = dict.fromkeys(class_names, 0)
    agreement = dict.fromkeys(agreement_names, 0)

    time_filter = (
        MLPrediction.timestamp >= since,
        MLPrediction.timestamp <= end,
    )

    with Session(engine) as s:
        totals = s.execute(
            select(
                func.count(MLPrediction.event_id),
                func.count(func.distinct(MLPrediction.batch_id)),
                func.coalesce(func.sum(case((MLPrediction.is_anomaly.is_(True), 1), else_=0)), 0),
                func.coalesce(func.sum(case((MLPrediction.predicted_class != "Benign", 1), else_=0)), 0),
                func.avg(MLPrediction.confidence),
                func.avg(MLPrediction.anomaly_score),
            ).where(*time_filter)
        ).one()
        total, batch_count, anomalies, xgb_suspicious, avg_confidence, avg_anomaly = totals

        for class_name, count in s.execute(
            select(MLPrediction.predicted_class, func.count())
            .where(*time_filter)
            .group_by(MLPrediction.predicted_class)
        ):
            if class_name in classes:
                classes[class_name] = int(count)

        for agreement_name, count in s.execute(
            select(MLPrediction.model_agreement, func.count())
            .where(*time_filter)
            .group_by(MLPrediction.model_agreement)
        ):
            if agreement_name in agreement:
                agreement[agreement_name] = int(count)

        feature_importance = defaultdict(float)
        feature_counts = defaultdict(int)
        shap_rows = s.scalars(
            select(MLPrediction.shap_explanation).where(*time_filter)
        )
        for explanation in shap_rows:
            if not isinstance(explanation, list):
                continue
            for item in explanation:
                if not isinstance(item, dict):
                    continue
                feature = item.get("feature")
                shap_value = item.get("shap_value")
                if not isinstance(feature, str) or not isinstance(shap_value, (int, float)):
                    continue
                feature_importance[feature] += abs(float(shap_value))
                feature_counts[feature] += 1

    top_features = sorted(
        (
            {
                "feature": feature,
                "mean_absolute_shap": total_abs / feature_counts[feature],
                "appearances": feature_counts[feature],
            }
            for feature, total_abs in feature_importance.items()
            if feature_counts[feature]
        ),
        key=lambda item: item["mean_absolute_shap"],
        reverse=True,
    )[:10]

    total = int(total or 0)
    return {
        "period_hours": 24,
        "total_predictions": total,
        "total_batches": int(batch_count or 0),
        "xgboost_suspicious": int(xgb_suspicious or 0),
        "isolation_forest_anomalies": int(anomalies or 0),
        "both_suspicious": agreement["Both suspicious"],
        "both_benign": agreement["Both benign"],
        "model_disagreements": agreement["XGBoost only"] + agreement["Isolation Forest only"],
        "average_confidence": float(avg_confidence) if avg_confidence is not None else 0,
        "average_anomaly_score": float(avg_anomaly) if avg_anomaly is not None else None,
        "class_distribution": classes,
        "model_agreement": agreement,
        "top_shap_features": top_features,
        "shap_scope": "Stored top feature contributions",
        "experimental": True,
        "automatic_alerts_enabled": False,
    }


@app.get("/ml-predictions/{event_id}")
def ml_prediction_detail(event_id: str, u=Depends(current)):
    with Session(engine) as s:
        row = s.get(MLPrediction, event_id)
        if not row:
            raise HTTPException(404, "ML prediction not found")
        return to_dict(row)


@app.post("/telemetry")

async def telemetry(t: TelemetryIn, x_api_key: str = Header(None)):

    check_key(x_api_key)

    with Session(engine) as s:

        d = s.get(Device, t.device_id) or Device(device_id=t.device_id)

        d.last_seen, d.msg_rate, d.bytes_rate = now(), t.msg_rate, t.bytes_rate

        if t.temperature_c is not None:
            d.temperature_c = t.temperature_c
        if t.humidity_percent is not None:
            d.humidity_percent = t.humidity_percent
        if t.message_count is not None:
            d.message_count = t.message_count
        if t.test_mode is not None:
            d.test_mode = t.test_mode
        if t.topic is not None:
            d.topic = t.topic

        s.add(d)

        s.commit()

        p = to_dict(d)

    await broadcast({"type": "device", "data": p})

    return {"status": "ok"}

@app.post("/benchmarks")

def add_run(r: RunIn, x_api_key: str = Header(None)):

    check_key(x_api_key)

    with Session(engine) as s:

        s.add(ModelRun(ts=now(), **r.model_dump()))

        s.commit()

    return {"status": "stored"}  # ---- dashboard-facing (JWT) ----

@app.get("/overview")
def overview(u=Depends(current)):
    """Dashboard overview with narrow column reads instead of full ORM rows."""
    n = now()
    since = n - dt.timedelta(hours=24)

    with Session(engine) as s:
        regular_alerts = s.execute(
            select(Alert.ts, Alert.severity, Alert.device_id).where(
                Alert.ts >= since, Alert.ts <= n
            )
        ).all()
        brute_alerts = s.execute(
            select(BruteForceAlert.ts, BruteForceAlert.severity, BruteForceAlert.destination_ip).where(
                BruteForceAlert.ts >= since, BruteForceAlert.ts <= n
            )
        ).all()

        device_total, devices_online = s.execute(
            select(
                func.count(Device.device_id),
                func.coalesce(
                    func.sum(case((Device.last_seen >= n - dt.timedelta(seconds=20), 1), else_=0)),
                    0,
                ),
            )
        ).one()
        open_incidents = s.scalar(
            select(func.count(Incident.id)).where(Incident.status != "resolved")
        ) or 0
        resolved_times = s.execute(
            select(Incident.created_at, Incident.resolved_at).where(
                Incident.resolved_at.is_not(None)
            )
        ).all()

    hours = [0] * 24
    severity_counts = defaultdict(int)
    per_device = defaultdict(int)

    for timestamp, severity, device_id in regular_alerts:
        hour = int((timestamp - since).total_seconds() // 3600)
        hours[max(0, min(23, hour))] += 1
        severity_counts[severity] += 1
        per_device[device_id] += 1

    for timestamp, severity, destination_ip in brute_alerts:
        hour = int((timestamp - since).total_seconds() // 3600)
        hours[max(0, min(23, hour))] += 1
        severity_counts[severity.lower()] += 1
        per_device[destination_ip] += 1

    durations = [
        (resolved_at - created_at).total_seconds()
        for created_at, resolved_at in resolved_times
        if created_at is not None and resolved_at is not None
    ]

    return {
        "devices_total": int(device_total or 0),
        "devices_online": int(devices_online or 0),
        "open_incidents": int(open_incidents),
        "alerts_24h": len(regular_alerts) + len(brute_alerts),
        "regular_alerts_24h": len(regular_alerts),
        "bruteforce_alerts_24h": len(brute_alerts),
        "hourly": hours,
        "severity": dict(severity_counts),
        "top_devices": sorted(per_device.items(), key=lambda item: -item[1])[:5],
        "mttr_seconds": sum(durations) / len(durations) if durations else None,
    }


@app.get("/alerts")

def list_alerts(limit: int = 100, severity: str | None = None, device_id: str | None = None, u=Depends(current)):

    with Session(engine) as s:

        q = select(Alert).order_by(Alert.ts.desc()).limit(min(limit, 500))

        if severity:

            q = q.where(Alert.severity == severity)

        if device_id:

            q = q.where(Alert.device_id == device_id)

        return [to_dict(r) for r in s.scalars(q)]


@app.get("/incidents")
def list_incidents(
    status: Literal[
        "open",
        "investigating",
        "resolved"
    ] | None = Query(default=None),

    severity: Literal[
        "low",
        "medium",
        "high"
    ] | None = Query(default=None),

    start_date: dt.date | None = Query(default=None),
    end_date: dt.date | None = Query(default=None),

    u=Depends(current)
):
    MAX_INCIDENTS = 200

    # Validate date range
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="Start date must not exceed end date"
        )

    # Prevent date arithmetic overflow
    if end_date == dt.date.max:
        raise HTTPException(
            status_code=400,
            detail="End date is outside the supported range"
        )

    with Session(engine) as s:

        q = select(Incident)

        # Apply incident status filter
        if status is not None:
            q = q.where(
                Incident.status == status
            )

        # Apply severity filter
        if severity is not None:
            q = q.where(
                Incident.severity == severity
            )

        # Apply inclusive start date in UTC
        if start_date is not None:

            start_time = dt.datetime.combine(
                start_date,
                dt.time.min,
                tzinfo=dt.timezone.utc
            )

            q = q.where(
                Incident.created_at >= start_time
            )

        # Include the entire end date in UTC
        if end_date is not None:

            end_time = dt.datetime.combine(
                end_date + dt.timedelta(days=1),
                dt.time.min,
                tzinfo=dt.timezone.utc
            )

            q = q.where(
                Incident.created_at < end_time
            )

        # Apply ordering and limit after filtering
        q = q.order_by(
            Incident.updated_at.desc(),
            Incident.id.desc()
        ).limit(MAX_INCIDENTS)

        incidents = list(s.scalars(q))

        incident_ids = [
            incident.id
            for incident in incidents
        ]

        # Return an empty list when no incidents match
        if not incident_ids:
            return []

        # Preserve combined alert counts
        counts = defaultdict(int)

        regular_counts = s.execute(
            select(
                Alert.incident_id,
                func.count()
            )
            .where(
                Alert.incident_id.in_(incident_ids)
            )
            .group_by(Alert.incident_id)
        ).all()

        brute_counts = s.execute(
            select(
                BruteForceAlert.incident_id,
                func.count()
            )
            .where(
                BruteForceAlert.incident_id.in_(
                    incident_ids
                )
            )
            .group_by(BruteForceAlert.incident_id)
        ).all()

        for incident_id, count in (
            *regular_counts,
            *brute_counts
        ):
            counts[incident_id] += int(count)

        # Preserve existing response structure
        return [
            {
                **to_dict(incident),
                "alert_count": counts.get(
                    incident.id,
                    0
                )
            }
            for incident in incidents
        ]


@app.get("/incidents/{iid}")

def incident_detail(iid: str, u=Depends(current)):

    with Session(engine) as s:

        i = s.get(Incident, iid)

        if not i:

            raise HTTPException(404, "Incident not found")

        return {"incident": to_dict(i),

                "alerts": [to_dict(a) for a in s.scalars(select(Alert).where(Alert.incident_id == iid).order_by(Alert.ts.desc()))],

                "notes": [to_dict(n) for n in s.scalars(select(Note).where(Note.incident_id == iid).order_by(Note.ts))],

                "history": [to_dict(h) for h in s.scalars(select(AuditLog).where(AuditLog.target == iid).order_by(AuditLog.ts))]}

@app.patch("/incidents/{iid}")

async def update_incident(iid: str, b: IncidentUpdate, u=Depends(need("admin", "analyst"))):

    if b.status and b.status not in INC_STATUS:

        raise HTTPException(422, f"status must be one of {sorted(INC_STATUS)}")

    with Session(engine) as s:

        i = s.get(Incident, iid)

        if not i:

            raise HTTPException(404, "Incident not found")

        if b.status and b.status != i.status:

            audit(s, u["sub"], "status_change", iid, f"{i.status} -> {b.status}")

            i.status = b.status

            i.resolved_at = now() if b.status == "resolved" else None

        if b.assignee is not None and b.assignee != i.assignee:

            audit(s, u["sub"], "assigned", iid, f"{i.assignee or 'unassigned'} -> {b.assignee or 'unassigned'}")

            i.assignee = b.assignee

        i.updated_at = now()

        s.commit()

        s.refresh(i)

        p = to_dict(i)

    await broadcast({"type": "incident", "data": p})

    return p

@app.post("/incidents/{iid}/notes")

async def add_note(iid: str, b: NoteIn, u=Depends(need("admin", "analyst"))):

    if not b.text.strip():

        raise HTTPException(422, "Note is empty")

    with Session(engine) as s:

        if not s.get(Incident, iid):

            raise HTTPException(404, "Incident not found")

        s.add(Note(incident_id=iid, author=u["sub"], ts=now(), text=b.text.strip()[:2000]))

        audit(s, u["sub"], "note_added", iid)

        s.commit()

    await broadcast({"type": "incident", "data": {"id": iid}})

    return {"status": "stored"}

@app.get("/incidents/{iid}/report", response_class=PlainTextResponse)

def report(iid: str, u=Depends(current)):

    with Session(engine) as s:

        i = s.get(Incident, iid)

        if not i:

            raise HTTPException(404, "Incident not found")

        als = s.scalars(select(Alert).where(Alert.incident_id == iid).order_by(Alert.ts)).all()

        notes = s.scalars(select(Note).where(Note.incident_id == iid).order_by(Note.ts)).all()

        hist = s.scalars(select(AuditLog).where(AuditLog.target == iid).order_by(AuditLog.ts)).all()

    L = [f"# Incident {i.id}: {i.title}", "", f"- Device: {i.device_id}", f"- Severity: {i.severity}",

         f"- Status: {i.status}", f"- Assignee: {i.assignee or 'unassigned'}", f"- Opened: {i.created_at.isoformat()}",

         f"- Resolved: {i.resolved_at.isoformat() if i.resolved_at else 'not resolved'}", "", "## Detections", ""]

    for a in als:

        top = next(iter(a.explanation.items()), None)

        L.append(f"- {a.ts.isoformat()} {a.model_name} score={a.score:.3f} severity={a.severity}"

                 + (f"; strongest deviation: {top[0]} (z={top[1].get('z')})" if top else ""))

    L += ["", "## Investigation notes", ""] + [f"- {n.ts.isoformat()} {n.author}: {n.text}" for n in notes]

    L += ["", "## Actions", ""] + [f"- {h.ts.isoformat()} {h.actor}: {h.action} {h.detail}" for h in hist]

    L += ["", "_An anomaly is a deviation from a learned baseline. It does not confirm an attack._"]

    return "\n".join(L)


# =====================================================
# INCIDENT PDF REPORT EXPORT
# =====================================================

@app.get(
    "/incidents/{iid}/report/pdf",
    response_class=Response,
    responses={
        200: {
            "content": {
                "application/pdf": {}
            },
            "description": "Incident PDF report"
        }
    }
)
def incident_pdf_report(
    iid: str,
    u=Depends(need("admin", "analyst"))
):

    with Session(engine) as s:

        # Retrieve incident
        incident = s.get(Incident, iid)

        if not incident:
            raise HTTPException(
                status_code=404,
                detail="Incident not found"
            )

        # Retrieve associated detection alerts
        alerts = s.scalars(
            select(Alert)
            .where(Alert.incident_id == iid)
            .order_by(Alert.ts)
        ).all()

        bruteforce_alerts = s.scalars(
            select(BruteForceAlert)
            .where(BruteForceAlert.incident_id == iid)
            .order_by(BruteForceAlert.ts, BruteForceAlert.event_id)
        ).all()

        # Retrieve investigation notes
        notes = s.scalars(
            select(Note)
            .where(Note.incident_id == iid)
            .order_by(Note.ts)
        ).all()

        # Retrieve incident audit history
        audit_history = s.scalars(
            select(AuditLog)
            .where(AuditLog.target == iid)
            .order_by(AuditLog.ts)
        ).all()

        # Generate PDF in memory
        pdf_bytes = generate_incident_pdf(
            incident=incident,
            alerts=alerts,
            notes=notes,
            audit_history=audit_history,
            generated_by=u["sub"],
            bruteforce_alerts=bruteforce_alerts
        )

        # Record successful report generation
        audit(
            s,
            actor=u["sub"],
            action="report_generated",
            target=iid,
            detail="Incident investigation report generated in PDF format"
        )

        s.commit()

    # Sanitize the attachment filename
    safe_id = "".join(
        char if char.isascii() and (
            char.isalnum() or char in "-_"
        ) else "_"
        for char in iid
    )[:100]

    filename = f"incident-{safe_id}.pdf"

    # Return PDF as downloadable attachment
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{filename}"'
            ),
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff"
        }
    )


@app.get("/reports/security-assessment/pdf")
def security_assessment_pdf(
    u=Depends(need("admin", "analyst"))
):
    with Session(engine) as s:

        def count_records(model):
            return int(
                s.scalar(
                    select(func.count()).select_from(model)
                ) or 0
            )

        def grouped_counts(column):
            rows = s.execute(
                select(column, func.count())
                .group_by(column)
            ).all()

            return {
                str(key): int(count)
                for key, count in rows
            }

        general_count = count_records(Alert)
        brute_count = count_records(BruteForceAlert)

        alert_severity = defaultdict(int)

        for column in [
            Alert.severity,
            BruteForceAlert.severity,
        ]:
            for severity, count in grouped_counts(column).items():
                alert_severity[severity.lower()] += count

        summary = {
            "total_incidents": count_records(Incident),
            "total_alerts": general_count + brute_count,
            "general_alerts": general_count,
            "bruteforce_alerts": brute_count,
            "total_predictions": count_records(MLPrediction),

            "incident_status": grouped_counts(
                Incident.status
            ),

            "alert_severity": dict(alert_severity),

            "predicted_classes": grouped_counts(
                MLPrediction.predicted_class
            ),

            "model_agreement": grouped_counts(
                MLPrediction.model_agreement
            ),
        }

        pdf_bytes = generate_security_assessment_pdf(
            summary=summary,
            generated_by=u["sub"],
        )

        audit(
            s,
            actor=u["sub"],
            action="report_generated",
            target="security_assessment",
            detail="Consolidated security assessment PDF generated",
        )

        s.commit()

    timestamp = now().strftime("%Y%m%d_%H%M%S")

    filename = (
        f"sentinelot-security-assessment-{timestamp}.pdf"
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"',
            "Cache-Control": "no-store, private",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


# =====================================================
# ML PREDICTION CSV REPORT EXPORT
# =====================================================


@app.get("/reports/ml-predictions/csv")
def export_ml_predictions_csv(
    start_date: dt.date | None = Query(default=None),
    end_date: dt.date | None = Query(default=None),

    predicted_class: Literal[
        "Benign",
        "DDoS",
        "DoS",
        "Mirai",
        "Reconnaissance",
        "Spoofing",
        "Web-based",
        "BruteForce"
    ] | None = Query(default=None),

    model_agreement: Literal[
        "Both suspicious",
        "XGBoost only",
        "Isolation Forest only",
        "Both benign"
    ] | None = Query(default=None),

    u=Depends(need("admin", "analyst"))
):
    MAX_EXPORT_RECORDS = 50000

    # Validate date range
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="Start date must not exceed end date"
        )

    # Prevent date arithmetic overflow
    if end_date == dt.date.max:
        raise HTTPException(
            status_code=400,
            detail="End date is outside the supported range"
        )

    # Verify database model compatibility
    if not all(
        hasattr(MLPrediction, column)
        for column in ML_COLUMNS
    ):
        raise HTTPException(
            status_code=500,
            detail="CSV report schema is incompatible"
        )

    with Session(engine) as s:

        statement = select(MLPrediction)

        # Inclusive start date in UTC
        if start_date:
            start_time = dt.datetime.combine(
                start_date,
                dt.time.min,
                tzinfo=dt.timezone.utc
            )

            statement = statement.where(
                MLPrediction.timestamp >= start_time
            )

        # Include the entire end date
        if end_date:
            end_time = dt.datetime.combine(
                end_date + dt.timedelta(days=1),
                dt.time.min,
                tzinfo=dt.timezone.utc
            )

            statement = statement.where(
                MLPrediction.timestamp < end_time
            )

        # Filter by predicted class
        if predicted_class is not None:
            statement = statement.where(
                MLPrediction.predicted_class
                == predicted_class
            )

        # Filter by model agreement
        if model_agreement is not None:
            statement = statement.where(
                MLPrediction.model_agreement
                == model_agreement
            )

        # Stable ordering and bounded retrieval
        statement = statement.order_by(
            MLPrediction.timestamp.desc(),
            MLPrediction.event_id.desc()
        ).limit(MAX_EXPORT_RECORDS + 1)

        records = s.scalars(statement).all()

        # Reject oversized exports instead of truncating
        if len(records) > MAX_EXPORT_RECORDS:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Export exceeds 50,000 records. "
                    "Select a smaller date range "
                    "or apply additional filters."
                )
            )

        # Generate CSV while the session is active
        csv_bytes = generate_ml_predictions_csv(
            records
        )

        record_count = len(records)

        # Record report generation with all filters
        audit(
            s,
            u["sub"],
            "report_generated",
            "ml_predictions",
            (
                "ML prediction report generated in CSV format; "
                f"records={record_count}; "
                f"start_date={start_date or 'all'}; "
                f"end_date={end_date or 'all'}; "
                f"predicted_class={predicted_class or 'all'}; "
                f"model_agreement={model_agreement or 'all'}; "
                "timezone=UTC"
            )
        )

        s.commit()

    # Generate download filename
    timestamp = dt.datetime.now(
        dt.timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    filename = f"sentinelot-ml-predictions-{timestamp}.csv"

    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{filename}"'
            ),
            "Cache-Control": "no-store, private",
            "X-Content-Type-Options": "nosniff",
            "X-Record-Count": str(record_count)
        }
    )



# =====================================================
# SECURITY ALERT CSV REPORT
# =====================================================


@app.get("/reports/security-alerts/csv")
def export_security_alerts_csv(
    start_date: dt.date | None = Query(default=None),
    end_date: dt.date | None = Query(default=None),

    alert_type: Literal[
        "general",
        "bruteforce"
    ] | None = Query(default=None),

    severity: Literal[
        "low",
        "medium",
        "high"
    ] | None = Query(default=None),

    incident_id: str | None = Query(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$"
    ),

    u=Depends(need("admin", "analyst"))
):
    MAX_EXPORT_RECORDS = 50000

    # Validate date range
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="Start date must not exceed end date"
        )

    # Prevent date arithmetic overflow
    if end_date == dt.date.max:
        raise HTTPException(
            status_code=400,
            detail="End date is outside the supported range"
        )

    # Verify database model compatibility
    general_fields = [
        "event_id",
        "ts",
        "incident_id",
        "severity",
        "device_id",
        "source_type",
        "model_name",
        "predicted_class",
        "score",
        "explanation",
    ]

    bruteforce_fields = [
        "event_id",
        "ts",
        "incident_id",
        "severity",
        "source_ip",
        "destination_ip",
        "failed_attempts",
        "threshold",
        "window_seconds",
        "detector",
        "status",
    ]

    if not all(
        hasattr(Alert, field)
        for field in general_fields
    ) or not all(
        hasattr(BruteForceAlert, field)
        for field in bruteforce_fields
    ):
        raise HTTPException(
            status_code=500,
            detail="Security alert CSV schema is incompatible"
        )

    # Calculate UTC date boundaries
    start_time = None
    end_time = None

    if start_date:
        start_time = dt.datetime.combine(
            start_date,
            dt.time.min,
            tzinfo=dt.timezone.utc
        )

    if end_date:
        end_time = dt.datetime.combine(
            end_date + dt.timedelta(days=1),
            dt.time.min,
            tzinfo=dt.timezone.utc
        )

    # Build filtered database query
    def build_statement(model):
        statement = select(model)

        # Apply start date
        if start_time is not None:
            statement = statement.where(
                model.ts >= start_time
            )

        # Apply end date
        if end_time is not None:
            statement = statement.where(
                model.ts < end_time
            )

        # Apply severity filter
        if severity is not None:
            statement = statement.where(
                model.severity == severity
            )

        # Apply incident ID filter
        if incident_id is not None:
            statement = statement.where(
                model.incident_id == incident_id
            )

        # Stable ordering
        return statement.order_by(
            model.ts.desc(),
            model.event_id.desc()
        )

    def reject_oversized_export():
        raise HTTPException(
            status_code=400,
            detail=(
                "Export exceeds 50,000 combined alert records. "
                "Select a smaller date range "
                "or apply additional filters."
            )
        )

    with Session(engine) as s:

        general_alerts = []
        bruteforce_alerts = []

        # Retrieve general alerts only when requested
        if alert_type is None or alert_type == "general":

            general_statement = build_statement(
                Alert
            ).limit(MAX_EXPORT_RECORDS + 1)

            general_alerts = s.scalars(
                general_statement
            ).all()

        general_count = len(general_alerts)

        if general_count > MAX_EXPORT_RECORDS:
            reject_oversized_export()

        # Calculate remaining combined export capacity
        remaining_capacity = (
            MAX_EXPORT_RECORDS - general_count
        )

        # Retrieve brute-force alerts only when requested
        if alert_type is None or alert_type == "bruteforce":

            bruteforce_statement = build_statement(
                BruteForceAlert
            ).limit(remaining_capacity + 1)

            bruteforce_alerts = s.scalars(
                bruteforce_statement
            ).all()

        bruteforce_count = len(bruteforce_alerts)

        record_count = (
            general_count + bruteforce_count
        )

        # Reject oversized combined exports
        if record_count > MAX_EXPORT_RECORDS:
            reject_oversized_export()

        # Generate unified CSV
        csv_bytes = generate_security_alerts_csv(
            general_alerts,
            bruteforce_alerts
        )

        # Record successful report generation
        audit(
            s,
            u["sub"],
            "report_generated",
            "security_alerts",
            (
                "Security alert report generated in CSV format; "
                f"records={record_count}; "
                f"general_alerts={general_count}; "
                f"bruteforce_alerts={bruteforce_count}; "
                f"start_date={start_date or 'all'}; "
                f"end_date={end_date or 'all'}; "
                f"alert_type={alert_type or 'all'}; "
                f"severity={severity or 'all'}; "
                f"incident_id={incident_id or 'all'}; "
                "timezone=UTC"
            )
        )

        s.commit()

    # Generate download filename
    timestamp = dt.datetime.now(
        dt.timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    filename = (
        f"sentinelot-security-alerts-{timestamp}.csv"
    )

    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{filename}"'
            ),
            "Cache-Control": "no-store, private",
            "X-Content-Type-Options": "nosniff",
            "X-Record-Count": str(record_count),
            "X-General-Alert-Count": str(general_count),
            "X-BruteForce-Alert-Count": str(
                bruteforce_count
            ),
        }
    )






@app.get("/devices")

def devices(u=Depends(current)):

    with Session(engine) as s:

        opens = dict(s.execute(select(Incident.device_id, func.count()).where(Incident.status != "resolved")

                               .group_by(Incident.device_id)).all())

        return [{**to_dict(d), "open_incidents": opens.get(d.device_id, 0)}

                for d in s.scalars(select(Device).order_by(Device.device_id))]

@app.get("/benchmarks")

def runs(u=Depends(current)):

    with Session(engine) as s:

        return [to_dict(r) for r in s.scalars(select(ModelRun).order_by(ModelRun.id.desc()).limit(5))]

@app.get("/audit")

def audit_list(limit: int = 200, u=Depends(need("admin"))):

    with Session(engine) as s:

        return [to_dict(r) for r in s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 500)))]

@app.websocket("/ws")

async def ws_live(ws: WebSocket, token: str = ""):

    try:

        decode(token)

    except HTTPException:

        await ws.close(code=4401)

        return

    await ws.accept()

    clients.add(ws)

    try:

        while True:

            await ws.receive_text()

    except WebSocketDisconnect:

        clients.discard(ws)
