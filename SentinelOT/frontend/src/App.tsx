
import { MLMonitoring } from "./MLMonitoring";
import { Reports } from "./Reports";
import { useEffect, useState } from "react";
import {
  getToken,
  getUser,
  clearSession,
  WS_URL
} from "./api";

import {
  Login,
  Overview,
  Threats,
  Incidents,
  Devices,
  ModelLab,
  Audit,
  BruteForce
} from "./pages";

export default function App() {
  const [user, setUser] = useState(getUser());
  const [page, setPage] = useState("overview");
  const [incId, setIncId] = useState<string | null>(null);

  const [tick, setTick] = useState(0);
  const [live, setLive] = useState(false);
  const [toast, setToast] = useState("");

  const [mlTick, setMlTick] = useState(0);

  useEffect(() => {
    if (!user) return;

    let ws: WebSocket;
    let timer: number | undefined;
    let mlTimer: number | undefined;
    let toastTimer: number | undefined;
    let closed = false;

    const scheduleML = () => {
      if (closed || mlTimer !== undefined) return;

      mlTimer = window.setTimeout(() => {
        mlTimer = undefined;

        if (!closed) {
          setMlTick(t => t + 1);
        }
      }, 2000);
    };

    const connect = () => {
      if (closed) return;

      ws = new WebSocket(
        `${WS_URL}/ws?token=${encodeURIComponent(getToken())}`
      );

      ws.onopen = () => {
        if (!closed) {
          setLive(true);
          scheduleML();
          setTick(t => t + 1);
        }
      };

      ws.onclose = () => {
        if (!closed) {
          setLive(false);
          timer = window.setTimeout(connect, 2000);
        }
      };

      ws.onmessage = e => {
        if (closed) return;

        let m;

        try {
          m = JSON.parse(e.data);
        } catch {
          return;
        }

        if (!m || typeof m.type !== "string") return;

        if (m.type === "ml_prediction") {
          scheduleML();
          return;
        }

        setTick(t => t + 1);

        if (
          (m.type === "alert" ||
            m.type === "bruteforce_alert") &&
          m.data
        ) {
          setToast(
            m.type === "bruteforce_alert"
              ? `BruteForce detected from ${m.data.source_ip}`
              : `New ${m.data.severity} alert on ${m.data.device_id}`
          );

          clearTimeout(toastTimer);

          toastTimer = window.setTimeout(
            () => setToast(""),
            6000
          );
        }
      };
    };

    connect();

    return () => {
      closed = true;

      clearTimeout(timer);
      clearTimeout(mlTimer);
      clearTimeout(toastTimer);

      ws?.close();
    };
  }, [user]);

  if (!user) {
    return (
      <Login onDone={() => setUser(getUser())} />
    );
  }

  const go = (p: string, id?: string) => {
    setPage(p);

    if (id) {
      setIncId(id);
    }
  };

  const items = [
    ["overview", "Overview"],
    ["threats", "Threats"],
    ["incidents", "Incidents"],
    ["devices", "Devices"],
    ["bruteforce", "BruteForce"],
    ["ml", "ML Monitoring"],
    ["lab", "Model lab"],
    ["reports", "Reports"],

    ...(user.role === "admin"
      ? [["audit", "Audit log"]]
      : [])
  ];

  const title = items.find(
    i => i[0] === page
  )?.[1];

  return (
    <div className="shell">

      <aside>

        <h1>SentinelOT</h1>

        <nav aria-label="Sections">

          {items.map(([k, label]) => (
            <button
              key={k}
              aria-current={page === k}
              onClick={() => go(k)}
            >
              {label}
            </button>
          ))}

        </nav>

        <div className="me">

          <span className="live">

            <span
              className={
                "dot" + (live ? " on" : "")
              }
            />

            {live ? "Live" : "Reconnecting..."}

          </span>

          <span>
            {user.username} · {user.role}
          </span>

          <button
            onClick={() => {
              clearSession();
              setUser(null);
            }}
          >
            Sign out
          </button>

        </div>

      </aside>

      <main>

        <h2 className="page-title">
          {title}
        </h2>

        <div
          aria-live="polite"
          className={
            "toast" + (toast ? " show" : "")
          }
        >
          {toast}
        </div>

        {page === "overview" && (
          <Overview tick={tick} go={go} />
        )}

        {page === "threats" && (
          <Threats tick={tick} go={go} />
        )}

        {page === "incidents" && (
          <Incidents
            tick={tick}
            initial={incId}
            role={user.role}
          />
        )}

        {page === "devices" && (
          <Devices tick={tick} />
        )}

        {page === "bruteforce" && (
          <BruteForce tick={tick} />
        )}

        {page === "ml" && (
          <MLMonitoring
            live={live}
            mlTick={mlTick}
          />
        )}

        {page === "lab" && (
          <ModelLab tick={tick} />
        )}

        {page === "reports" && (
          <Reports role={user.role} />
        )}

        {page === "audit" &&
          user.role === "admin" && (
            <Audit tick={tick} />
          )}

      </main>

    </div>
  );
}
