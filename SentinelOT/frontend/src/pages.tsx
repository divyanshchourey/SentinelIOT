import { useEffect, useState, FormEvent } from "react";
import { api, login } from "./api";

type J = any;
export const when = (s: string) => new Date(s).toLocaleString();
const dur = (sec: number | null) => sec == null ? "No resolved incidents yet" : sec < 90 ? `${Math.round(sec)} s` : sec < 5400 ? `${Math.round(sec / 60)} min` : `${(sec / 3600).toFixed(1)} h`;

function useLoad(path: string, tick: number, init: J = null): [J, string] {
  const [d, setD] = useState<J>(init);
  const [err, setErr] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setErr("");

    api(path, { signal: controller.signal })
      .then(value => {
        if (active) setD(value);
      })
      .catch(error => {
        if (!active || controller.signal.aborted || error?.name === "AbortError") return;
        setErr(error instanceof Error ? error.message : String(error));
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [path, tick]);

  return [d, err];
}
const Sev = ({ s }: { s: string }) => <span className={`pill ${s}`}>{s}</span>;

export function Login({ onDone }: { onDone: () => void }) {
  const [u, setU] = useState(""); const [p, setP] = useState(""); const [err, setErr] = useState(""); const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setBusy(true); setErr("");
    try { await login(u, p); onDone(); } catch (x: any) { setErr(x.message); } finally { setBusy(false); }
  };
  return (
    <div className="login">
      <form onSubmit={submit}>
        <h1>SentinelOT</h1>
        <p className="muted">Sign in to the security console for your lab network.</p>
        <label>Username<input value={u} onChange={e => setU(e.target.value)} autoFocus autoComplete="username" /></label>
        <label>Password<input type="password" value={p} onChange={e => setP(e.target.value)} autoComplete="current-password" /></label>
        {err && <p role="alert" className="err">{err}</p>}
        <button className="primary" disabled={busy || !u || !p}>{busy ? "Signing in…" : "Sign in"}</button>
      </form>
    </div>);
}

function Hourly({ data }: { data: number[] }) {
  const max = Math.max(1, ...data), w = 480 / 24;
  return (
    <svg viewBox="0 0 480 140" className="chart" role="img" aria-label={`Alerts per hour for the last 24 hours. Peak ${Math.max(...data)} in one hour.`}>
      {data.map((v, i) => <rect key={i} x={i * w + 2} width={w - 4} rx="2"
        y={115 - Math.max(v ? 4 : 1.5, (v / max) * 105)} height={Math.max(v ? 4 : 1.5, (v / max) * 105)} className={v ? "bar-on" : "bar-off"} />)}
      <text x="2" y="134" className="axis">24 h ago</text><text x="478" y="134" textAnchor="end" className="axis">now</text>
    </svg>);
}

export function Overview({ tick, go }: { tick: number; go: (p: string, id?: string) => void }) {
  const [o, err] = useLoad("/overview", tick); const [inc] = useLoad("/incidents?status=open", tick, []);
  if (err) return <p className="err">{err}</p>; if (!o) return <p className="muted">Loading…</p>;
  const sev = o.severity || {};
  return (<>
    <div className="kpis">
      <div><b>{o.devices_online}<small> / {o.devices_total}</small></b><span>devices online</span></div>
      <div><b>{o.open_incidents}</b><span>unresolved incidents</span></div>
      <div><b>{o.alerts_24h}</b><span>alerts in 24 hours</span></div>
      <div><b className="kpi-sm">{dur(o.mttr_seconds)}</b><span>average time to resolve</span></div>
    </div>
    <section className="panel"><h2>Alerts per hour</h2><Hourly data={o.hourly} />
      <p className="muted">High {sev.high || 0} · Medium {sev.medium || 0} · Low {sev.low || 0} in the last 24 hours.</p></section>
    <div className="two">
      <section className="panel"><h2>Devices with most alerts</h2>
        {o.top_devices.length === 0 ? <p className="empty">No alerts in the last 24 hours.</p> :
          <ul className="list">{o.top_devices.map(([d, n]: [string, number]) => <li key={d}><span>{d}</span><b>{n}</b></li>)}</ul>}</section>
      <section className="panel"><h2>Open incidents</h2>
        {inc.length === 0 ? <p className="empty">Nothing needs attention.</p> :
          <ul className="list">{inc.slice(0, 5).map((i: J) => <li key={i.id}><button className="link" onClick={() => go("incidents", i.id)}>{i.title}</button><Sev s={i.severity} /></li>)}</ul>}</section>
    </div></>);
}

export function Threats({ tick, go }: { tick: number; go: (p: string, id?: string) => void }) {
  const [sev, setSev] = useState(""); const [open, setOpen] = useState("");
  const [rows, err] = useLoad(`/alerts?limit=200${sev ? `&severity=${sev}` : ""}`, tick, []);
  return (<>
    <div className="bar-row"><label>Severity <select value={sev} onChange={e => setSev(e.target.value)}>
      <option value="">All</option><option value="high">High</option><option value="medium">Medium</option><option value="low">Low</option></select></label></div>
    {err && <p className="err">{err}</p>}
    {rows.length === 0 ? <p className="empty">No alerts yet. Start the collector in detect mode, then change a device's publish rate.</p> :
      <div className="overflow"><table><thead><tr><th>Time</th><th>Device</th><th>Severity</th><th>Model</th><th>Score</th><th>Incident</th></tr></thead><tbody>
        {rows.map((a: J) => { const f = Object.entries(a.explanation as Record<string, J>).slice(0, 4); const mz = Math.max(1, ...f.map(([, x]) => Math.abs(x.z)));
          return [<tr key={a.event_id} className="click" onClick={() => setOpen(open === a.event_id ? "" : a.event_id)}>
            <td>{when(a.ts)}</td><td>{a.device_id}</td><td><Sev s={a.severity} /></td><td>{a.model_name}</td><td>{a.score.toFixed(3)}</td>
            <td><button className="link" onClick={e => { e.stopPropagation(); go("incidents", a.incident_id); }}>{a.incident_id}</button></td></tr>,
          open === a.event_id && <tr key={a.event_id + "x"}><td colSpan={6}><div className="why">
            <p className="muted">Features that differ most from this device's baseline. Lower score means more unusual. An anomaly does not confirm an attack.</p>
            {f.map(([k, x]) => <div key={k}><span>{k}</span><span className="meter"><i style={{ width: `${Math.min(100, Math.abs(x.z) / mz * 100)}%` }} /></span>
              <span className="muted">{x.value} vs baseline {x.baseline_mean} (z = {x.z})</span></div>)}</div></td></tr>];
        })}</tbody></table></div>}
  </>);
}

export function Incidents({ tick, initial, role }: { tick: number; initial: string | null; role: string }) {
  const [filter, setFilter] = useState("active"); const [sel, setSel] = useState<string | null>(initial); const [n, setN] = useState(0); const [text, setText] = useState(""); const [err, setErr] = useState("");
  const [all] = useLoad("/incidents", tick + n, []); const [d] = useLoad(sel ? `/incidents/${sel}` : "/health", tick + n);
  const can = role !== "viewer"; const list = all.filter((i: J) => filter === "all" || (filter === "active" ? i.status !== "resolved" : i.status === filter));
  const act = async (fn: () => Promise<unknown>) => { try { await fn(); setErr(""); setN(x => x + 1); } catch (e: any) { setErr(e.message); } };
  const patch = (b: object) => act(() => api(`/incidents/${sel}`, { method: "PATCH", body: b }));
  const dl = () => act(async () => { const r: Response = await api(`/incidents/${sel}/report`, { raw: true }); const a = document.createElement("a"); a.href = URL.createObjectURL(await r.blob()); a.download = `incident-${sel}.md`; a.click(); });
  const me = JSON.parse(sessionStorage.getItem("usr") || "{}").username;
  return (
    <div className="split">
      <div>
        <div className="bar-row"><select aria-label="Filter incidents" value={filter} onChange={e => setFilter(e.target.value)}>
          <option value="active">Unresolved</option><option value="open">Open</option><option value="investigating">Investigating</option><option value="resolved">Resolved</option><option value="all">All</option></select></div>
        {list.length === 0 ? <p className="empty">No incidents in this view.</p> : <ul className="cards">{list.map((i: J) =>
          <li key={i.id}><button className={"card" + (sel === i.id ? " on" : "")} onClick={() => setSel(i.id)}>
            <span className="row"><b>{i.title}</b><Sev s={i.severity} /></span>
            <span className="muted">{i.status} · {i.alert_count} alerts · {i.assignee || "unassigned"}</span></button></li>)}</ul>}
      </div>
      <div>
        {!sel || !d?.incident ? <p className="empty">Select an incident to investigate it.</p> : <section className="panel">
          <div className="row"><h2>{d.incident.title}</h2><Sev s={d.incident.severity} /></div>
          <p className="muted">Opened {when(d.incident.created_at)} · {d.alerts.length} alerts{d.incident.resolved_at ? ` · resolved ${when(d.incident.resolved_at)}` : ""}</p>
          {err && <p role="alert" className="err">{err}</p>}
          <div className="bar-row">
            <label>Status <select disabled={!can} value={d.incident.status} onChange={e => patch({ status: e.target.value })}>
              <option value="open">Open</option><option value="investigating">Investigating</option><option value="resolved">Resolved</option></select></label>
            <span>Assignee: <b>{d.incident.assignee || "nobody"}</b></span>
            {can && d.incident.assignee !== me && <button onClick={() => patch({ assignee: me })}>Assign to me</button>}
            <button onClick={dl}>Download report</button></div>
          <h3>Evidence</h3>
          <ul className="list">{d.alerts.slice(0, 8).map((a: J) => { const t = Object.entries(a.explanation as Record<string, J>)[0];
            return <li key={a.event_id}><span>{when(a.ts)} · {a.model_name}{t ? ` · ${t[0]} z=${t[1].z}` : ""}</span><Sev s={a.severity} /></li>; })}</ul>
          <h3>Notes</h3>
          {d.notes.length === 0 && <p className="muted">No notes yet.</p>}
          <ul className="list">{d.notes.map((x: J) => <li key={x.id}><span><b>{x.author}</b> · {when(x.ts)}<br />{x.text}</span></li>)}</ul>
          {can ? <div className="note"><textarea rows={2} value={text} onChange={e => setText(e.target.value)} placeholder="What did you check, and what did you find?" />
            <button className="primary" disabled={!text.trim()} onClick={() => act(async () => { await api(`/incidents/${sel}/notes`, { method: "POST", body: { text } }); setText(""); })}>Add note</button></div>
            : <p className="muted">Viewers can read incidents but not change them.</p>}
          <h3>Timeline</h3>
          <ul className="list">{d.history.map((h: J) => <li key={h.id}><span>{when(h.ts)} · {h.actor}: {h.action.replace("_", " ")} {h.detail}</span></li>)}</ul>
        </section>}
      </div>
    </div>);
}

export function Devices({ tick }: { tick: number }) {
  const [rows, err] = useLoad("/devices", tick, []);
  if (err) return <p className="err">{err}</p>;
  const liveSensors = rows.filter((d: J) => d.temperature_c != null || d.humidity_percent != null);
  return rows.length === 0 ? <p className="empty">No devices yet. Start the collector in detect mode or connect an MQTT sensor device.</p> :
    <>
      {liveSensors.length > 0 && (
        <div className="kpis" style={{ marginBottom: 16 }}>
          {liveSensors.map((d: J) => {
            const on = Date.now() - new Date(d.last_seen).getTime() < 20000;
            return (
              <section className="panel" key={d.device_id} style={{ padding: "14px 16px" }}>
                <div className="row" style={{ marginBottom: 8 }}>
                  <strong>{d.device_id}</strong>
                  <span><span className={"dot" + (on ? " on" : "")} /> {on ? "Live" : "Offline"}</span>
                </div>
                <div className="kpis">
                  <div><b>{d.temperature_c != null ? `${Number(d.temperature_c).toFixed(1)} °C` : "—"}</b><span>Temperature</span></div>
                  <div><b>{d.humidity_percent != null ? `${Number(d.humidity_percent).toFixed(1)} %` : "—"}</b><span>Humidity</span></div>
                  <div><b>{d.message_count ?? "—"}</b><span>Message count</span></div>
                </div>
                <p className="muted" style={{ marginTop: 8, marginBottom: 0 }}>
                  {d.topic ? `Topic: ${d.topic} · ` : ""}{d.test_mode ? "Test mode · " : ""}Updated {when(d.last_seen)}
                </p>
              </section>
            );
          })}
        </div>
      )}
      <div className="overflow"><table><thead><tr><th>Device</th><th>Status</th><th>Temperature</th><th>Humidity</th><th>Messages</th><th>Mode</th><th>Last seen</th><th>Messages/s</th><th>Bytes/s</th><th>Open incidents</th></tr></thead><tbody>
        {rows.map((d: J) => { const on = Date.now() - new Date(d.last_seen).getTime() < 20000;
          return <tr key={d.device_id}>
            <td>{d.device_id}</td>
            <td><span className={"dot" + (on ? " on" : "")} /> {on ? "Online" : "Offline"}</td>
            <td>{d.temperature_c != null ? `${Number(d.temperature_c).toFixed(1)} °C` : "—"}</td>
            <td>{d.humidity_percent != null ? `${Number(d.humidity_percent).toFixed(1)} %` : "—"}</td>
            <td>{d.message_count ?? "—"}</td>
            <td>{d.test_mode == null ? "—" : d.test_mode ? "Test" : "Normal"}</td>
            <td>{when(d.last_seen)}</td>
            <td>{d.msg_rate.toFixed(2)}</td>
            <td>{d.bytes_rate.toFixed(0)}</td>
            <td>{d.open_incidents}</td>
          </tr>; })}</tbody></table></div>
    </>;
}

export function ModelLab({ tick }: { tick: number }) {
  const [runs, err] = useLoad("/benchmarks", tick, []);
  return (<>
    <p className="banner">Benchmark results come from a labelled dataset evaluated offline. They are not live traffic and not live attacks.</p>
    {err && <p className="err">{err}</p>}
    {runs.length === 0 ? <p className="empty">No runs yet. Run <code>python ai/train_benchmark.py --demo --push</code> from the project root.</p> :
      runs.slice(0, 2).map((r: J) => { const m = r.metrics; return (
        <section className="panel" key={r.id}>
          <h2>{r.name}</h2><p className="muted">{r.dataset} · {when(r.ts)}</p>
          <div className="kpis"><div><b>{r.macro_f1.toFixed(3)}</b><span>XGBoost macro F1</span></div><div><b>{r.baseline_f1.toFixed(3)}</b><span>Logistic regression baseline</span></div>
            <div><b>{r.ms_per_record.toFixed(3)}</b><span>ms per record</span></div></div>
          <h3>Per-class results</h3>
          <div className="overflow"><table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Records</th></tr></thead><tbody>
            {m.classes.map((c: string) => <tr key={c}><td>{c}</td><td>{m.per_class[c].precision.toFixed(3)}</td><td>{m.per_class[c].recall.toFixed(3)}</td><td>{m.per_class[c]["f1-score"].toFixed(3)}</td><td>{m.per_class[c].support}</td></tr>)}</tbody></table></div>
          <h3>Confusion matrix (rows are true classes)</h3>
          <div className="cm" style={{ gridTemplateColumns: `90px repeat(${m.classes.length}, 1fr)` }}>
            <span />{m.classes.map((c: string) => <span key={c} className="muted">{c}</span>)}
            {m.confusion.map((row: number[], i: number) => { const s = row.reduce((a, b) => a + b, 0) || 1;
              return [<span key={"l" + i} className="muted">{m.classes[i]}</span>, ...row.map((v, j) =>
                <span key={i + "-" + j} className="cell" style={{ background: `color-mix(in srgb, var(--accent) ${Math.round(v / s * 100)}%, transparent)` }}>{v}</span>)]; })}</div>
          <h3>Features that drive predictions (SHAP)</h3>
          {m.top_shap.map(([n, v]: [string, number]) => <div className="why" key={n}><div><span>{n}</span>
            <span className="meter"><i style={{ width: `${v / m.top_shap[0][1] * 100}%` }} /></span><span className="muted">{v.toFixed(3)}</span></div></div>)}
        </section>); })}</>);
}

export function Audit({ tick }: { tick: number }) {
  const [rows, err] = useLoad("/audit", tick, []);
  if (err) return <p className="err">{err}</p>;
  return rows.length === 0 ? <p className="empty">No actions recorded yet.</p> :
    <div className="overflow"><table><thead><tr><th>Time</th><th>User</th><th>Action</th><th>Target</th><th>Detail</th></tr></thead><tbody>
      {rows.map((r: J) => <tr key={r.id}><td>{when(r.ts)}</td><td>{r.actor}</td><td>{r.action.replace("_", " ")}</td><td>{r.target}</td><td>{r.detail}</td></tr>)}</tbody></table></div>;
}


export function BruteForce({ tick }: { tick: number }) {
  const [rows, err] = useLoad("/bruteforce-alerts?limit=200", tick, []);
  if (err) return <p className="err">{err}</p>;
  return (<>
    <p className="banner">Independent rule-based authentication detector. These alerts are separate from CICIoT2023 model predictions.</p>
    {rows.length === 0 ? <p className="empty">No BruteForce alerts recorded yet. Run the authorized lab detector and send an alert to the backend.</p> :
      <div className="overflow"><table><thead><tr><th>Time</th><th>Source IP</th><th>Destination IP</th><th>Failures</th><th>Window</th><th>Severity</th><th>Incident</th></tr></thead>
      <tbody>{rows.map((a: J) => <tr key={a.event_id}>
        <td>{when(a.ts)}</td><td>{a.source_ip}</td><td>{a.destination_ip}</td>
        <td>{a.failed_attempts} / {a.threshold}</td><td>{a.window_seconds}s</td>
        <td><Sev s={a.severity} /></td><td>{a.incident_id}</td>
      </tr>)}</tbody></table></div>}
  </>);
}
