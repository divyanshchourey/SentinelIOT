import { useEffect, useState, useRef } from "react";
import { api } from "./api";

type Contribution = { feature: string; value: number; shap_value: number };
type Prediction = { event_id: string; batch_id: string; timestamp: string; window: number; window_size: number; feature_file: string; predicted_class: string; confidence: number; anomaly_score: number; anomaly_threshold: number; is_anomaly: boolean; model_agreement: string; review_status: string; shap_explanation: Contribution[] };
type Summary = { period_hours: number; total_predictions: number; total_batches: number; xgboost_suspicious: number; isolation_forest_anomalies: number; both_suspicious: number; both_benign: number; model_disagreements: number; average_confidence: number; average_anomaly_score?: number | null; class_distribution: Record<string, number>; model_agreement: Record<string, number>; top_shap_features: {feature: string; mean_absolute_shap: number; appearances: number}[] };
const classes = ["Benign", "DDoS", "DoS", "Mirai", "Reconnaissance", "Spoofing", "Web-based", "BruteForce"];
const agreements = ["Both suspicious", "XGBoost only", "Isolation Forest only", "Both benign"];
const colors = ["#e87979", "#5799d9", "#a78bfa", "#38a879"];
const pct = (n: number) => `${(n * 100).toFixed(2)}%`;
const date = (s: string) => new Date(s).toLocaleString();
function useRequest<T>(path: string | null, refresh: number) {
  const [state, setState] = useState<{data: T | null; error: string; loading: boolean}>({data:null,error:"",loading:true});
  const previousPath = useRef<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    const samePath = previousPath.current === path;
    previousPath.current = path;

    setState(old => ({data: samePath ? old.data : null, error:"", loading:!!path}));
    if (!path) {
      setState({data:null,error:"",loading:false});
      return () => { active = false; controller.abort(); };
    }

    api(path, { signal: controller.signal })
      .then(data => {
        if (active) setState({data,error:"",loading:false});
      })
      .catch(error => {
        if (!active || controller.signal.aborted || error?.name === "AbortError") return;
        setState(old => ({...old,error:String(error?.message || error),loading:false}));
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [path, refresh]);

  return state;
}
function Bars({items}: {items: {name:string; value:number; label?:string}[]}) {
  const max = Math.max(0, ...items.map(x=>x.value));
  return <div className="ml-bars">{items.map(x=><div key={x.name}><div className="ml-bar-label"><span>{x.name}</span><b>{x.label ?? x.value}</b></div><div className="ml-track"><i style={{width:`${max ? x.value/max*100 : 0}%`}}/></div></div>)}</div>;
}
function Agreement({summary:s}: {summary:Summary}) {
  const total = agreements.reduce((n,k)=>n+(s.model_agreement[k]||0),0);
  let offset=0;
  return <div className="ml-agreement"><svg viewBox="0 0 120 120" role="img" aria-label="Model agreement distribution"><circle cx="60" cy="60" r="45" fill="none" stroke="var(--line)" strokeWidth="15"/>{agreements.map((k,i)=>{const length=total?(s.model_agreement[k]||0)/total*100:0;const start=offset;offset+=length;return <circle key={k} cx="60" cy="60" r="45" pathLength="100" fill="none" stroke={colors[i]} strokeWidth="15" strokeDasharray={`${length} ${100-length}`} strokeDashoffset={-start} transform="rotate(-90 60 60)"/>;})}<text x="60" y="60" textAnchor="middle" fill="currentColor" fontSize="20" fontWeight="bold">{total}</text><text x="60" y="74" textAnchor="middle" fill="var(--muted)" fontSize="9">windows</text></svg><div className="ml-legend">{agreements.map((k,i)=><div key={k}><span style={{background:colors[i]}}/><label>{k}</label><b>{s.model_agreement[k]||0}</b></div>)}</div></div>;
}
function Details({id, close, refresh}: {id:string; close:()=>void; refresh:number}) {
  const {data:p,error,loading}=useRequest<Prediction>(`/ml-predictions/${encodeURIComponent(id)}`,refresh);
  const max=Math.max(0,...(p?.shap_explanation||[]).map(x=>Math.abs(x.shap_value)));
  return <section className="panel ml-details"><div className="row"><h2>Prediction details</h2><button className="ml-button" onClick={close}>Close</button></div>{loading&&<p role="status">Loading details…</p>}{error&&<p className="err" role="alert">{error}</p>}{p&&<><p className="muted ml-id">{p.event_id} · {date(p.timestamp)}</p><div className="ml-kpis">{[["Predicted class",p.predicted_class],["Model confidence",pct(p.confidence)],["Anomaly score",p.anomaly_score.toFixed(6)],["Threshold",p.anomaly_threshold.toFixed(6)]].map(([k,v])=><div key={k}><span>{k}</span><b>{v}</b></div>)}</div><p>{p.model_agreement} · {p.review_status}</p><p className="muted">Isolation Forest: {p.is_anomaly?"flagged as anomalous":"not flagged"}. Scores below the threshold are flagged.</p><p className="muted ml-id">Batch: {p.batch_id} · Window {p.window} ({p.window_size} packets) · {p.feature_file}</p><h3>SHAP contributions for predicted class</h3><p className="muted">Positive values support the predicted class; negative values oppose it. Contributions are not probabilities.</p>{!p.shap_explanation?.length&&<p className="empty">No stored explanation.</p>}{(p.shap_explanation||[]).map((x,i)=><div className="ml-shap-row" key={`${x.feature}-${i}`}><span>{x.feature}<small>Value: {x.value.toPrecision(5)}</small></span><div className="ml-diverge"><i className={x.shap_value>=0?"positive":"negative"} style={{width:`${max?Math.abs(x.shap_value)/max*50:0}%`}}/></div><b>{x.shap_value>0?"+":""}{x.shap_value.toFixed(4)}</b></div>)}<p className="banner">Experimental prediction — not a confirmed attack.</p></>}</section>;
}
export function MLMonitoring({live, mlTick}: {live:boolean; mlTick:number}) {
  const [refresh,setRefresh]=useState(0);
  const [liveRefresh,setLiveRefresh]=useState(0);
  // Coalesce bursts of WebSocket events into one dashboard refresh.
  useEffect(() => {
    if (!live || !mlTick) return;
    const timer = window.setTimeout(() => setLiveRefresh(value => value + 1), 400);
    return () => window.clearTimeout(timer);
  }, [live, mlTick]);
  const [category,setCategory]=useState("");const [agreement,setAgreement]=useState("");const [search,setSearch]=useState("");const [limit,setLimit]=useState(100);const [selected,setSelected]=useState<string|null>(null);
  const query=new URLSearchParams({limit:String(limit)});if(category)query.set("predicted_class",category);if(agreement)query.set("model_agreement",agreement);
  const requestVersion=refresh+liveRefresh;const summary=useRequest<Summary>("/ml-summary",requestVersion);const history=useRequest<Prediction[]>(`/ml-predictions?${query}`,requestVersion);
  const s=summary.data;const rows=(history.data||[]).filter(p=>`${p.event_id} ${p.batch_id} ${p.predicted_class} ${p.model_agreement} ${p.feature_file}`.toLowerCase().includes(search.trim().toLowerCase()));
  return <div className="ml-monitor"><div className="row ml-heading"><div><h2>Hybrid intelligence</h2><p className="muted">XGBoost + Isolation Forest · Database-backed monitoring</p><p className="muted" role="status"><span className={"dot"+(live?" on":"")}/> {live?"Live updates connected":"Reconnecting — manual refresh available"}</p></div><button className="ml-button" onClick={()=>setRefresh(n=>n+1)}>Refresh data</button></div><p className="banner"><strong>Experimental monitoring.</strong> Predictions are not confirmed attacks. Automatic ML alerts are disabled.</p>{summary.loading&&<p role="status">Loading analytics…</p>}{summary.error&&<p role="alert" className="err">Analytics: {summary.error} {summary.data?"(Showing previous values)":""}</p>}{s&&<><p className="muted">Analytics · Last {s.period_hours} hours · All classes</p><div className="ml-kpis">{[["Total predictions",s.total_predictions],["XGBoost suspicious",s.xgboost_suspicious],["Isolation Forest anomalies",s.isolation_forest_anomalies],["Both suspicious",s.both_suspicious],["Average confidence",s.total_predictions?pct(s.average_confidence):"—"],["Processed batches",s.total_batches]].map(([k,v])=><div key={k}><span>{k}</span><b>{v}</b></div>)}</div><div className="ml-charts"><section className="panel"><h2>XGBoost classification</h2><Bars items={classes.map(name=>({name,value:s.class_distribution[name]||0}))}/></section><section className="panel"><h2>Hybrid model agreement</h2><Agreement summary={s}/><p className="muted">{s.model_disagreements} disagreements. Agreement is not detection accuracy.</p></section></div><section className="panel"><h2>Top stored SHAP contributions</h2><p className="muted">Mean absolute contribution when a feature appears in stored explanations; not global feature importance.</p>{s.top_shap_features.length?<Bars items={s.top_shap_features.map(x=>({name:x.feature,value:x.mean_absolute_shap,label:`${x.mean_absolute_shap.toFixed(3)} · ${x.appearances} appearances`}))}/>:<p className="empty">No stored contributions in this period.</p>}</section></>}
  <section className="panel"><h2>Prediction history</h2><p className="muted">Latest matching records across all dates. Search applies to the loaded records only.</p><div className="bar-row ml-filters"><label>Class<select value={category} onChange={e=>{setCategory(e.target.value);setSelected(null);}}><option value="">All classes</option>{classes.map(k=><option key={k}>{k}</option>)}</select></label><label>Agreement<select value={agreement} onChange={e=>{setAgreement(e.target.value);setSelected(null);}}><option value="">All agreements</option>{agreements.map(k=><option key={k}>{k}</option>)}</select></label><label>Limit<select value={limit} onChange={e=>setLimit(Number(e.target.value))}>{[50,100,200,500].map(n=><option key={n}>{n}</option>)}</select></label><label>Search<input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Class, batch or event ID"/></label></div>{history.loading&&!history.data?<p role="status">Loading predictions…</p>:history.error&&!history.data?<p role="alert" className="err">{history.error}</p>:!rows.length?<p className="empty">No matching predictions.</p>:<><p className="muted">{history.loading?"Updating… ":""}{history.error?"Refresh failed; showing previous records. ":""}Showing {rows.length} of {history.data?.length} loaded records</p><div className="overflow"><table><thead><tr><th>Time</th><th>Class</th><th>Confidence</th><th>Anomaly score</th><th>Agreement</th><th>Details</th></tr></thead><tbody>{rows.map(p=><tr key={p.event_id}><td>{date(p.timestamp)}</td><td>{p.predicted_class}</td><td>{pct(p.confidence)}</td><td>{p.anomaly_score.toFixed(4)}</td><td>{p.model_agreement}</td><td><button className="link" onClick={()=>setSelected(p.event_id)}>View SHAP</button></td></tr>)}</tbody></table></div></>}</section>{selected&&<Details key={selected} id={selected} close={()=>setSelected(null)} refresh={refresh}/>}</div>;
}
