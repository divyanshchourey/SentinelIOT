"""Push alerts from the independent live detector JSON report to SentinelOT API."""
import argparse, json, os, uuid
from pathlib import Path
import requests

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="live_bruteforce_alerts.json")
    ap.add_argument("--api", default=os.getenv("SENTINELOT_API", "http://127.0.0.1:8000"))
    ap.add_argument("--key", default=os.getenv("INGEST_KEY", "change-me"))
    ap.add_argument("--destination-ip", default="192.168.29.134")
    args=ap.parse_args()
    data=json.loads(Path(args.file).read_text(encoding="utf-8"))
    alerts=data.get("alerts", [])
    if not alerts:
        print("No new BruteForce alerts found in report.")
        return
    sent=0
    for a in alerts:
        event_id=f"bf-{uuid.uuid4().hex}"
        payload={
            "event_id":event_id,
            "ts":a.get("timestamp"),
            "source_ip":a["source_ip"],
            "destination_ip":a.get("server_ip") or args.destination_ip,
            "failed_attempts":int(a["failed_attempts"]),
            "threshold":int(a.get("threshold",5)),
            "window_seconds":int(a.get("window_seconds",60)),
            "severity":str(a.get("severity","high")).lower(),
            "detector":"independent_bruteforce"
        }
        r=requests.post(
            args.api.rstrip("/")+"/events/bruteforce",
            json=payload, headers={"x-api-key":args.key}, timeout=10
        )
        r.raise_for_status()
        print(r.json())
        sent += 1
    print(f"Submitted {sent} alert(s).")

if __name__=="__main__":
    main()
