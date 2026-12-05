
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import defaultdict
from datetime import datetime
import json
import time

HOST = "0.0.0.0"
PORT = 8080
THRESHOLD = 5
WINDOW_SECONDS = 60

attempts = defaultdict(list)


class AuthHandler(BaseHTTPRequestHandler):

    def do_POST(self):
        if self.path != "/login":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))
        except (ValueError, json.JSONDecodeError):
            self.send_error(400, "Invalid JSON")
            return

        source_ip = self.client_address[0]
        now = time.time()

        attempts[source_ip] = [
            t for t in attempts[source_ip]
            if now - t <= WINDOW_SECONDS
        ]

        attempts[source_ip].append(now)
        count = len(attempts[source_ip])

        print(
            f"[{datetime.now()}] "
            f"LOGIN_FAILURE | Source={source_ip} "
            f"| Attempt={count}"
        )

        if count >= THRESHOLD:
            print(
                f"[LAB ALERT] Repeated failed logins "
                f"from {source_ip}: {count} attempts"
            )

        response = {
            "status": "failed",
            "message": "Invalid lab credentials",
            "attempt": count
        }

        body = json.dumps(response).encode("utf-8")

        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


server = ThreadingHTTPServer((HOST, PORT), AuthHandler)

print("=" * 55)
print("SENTINELOT CONTROLLED AUTHENTICATION TEST")
print("=" * 55)
print(f"Listening on {HOST}:{PORT}")
print(f"Alert threshold: {THRESHOLD} failures")
print("Waiting for laboratory test requests...")
print("Press CTRL+C to stop.")

try:
    server.serve_forever()
except KeyboardInterrupt:
    print("\nServer stopped.")
finally:
    server.server_close()
