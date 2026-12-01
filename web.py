"""Web version of the memory agent.

Usage:  python3 web.py      then open http://localhost:8000
"""
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from agent import MODEL, Agent, AgentError, warm_up

PORT = int(os.environ.get("PORT", "8000"))
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
MAX_BODY = 200_000
agent = Agent()


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise AgentError("Request too large.")
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise AgentError("Invalid request.")
        if not isinstance(data, dict):
            raise AgentError("Invalid request.")
        return data

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            with open(PAGE, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/memories":
            user = parse_qs(urlparse(self.path).query).get("user", [""])[0]
            self._send(200, {"memories": agent.store.load(user), "model": MODEL})
        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self):
        try:
            data = self._read_json()
            user = str(data.get("user", ""))
            if self.path == "/api/chat":
                history = data.get("history") if isinstance(data.get("history"), list) else []
                answer, learned = agent.reply(user, history, str(data.get("message") or ""))
                self._send(200, {"answer": answer, "learned": learned})
            elif self.path == "/api/forget":
                agent.store.clear(user)
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "Not found"})
        except AgentError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # last line of defence: report, never kill the server
            self.log_error("Unexpected error: %r", e)
            self._send(500, {"error": "Something went wrong on the server. Please try again."})

    def log_message(self, fmt, *args):  # keep the terminal quiet except for errors
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"Port {PORT} is busy. Close the other program or run:  PORT=8001 python3 web.py")
    warm_up()
    url = f"http://localhost:{PORT}"
    print(f"Memory agent running at {url}  (model: {MODEL})\nPress Ctrl+C to stop.")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
