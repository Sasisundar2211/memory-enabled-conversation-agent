"""Web version of the memory agent.

Usage:  python3 web.py      then open http://localhost:8000
"""
import json
import mimetypes
import os
import re
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from agent import MODEL, Agent, AgentError, is_cloudflare_active, safe_user_id, warm_up

PORT = int(os.environ.get("PORT", "8000"))
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
MAX_BODY = 200_000
MAX_AUDIO_BODY = 5_000_000
agent = Agent()


def _chat_provider():
    return "cloudflare-workers-ai" if is_cloudflare_active() else "ollama"


def _elapsed_ms(started):
    return round((time.monotonic() - started) * 1000, 1)


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload, content_type="application/json", extra_headers=None, head_only=False):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    @staticmethod
    def _parse_range(range_header, file_size):
        """Parse a single HTTP byte Range header into (start, end), or return None if absent/invalid."""
        if not range_header:
            return None
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
        if not m:
            return None
        start_s, end_s = m.groups()
        if not start_s and not end_s:
            return None
        if not start_s:
            suffix = int(end_s)
            if suffix <= 0 or file_size == 0:
                return (-1, -1)
            start = max(0, file_size - suffix)
            end = file_size - 1
        elif not end_s:
            start = int(start_s)
            end = file_size - 1
        else:
            start = int(start_s)
            end = min(int(end_s), file_size - 1)
        if file_size == 0 or start < 0 or start >= file_size or start > end:
            return (-1, -1)
        return (start, end)

    def _serve_media(self, path, head_only=False):
        filename = unquote(path[len("/media/"):])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
            self._send(404, {"error": "Not found"}, head_only=head_only)
            return
        media_path = os.path.join(agent.media_dir, filename)
        if not os.path.isfile(media_path):
            self._send(404, {"error": "Not found"}, head_only=head_only)
            return
        ctype, _ = mimetypes.guess_type(media_path)
        content_type = ctype or "application/octet-stream"
        file_size = os.path.getsize(media_path)
        byte_range = self._parse_range(self.headers.get("Range"), file_size)
        if byte_range == (-1, -1):
            self.send_response(416)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if byte_range is not None:
            start, end = byte_range
            length = end - start + 1
            headers = {
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{file_size}",
            }
            if head_only:
                self.send_response(206)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(length))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                return
            with open(media_path, "rb") as f:
                f.seek(start)
                chunk = f.read(length)
            self._send(206, chunk, content_type, extra_headers=headers)
            return
        if head_only:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            return
        with open(media_path, "rb") as f:
            self._send(200, f.read(), content_type, extra_headers={"Accept-Ranges": "bytes"})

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

    def do_HEAD(self):
        path = self.path.split("?")[0]
        if path.startswith("/media/"):
            self._serve_media(path, head_only=True)
        elif path == "/":
            with open(PAGE, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8", head_only=True)
        else:
            self._send(404, {"error": "Not found"}, head_only=True)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            with open(PAGE, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/memories":
            user = parse_qs(urlparse(self.path).query).get("user", [""])[0]
            self._send(200, {"memories": agent.store.load(user), "model": MODEL})
        elif path.startswith("/api/video/"):
            job_id = unquote(path[len("/api/video/"):]).strip("/")
            if not job_id or "/" in job_id:
                self._send(404, {"error": "Not found"})
                return
            job = agent.get_video_job(job_id)
            if job is None:
                self._send(404, {"error": "Video job not found."})
                return
            self._send(200, job)
        elif path.startswith("/media/"):
            self._serve_media(path, head_only=False)
        else:
            self._send(404, {"error": "Not found"})

    def _read_audio_bytes(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise AgentError("Please provide audio data to transcribe.")
        if length > MAX_AUDIO_BODY:
            raise AgentError("Audio upload too large (max 5 MB).")
        return self.rfile.read(length)

    def do_POST(self):
        path = self.path.split("?")[0]
        started = time.monotonic()
        try:
            if path == "/api/transcribe":
                audio_bytes = self._read_audio_bytes()
                text = agent.transcribe(audio_bytes)
                self._send(200, {
                    "text": text,
                    "provider": "cloudflare-whisper",
                    "latency_ms": _elapsed_ms(started),
                })
                return
            data = self._read_json()
            user = str(data.get("user", ""))
            if path == "/api/chat":
                history = data.get("history") if isinstance(data.get("history"), list) else []
                answer, learned = agent.reply(user, history, str(data.get("message") or ""))
                self._send(200, {
                    "answer": answer,
                    "learned": learned,
                    "provider": _chat_provider(),
                    "latency_ms": _elapsed_ms(started),
                })
            elif path == "/api/auto":
                message = str(data.get("message") or "")
                history = data.get("history") if isinstance(data.get("history"), list) else []
                modality = agent.route_intent(message)
                if modality == "image":
                    result = agent.generate_image(user, message)
                    result["modality"] = "image"
                    result["user"] = safe_user_id(user)
                    result["provider"] = "cloudflare-flux"
                    result["latency_ms"] = _elapsed_ms(started)
                    self._send(200, result)
                elif modality == "video":
                    result = agent.generate_video(user, message)
                    result["modality"] = "video"
                    result["user"] = safe_user_id(user)
                    result["provider"] = "huggingface-ltx-video"
                    result["latency_ms"] = _elapsed_ms(started)
                    self._send(200, result)
                else:
                    answer, learned = agent.reply(user, history, message)
                    self._send(200, {
                        "modality": "chat",
                        "answer": answer,
                        "learned": learned,
                        "provider": _chat_provider(),
                        "latency_ms": _elapsed_ms(started),
                    })
            elif path == "/api/forget":
                agent.store.clear(user)
                self._send(200, {"ok": True})
            elif path == "/api/image":
                result = agent.generate_image(user, str(data.get("prompt") or ""))
                result["user"] = safe_user_id(user)
                result["provider"] = "cloudflare-flux"
                result["latency_ms"] = _elapsed_ms(started)
                self._send(200, result)
            elif path == "/api/video":
                result = agent.generate_video(user, str(data.get("prompt") or ""))
                result["user"] = safe_user_id(user)
                result["provider"] = "huggingface-ltx-video"
                result["latency_ms"] = _elapsed_ms(started)
                self._send(200, result)
            else:
                self._send(404, {"error": "Not found"})
        except AgentError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # last line of defence: report, never kill the server
            self.log_error("Unexpected error: %r", e)
            self._send(500, {"error": "Something went wrong on the server. Please try again."})

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if not path.startswith("/api/memories/"):
            self._send(404, {"error": "Not found"})
            return
        memory_id = unquote(path[len("/api/memories/"):]).strip("/")
        if not memory_id or "/" in memory_id:
            self._send(404, {"error": "Not found"})
            return
        try:
            user = parse_qs(parsed.query).get("user", [None])[0]
            if user is None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    data = self._read_json()
                    user = str(data.get("user", ""))
                else:
                    user = ""
            if agent.store.delete(user, memory_id):
                self._send(200, {"ok": True, "deleted": memory_id})
            else:
                self._send(404, {"error": "Memory not found"})
        except AgentError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:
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
    if not is_cloudflare_active():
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
