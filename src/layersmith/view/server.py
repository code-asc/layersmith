"""A small web server on this computer only (127.0.0.1)."""
import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_PORT = 8765
_running = {}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _local(self):
        """Only answer pages opened on this computer, not other sites pointing here."""
        return self.headers.get("Host", "") in {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}

    def _send(self, body, kind="text/html; charset=utf-8", status=200, **headers):
        body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s, path = self.server, self.path.split("?")[0]
        if not self._local():
            self._send("Open this page as http://127.0.0.1", status=403)
        elif path == "/":
            self._send(s.render(s.data, s.start, s.token), X_Frame_Options="DENY")
        elif path == "/download":
            self._send(s.render(s.data, s.start, None), Content_Disposition='attachment; filename="layersmith.html"')
        else:
            self._send("Not found", status=404)

    def do_POST(self):
        s = self.server
        size = self.headers.get("Content-Length") or "0"
        raw = self.rfile.read(min(int(size), 10_000) if size.isdecimal() else 0)
        reply = lambda d, status=200: self._send(json.dumps(d, ensure_ascii=False), "application/json", status)
        if not self._local() or not secrets.compare_digest(self.headers.get("X-Layersmith", ""), s.token):
            return reply({"error": "This page is out of date. Reload it and try again."}, 403)
        if self.path != "/add":
            return reply({"error": "Not found"}, 404)
        try:
            name = str(json.loads(raw)["name"]).strip()
        except (ValueError, KeyError, TypeError):
            return reply({"error": "Type a model name first."}, 400)
        if not re.fullmatch(r"\w[\w.-]*(/\w[\w.-]*)?", name):
            return reply({"error": "Use a Hugging Face name, like Qwen/Qwen3-0.6B."}, 400)
        try:
            with s.lock:
                item = s.load(name)
                s.data.append(item)
        except Exception as e:
            return reply({"error": f"Could not add {name}. {type(e).__name__}: {str(e).strip()[:400]}"}, 422)
        reply(item)


def serve(data, start, render, load, port=None):
    """Start the server, or give the one on this port new models. Returns (server, address)."""
    old = _running.get(DEFAULT_PORT if port is None else port)
    if old:
        old.data, old.start, old.load = data, start, load
        return old, f"http://127.0.0.1:{old.server_port}"
    server = None
    for p in [port] if port is not None else [*range(DEFAULT_PORT, DEFAULT_PORT + 20), 0]:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), _Handler)
            break
        except OSError as e:
            if port is not None:
                raise OSError(f"Port {port} is already in use. Pick another one, or leave port out and a free one is chosen.") from e
    server.daemon_threads = True
    server.data, server.start, server.render, server.load = data, start, render, load
    server.token, server.lock, server.key = secrets.token_urlsafe(24), threading.Lock(), DEFAULT_PORT if port is None else port
    _running[server.key] = server
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def stop(port=None):
    """Stop the local server on `port`, or all of them."""
    for key, s in list(_running.items()):
        if port is None or port in (key, s.server_port):
            s.shutdown()
            s.server_close()
            del _running[key]
