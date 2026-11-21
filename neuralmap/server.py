"""Atlas server: static web app + JSON API + Server-Sent Events (stdlib only, no torch)."""
from __future__ import annotations

import errno
import gzip
import getpass
import hmac
import json
import logging
import os
import queue
import re
import socket
import threading
import time
from collections import deque
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .protocol import clean
from .census.schema import ARRAYS, CensusReader

log = logging.getLogger("neuralmap")

_LOOPBACK = {"127.0.0.1", "localhost"}
_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".json": "application/json", ".png": "image/png", ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
_QUIET_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)
_BIND_RETRY = {errno.EADDRINUSE, errno.EACCES, 10048, 10013}
_COOKIE = "nm_token"
# Host headers a tokenless (loopback) server answers; anything else is refused (DNS rebinding).
_LOOPBACK_HOST = re.compile(r"(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?", re.IGNORECASE)
_PING_EVERY = 15.0


def _dumps(obj) -> str:
    return json.dumps(clean(obj), allow_nan=False)


class MemorySource:
    """Thread-safe in-memory run state, used live during training."""
    live = True

    def __init__(self, meta: dict | None = None):
        self._lock = threading.Lock()
        self._meta = dict(meta or {})
        self._graph = None
        self._frames: list[dict] = []
        self._topk: dict = {}
        self._roles: dict = {}

    def finish(self) -> None:
        """Training is over: /api/meta and the SSE hello report live=false from now on."""
        self.live = False

    def set_graph(self, g: dict) -> None:
        with self._lock:
            self._graph = g

    def add_frame(self, f: dict) -> None:
        with self._lock:
            self._frames.append(dict(f))

    def set_topk(self, d: dict) -> None:
        with self._lock:
            self._topk = d

    def set_roles(self, d: dict) -> None:
        with self._lock:
            self._roles = d

    def set_meta(self, d: dict) -> None:
        with self._lock:
            self._meta = dict(d)

    def get_meta(self) -> dict:
        with self._lock:
            return dict(self._meta)

    def get_graph(self) -> dict | None:
        with self._lock:
            return self._graph

    def get_frames(self, start: int = 0) -> list[dict]:
        with self._lock:
            return self._frames[start:]

    def get_topk(self) -> dict:
        with self._lock:
            return self._topk

    def get_roles(self) -> dict:
        with self._lock:
            return self._roles


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # on Windows SO_REUSEADDR would let two servers share a port
    allow_reuse_address = os.name != "nt"


class _Handler(BaseHTTPRequestHandler):
    atlas: "AtlasServer"
    protocol_version = "HTTP/1.1"
    timeout = 30  # socket timeout for ordinary requests (cleared for SSE)

    def log_message(self, *args):  # silence request logging
        pass

    def handle(self):
        try:
            super().handle()
        except _QUIET_ERRORS:
            pass

    _cookie_token: str | None = None
    _headers_sent = False

    def end_headers(self):
        self._headers_sent = True
        super().end_headers()

    def _common_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        if self._cookie_token is not None:
            self.send_header("Set-Cookie", f"{_COOKIE}={quote(self._cookie_token, safe='')}; HttpOnly; SameSite=Strict; Path=/")

    def _send(self, code: int, body: bytes, ctype: str, api: bool = False, headers=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self._common_headers()
        self.send_header("Content-Length", str(len(body)))
        if api:
            self.send_header("Cache-Control", "no-store")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, _dumps(obj).encode(), "application/json", api=True)

    def do_GET(self):
        try:
            self._route()
        except _QUIET_ERRORS:
            self.close_connection = True
        except Exception:
            log.exception("atlas request failed: %s", self.path)
            self.close_connection = True
            if not self._headers_sent:
                try:
                    self._json(500, {"error": "internal error"})
                except Exception:
                    pass

    def _authorized(self, qs) -> bool:
        tok = self.atlas.token
        if tok is None:
            # no token means a loopback bind; a rebound hostname still reaches it, so check Host
            return _LOOPBACK_HOST.fullmatch(self.headers.get("Host", "").strip()) is not None
        want = tok.encode()
        q = qs.get("token", [None])[0]
        if q is not None and hmac.compare_digest(q.encode(), want):
            self._cookie_token = tok
            return True
        try:
            c = SimpleCookie(self.headers.get("Cookie", ""))
            if _COOKIE in c and hmac.compare_digest(unquote(c[_COOKIE].value).encode(), want):
                return True
        except Exception:
            pass
        return False

    def _route(self):
        atlas = self.atlas
        parts = urlsplit(self.path)
        qs = parse_qs(parts.query)
        path = unquote(parts.path)
        if not self._authorized(qs):
            return self._json(403, {"error": "forbidden"})
        src = atlas.source
        if path.startswith("/api/"):
            run_dir = (getattr(src, "run_dir", None) or getattr(atlas, "census_run_dir", None)
                       or getattr(src, "census_run_dir", None))
            if path == "/api/census":
                p = Path(run_dir) / "census" / "index.json" if run_dir is not None else None
                if p is None or not p.is_file():
                    return self._json(404, {"error": "no census"})
                return self._send(200, p.read_bytes(), "application/json", api=True)
            if path.startswith("/api/census/"):
                return self._census(run_dir, path)
            if path.startswith("/api/probe/"):
                return self._probe(run_dir, path)
            if path == "/api/meta":
                return self._json(200, {**src.get_meta(), "live": src.live})
            if path == "/api/graph":
                g = src.get_graph()
                if g is None:
                    return self._json(404, {"error": "no graph yet"})
                return self._json(200, g)
            if path == "/api/frames":
                try:
                    start = max(0, int(qs.get("from", ["0"])[0]))
                except ValueError:
                    return self._json(400, {"error": "bad from"})
                return self._json(200, src.get_frames(start))
            if path == "/api/topk":
                return self._json(200, src.get_topk())
            if path == "/api/roles":
                return self._json(200, src.get_roles())
            if path == "/api/annotations":
                run_dir = (getattr(src, "run_dir", None) or getattr(atlas, "census_run_dir", None))
                if run_dir is None:
                    return self._json(404, {"error": "no run directory"})
                from .agent.annotations import AnnotationStore
                return self._json(200, {"annotations": AnnotationStore(Path(run_dir)).list()})
            if path in ("/api/ablate", "/api/erf"):
                if not src.live or atlas.request_action is None:
                    return self._json(404, {"error": "live action unavailable"})
                neuron = qs.get("neuron", [None])[0]
                if not neuron:
                    return self._json(400, {"error": "missing neuron=layer:index"})
                action = "ablate" if path == "/api/ablate" else "erf"
                try:
                    return self._json(200, atlas.request_action(action, neuron))
                except TimeoutError as exc:
                    return self._json(504, {"error": str(exc)})
                except (ValueError, RuntimeError) as exc:
                    return self._json(400, {"error": str(exc)})
            if path == "/api/stream":
                return self._stream()
            return self._json(404, {"error": "not found"})
        self._static(path)

    def do_POST(self):
        """Token-gated Ask and annotation writes."""
        parts = urlsplit(self.path)
        qs = parse_qs(parts.query)
        if parts.path not in ("/api/ask", "/api/annotations"):
            return self._json(404, {"error": "not found"})
        if self.atlas.token is None or not self._authorized(qs):
            return self._json(403, {"error": "forbidden"})
        run_dir = (getattr(self.atlas.source, "run_dir", None)
                   or getattr(self.atlas, "census_run_dir", None))
        if run_dir is None:
            return self._json(404, {"error": "no run directory"})
        if parts.path == "/api/annotations":
            try:
                payload = self._read_json_body()
                from .agent.annotations import AnnotationStore
                item = AnnotationStore(Path(run_dir)).add(
                    payload["target"], payload["text"], payload.get("evidence", []),
                    author=payload.get("author", "user"), supersedes=payload.get("supersedes"))
                return self._json(201, {"annotation": item})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return self._json(400, {"error": str(exc)})
        try:
            from .agent import ask as ask_module
            client = ask_module._client()
        except Exception:
            return self._json(404, {"error": "Ask is unavailable without Anthropic credentials"})
        with self.atlas._ask_lock:
            now = time.monotonic()
            while self.atlas._ask_requests and now - self.atlas._ask_requests[0] >= 3600:
                self.atlas._ask_requests.popleft()
            if self.atlas._ask_inflight or len(self.atlas._ask_requests) >= 20:
                return self._json(429, {"error": "Ask is busy or rate limited"})
            self.atlas._ask_inflight = True
            self.atlas._ask_requests.append(now)
        try:
            payload = self._read_json_body()
            result = ask_module.ask(payload.get("question", ""), Path(run_dir),
                                    model=payload.get("model", "claude-opus-5-5"),
                                    effort=payload.get("effort", "medium"), client=client)
            return self._json(200, result)
        except (ValueError, json.JSONDecodeError) as exc:
            return self._json(400, {"error": str(exc)})
        except Exception:
            log.exception("NeuralMap Ask failed")
            return self._json(502, {"error": "Ask request failed"})
        finally:
            with self.atlas._ask_lock:
                self.atlas._ask_inflight = False

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length <= 0 or length > 1_000_000:
            raise ValueError("request body must be between 1 byte and 1 MB")
        try:
            value = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("request body must be JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("request body must be a JSON object")
        return value

    def _census(self, run_dir, path):
        parts = path.split("/")
        if run_dir is None or len(parts) != 5 or parts[1:3] != ["api", "census"]:
            return self._json(404, {"error": "not found"})
        number, name = parts[3], parts[4]
        if not number.isascii() or not number.isdigit() or str(int(number)) != number:
            return self._json(404, {"error": "not found"})
        k = int(number)
        reader = CensusReader(Path(run_dir))
        try:
            if name == "meta":
                data = json.dumps(reader.meta(k), allow_nan=False).encode()
                return self._send(200, data, "application/json", api=True)
            if name not in ARRAYS:
                return self._json(404, {"error": "not found"})
            body = reader.raw_bytes(k, name)
        except (KeyError, FileNotFoundError, ValueError):
            return self._json(404, {"error": "not found"})
        headers = []
        accept = self.headers.get("Accept-Encoding", "")
        gzip_ok = any(part.strip().split(";", 1)[0] == "gzip" and
                      not re.search(r"(?:^|;)\s*q\s*=\s*0(?:\.0*)?\s*(?:;|$)", part.strip(), re.I)
                      for part in accept.split(","))
        if gzip_ok:
            body = gzip.compress(body, mtime=0)
            headers.append(("Content-Encoding", "gzip"))
            headers.append(("Vary", "Accept-Encoding"))
        return self._send(200, body, "application/octet-stream", api=True, headers=headers)

    def _probe(self, run_dir, path):
        if run_dir is None:
            return self._json(404, {"error": "not found"})
        rel = {"/api/probe/meta": ("meta.json", "application/json"),
               "/api/probe/sheet.png": ("sheet.png", "image/png"),
               "/api/probe/text": ("text.json", "application/json")}.get(path)
        if rel is None:
            return self._json(404, {"error": "not found"})
        p = Path(run_dir) / "probe" / rel[0]
        if not p.is_file():
            return self._json(404, {"error": "not found"})
        return self._send(200, p.read_bytes(), rel[1], api=True)

    def _static(self, path: str):
        rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
        if "\\" in rel or ":" in rel or "\0" in rel or Path(rel).is_absolute():
            return self._send(404, b"not found", "text/plain")
        root = self.atlas.web_root.resolve()
        try:
            f = (root / rel).resolve()
            f.relative_to(root)
        except (ValueError, OSError):
            return self._send(404, b"not found", "text/plain")
        ctype = _TYPES.get(f.suffix.lower())
        if ctype is None or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        self._send(200, f.read_bytes(), ctype)

    def _stream(self):
        atlas = self.atlas
        q = atlas._register()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self._common_headers()
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.connection.settimeout(None)
            hello = {"live": atlas.source.live, "frames": len(atlas.source.get_frames())}
            self.wfile.write(f"event: hello\ndata: {_dumps(hello)}\n\n".encode())
            self.wfile.flush()
            last = time.monotonic()
            while not atlas._stopping.is_set():
                try:
                    msg = q.get(timeout=0.25)
                except queue.Empty:
                    if time.monotonic() - last >= _PING_EVERY:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        last = time.monotonic()
                    continue
                self.wfile.write(msg)
                self.wfile.flush()
                last = time.monotonic()
        finally:
            atlas._unregister(q)


class AtlasServer:
    def __init__(self, source, host: str = "127.0.0.1", port: int = 7070,
                 token: str | None = None, web_root: Path | None = None):
        if host not in _LOOPBACK and token is None:
            raise ValueError("a token is required when binding a non-loopback host")
        self.source = source
        self.host = host
        self.port = port
        self.token = token
        self.web_root = Path(web_root) if web_root else Path(__file__).parent / "web"
        self.url: str | None = None
        self._httpd: _Server | None = None
        self._thread: threading.Thread | None = None
        self._clients: list[queue.Queue] = []
        self._clients_lock = threading.Lock()
        self._stopping = threading.Event()
        self._publish_warned = False
        self._ask_lock = threading.Lock()
        self._ask_inflight = False
        self._ask_requests = deque()
        self.request_action = None

    def _register(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=1000)
        with self._clients_lock:
            self._clients.append(q)
        return q

    def _unregister(self, q: queue.Queue) -> None:
        with self._clients_lock:
            if q in self._clients:
                self._clients.remove(q)

    def start(self) -> str:
        handler = type("Handler", (_Handler,), {"atlas": self})
        first = self.port
        last_err: OSError | None = None
        self._stopping.clear()
        for p in ([0] if first == 0 else range(first, first + 11)):
            try:
                self._httpd = _Server((self.host, p), handler)
            except OSError as e:
                if e.errno not in _BIND_RETRY:
                    raise OSError(f"cannot bind {self.host}:{p}: {e}") from e
                last_err = e
                continue
            self.port = self._httpd.server_address[1]
            break
        else:
            raise OSError(f"no free port in [{first}, {first + 10}] on {self.host} "
                          f"(last error: {last_err})") from last_err
        shown = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        self.url = f"http://{shown}:{self.port}/" + (f"?token={quote(self.token, safe='')}" if self.token is not None else "")
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1},
            daemon=True, name="neuralmap-atlas")
        self._thread.start()
        return self.url

    def publish(self, event: str, data: dict) -> None:
        try:
            msg = f"event: {event}\ndata: {_dumps(data)}\n\n".encode()
        except Exception:
            if not self._publish_warned:
                self._publish_warned = True
                log.warning("atlas: dropping unserialisable %r event", event, exc_info=True)
            return
        with self._clients_lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    q.get_nowait()  # drop oldest
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass

    def stop(self) -> None:
        self._stopping.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def access_hint(self) -> str:
        return (f"NeuralMap atlas: {self.url}\n"
                f"Remote? ssh -L {self.port}:localhost:{self.port} "
                f"{getpass.getuser()}@{socket.gethostname()}")
