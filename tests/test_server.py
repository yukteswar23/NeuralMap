import json, threading, urllib.request, urllib.error
import pytest
from neuralmap.server import AtlasServer, MemorySource
from neuralmap.recorder import RunReader
from neuralmap.synth import synth_run

def get(url):
    with urllib.request.urlopen(url, timeout=5) as r: return r.status, r.read()

def test_replay_endpoints(tmp_path):
    d = synth_run(tmp_path / "s", steps=100, every=10)
    s = AtlasServer(RunReader(d), port=0); url = s.start()
    try:
        base = f"http://127.0.0.1:{s.port}"
        assert get(base + "/")[0] == 200
        g = json.loads(get(base + "/api/graph")[1]); assert g["nodes"]
        fr = json.loads(get(base + "/api/frames?from=5")[1]); assert len(fr) == 5
        assert json.loads(get(base + "/api/meta")[1])["live"] is False
        with pytest.raises(urllib.error.HTTPError): get(base + "/../pyproject.toml")
    finally: s.stop()

def test_port_fallback_and_token():
    a = AtlasServer(MemorySource(), port=7811); a.start()
    b = AtlasServer(MemorySource(), port=7811, token="tok"); b.start()
    try:
        assert b.port != a.port and "token=tok" in b.url
        with pytest.raises(urllib.error.HTTPError): get(f"http://127.0.0.1:{b.port}/api/meta")
        assert get(f"http://127.0.0.1:{b.port}/api/meta?token=tok")[0] == 200
    finally: a.stop(); b.stop()

def test_nonloopback_requires_token():
    with pytest.raises(ValueError): AtlasServer(MemorySource(), host="0.0.0.0")

def test_sse_stream():
    src = MemorySource(); s = AtlasServer(src, port=0); s.start()
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{s.port}/api/stream", timeout=5)
        lines = []
        def read():
            for _ in range(6): lines.append(r.readline().decode())
        th = threading.Thread(target=read); th.start()
        import time; time.sleep(0.3)
        s.publish("frame", {"step": 7})
        th.join(5)
        text = "".join(lines)
        assert "event: hello" in text and "event: frame" in text and '"step": 7' in text
    finally: s.stop()


def status(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_static_traversal_blocked(tmp_path):
    root = tmp_path / "web"; root.mkdir()
    (root / "index.html").write_text("<!doctype html><title>x</title>")
    (root / "app.js").write_text("1")
    (tmp_path / "x.js").write_text("secret")
    s = AtlasServer(MemorySource(), port=0, web_root=root); s.start()
    try:
        base = f"http://127.0.0.1:{s.port}"
        assert status(base + "/app.js")[0] == 200
        for p in ("/../x.js", "/%2e%2e/x.js", "/..%5Cx.js", "/..%2fx.js",
                  "/" + str(tmp_path / "x.js").replace("\\", "/"), "/nope.js"):
            code, _, body = status(base + p)
            assert code == 404 and b"secret" not in body, p
    finally: s.stop()


def test_token_auth_and_cookie(tmp_path):
    root = tmp_path / "web"; root.mkdir()
    (root / "index.html").write_text("<!doctype html><title>x</title>")
    (root / "app.js").write_text("1")
    s = AtlasServer(MemorySource(), port=0, token="tok", web_root=root); s.start()
    try:
        base = f"http://127.0.0.1:{s.port}"
        assert status(base + "/app.js")[0] == 403
        assert status(base + "/api/stream")[0] == 403
        assert status(base + "/api/meta?token=wrong")[0] == 403
        code, hdr, _ = status(base + "/?token=tok")
        assert code == 200 and "nm_token=tok" in hdr["Set-Cookie"] and "HttpOnly" in hdr["Set-Cookie"]
        assert hdr["X-Content-Type-Options"] == "nosniff"
        assert status(base + "/app.js", {"Cookie": "nm_token=tok"})[0] == 200
        assert status(base + "/app.js", {"Cookie": "nm_token=bad"})[0] == 403
    finally: s.stop()


def test_error_codes(tmp_path):
    s = AtlasServer(MemorySource(), port=0); s.start()
    try:
        base = f"http://127.0.0.1:{s.port}"
        assert status(base + "/api/graph")[0] == 404
        assert status(base + "/api/frames?from=abc")[0] == 400
        assert status(base + "/api/nothing")[0] == 404
    finally: s.stop()


def test_api_sanitises_nan():
    src = MemorySource(); src.add_frame({"step": 1, "loss": float("nan")})
    s = AtlasServer(src, port=0); s.start()
    try:
        code, _, body = status(f"http://127.0.0.1:{s.port}/api/frames")
        assert code == 200 and json.loads(body)[0]["loss"] is None
    finally: s.stop()


def test_publish_nan_and_unserialisable_never_raise_and_stop_is_prompt():
    import time
    s = AtlasServer(MemorySource(), port=0); s.start()
    r = urllib.request.urlopen(f"http://127.0.0.1:{s.port}/api/stream", timeout=5)
    try:
        assert "event: hello" in r.readline().decode(); r.readline(); r.readline()
        s.publish("frame", {"loss": float("nan")})
        s.publish("frame", {"bad": object()})  # dropped, must not raise
        assert r.readline().decode().startswith("event: frame")
        assert json.loads(r.readline().decode()[6:])["loss"] is None
    finally:
        t = time.time(); s.stop(); dt = time.time() - t
        r.close()
    assert dt < 2


def test_tokenless_server_rejects_non_loopback_host_header():
    """DNS-rebinding defence: a page on evil.example rebound to 127.0.0.1 sends Host: evil.example."""
    s = AtlasServer(MemorySource(), port=0); s.start()
    try:
        url = f"http://127.0.0.1:{s.port}/api/meta"
        for host in ("evil.example", f"evil.example:{s.port}", "127.0.0.1.evil.example", "localhost.evil:80"):
            assert status(url, {"Host": host})[0] == 403, host
            assert status(f"http://127.0.0.1:{s.port}/", {"Host": host})[0] == 403, host
        for host in ("127.0.0.1", f"127.0.0.1:{s.port}", "localhost", f"LOCALHOST:{s.port}", "[::1]", f"[::1]:{s.port}"):
            assert status(url, {"Host": host})[0] == 200, host
    finally: s.stop()


def test_token_server_accepts_any_host_with_token():
    s = AtlasServer(MemorySource(), port=0, token="tok"); s.start()
    try:
        url = f"http://127.0.0.1:{s.port}/api/meta?token=tok"
        assert status(url, {"Host": "myworkstation.lan:7070"})[0] == 200
    finally: s.stop()
