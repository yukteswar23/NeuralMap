import json, threading, urllib.request, urllib.error
import pytest
from neuralmap.server import AtlasServer, MemorySource
from neuralmap.recorder import RunReader
from neuralmap.synth import synth_run

def get(url):
    with urllib.request.urlopen(url, timeout=5) as r: return r.status, r.read()

def test_replay_endpoints(tmp_path):
    d = synth_run(tmp_path / "s", steps=100, every=10)
    s = AtlasServer(RunReader(d), port=7801); url = s.start()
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
    src = MemorySource(); s = AtlasServer(src, port=7821); s.start()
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
