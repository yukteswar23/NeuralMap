import json
import threading
from types import SimpleNamespace

import pytest

from neuralmap.agent import ask as ask_module
from neuralmap.agent.annotations import AnnotationStore
from neuralmap.cli import main
from neuralmap.server import AtlasServer, MemorySource
from neuralmap.synth import synth_run


class FakeMessages:
    def __init__(self, refusal=False):
        self.refusal = refusal

    def tool_runner(self, **kwargs):
        if not self.refusal:
            next(tool for tool in kwargs["tools"] if tool.name == "alerts").call({})
            next(tool for tool in kwargs["tools"] if tool.name == "annotate").call({
                "target": {"kind": "run"}, "text": "No recorded alerts.",
                "evidence": [{"tool": "alerts", "field": "frames.alerts"}],
            })
        block = SimpleNamespace(type="refusal", text=None) if self.refusal else \
            SimpleNamespace(type="text", text="The run has no alerts.")
        return [SimpleNamespace(content=[block], stop_reason="refusal" if self.refusal else "end_turn")]


class FakeClient:
    def __init__(self, refusal=False):
        self.beta = SimpleNamespace(messages=FakeMessages(refusal))


def test_ask_dispatches_tools_and_writes_evidence(tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    result = ask_module.ask("Summarize alerts", tmp_path, client=FakeClient())
    assert "no alerts" in result["answer"]
    assert [call["name"] for call in result["tool_calls"]] == ["alerts", "annotate"]
    assert result["annotations"][0]["author"] == "agent"
    assert result["annotations"][0]["evidence"][0]["tool"] == "alerts"
    assert AnnotationStore(tmp_path).list() == result["annotations"]


def test_ask_handles_refusal(tmp_path):
    pytest.importorskip("anthropic")
    result = ask_module.ask("Explain this run", tmp_path, client=FakeClient(refusal=True))
    assert result["refusal"] and result["answer"] == ""


def test_ask_cli_prints_json(tmp_path, monkeypatch, capsys):
    pytest.importorskip("anthropic")
    monkeypatch.setattr(ask_module, "_client", lambda: FakeClient())
    run_dir = synth_run(tmp_path / "run", steps=1)
    assert main(["ask", "Summarize alerts", "--run", str(run_dir)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["tool_calls"][0]["name"] == "alerts"


def test_annotations_are_append_only_and_supersede(tmp_path):
    store = AnnotationStore(tmp_path)
    old = store.add({"kind": "run"}, "first", [], author="user")
    new = store.add({"kind": "run"}, "revised", [{"field": "loss"}], author="user",
                    supersedes=old["id"])
    records = (tmp_path / "annotations.ndjson").read_text().splitlines()
    assert len(records) == 2
    assert [a["id"] for a in store.list()] == [new["id"]]


def _post(url, data, token=None):
    import urllib.error
    import urllib.request
    headers = {"Content-Type": "application/json"}
    if token:
        url += "?token=" + token
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _get(url, token=None):
    import urllib.error
    import urllib.request
    if token:
        url += "?token=" + token
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_api_ask_missing_credentials_and_token(tmp_path, monkeypatch):
    source = MemorySource(); source.run_dir = tmp_path
    server = AtlasServer(source, port=0, token="secret"); server.start()
    monkeypatch.setattr(ask_module, "_client", lambda: (_ for _ in ()).throw(RuntimeError("no key")))
    try:
        base = f"http://127.0.0.1:{server.port}/api/ask"
        assert _post(base, {"question": "test"})[0] == 403
        assert _post(base, {"question": "test"}, "secret")[0] == 404
        ann = f"http://127.0.0.1:{server.port}/api/annotations"
        assert _get(ann)[0] == 403
        assert _post(ann, {"target": {"kind": "run"}, "text": "note"}, "secret")[0] == 201
        code, body = _get(ann, "secret")
        assert code == 200 and json.loads(body)["annotations"][0]["text"] == "note"
    finally:
        server.stop()


def test_api_ask_rejects_concurrent_request(tmp_path, monkeypatch):
    source = MemorySource(); source.run_dir = tmp_path
    server = AtlasServer(source, port=0, token="secret"); server.start()
    started, finish = threading.Event(), threading.Event()
    monkeypatch.setattr(ask_module, "_client", lambda: object())

    def blocking(*args, **kwargs):
        started.set()
        finish.wait(3)
        return {"answer": "done", "annotations": [], "tool_calls": []}

    monkeypatch.setattr(ask_module, "ask", blocking)
    url = f"http://127.0.0.1:{server.port}/api/ask"
    first = []
    thread = threading.Thread(target=lambda: first.append(_post(url, {"question": "one"}, "secret")))
    try:
        thread.start()
        assert started.wait(2)
        assert _post(url, {"question": "two"}, "secret")[0] == 429
        finish.set()
        thread.join(5)
        assert first and first[0][0] == 200
    finally:
        finish.set()
        thread.join(5)
        server.stop()


def test_plugin_json_and_frontmatter():
    from pathlib import Path
    root = Path(__file__).parents[1] / "claude-plugin"
    manifest = json.loads((root / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "neuralmap"
    for path in (root / "skills" / "neuralmap" / "SKILL.md", root / "agents" / "neuralmap-analyst.md"):
        text = path.read_text()
        assert text.startswith("---\n") and "\n---\n" in text[4:]
