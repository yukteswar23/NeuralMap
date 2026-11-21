import pytest

import neuralmap.cli as cli
import neuralmap.session as session_mod
from neuralmap.cli import main
from neuralmap.recorder import RunReader


def test_chargpt_demo_short(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["demo", "chargpt", "--steps", "30", "--every", "10", "--no-serve", "--device", "cpu"]) == 0
    run = sorted((tmp_path / ".neuralmap" / "runs").iterdir())[-1]
    rd = RunReader(run)
    kinds = {n["kind"] for n in rd.get_graph()["nodes"]}
    assert {"embedding", "attention", "norm", "linear", "activation"} <= kinds
    att = next(n for n in rd.get_graph()["nodes"] if n["kind"] == "attention")
    assert rd.get_frames()[-1]["layers"][att["id"]]["attn"]["patterns"]
    assert any(isinstance(e["sample"], str) for u in rd.get_topk().values() for es in u.values() for e in es)


def test_mnist_demo_short(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEURALMAP_SYNTHETIC_MNIST", "1")      # forces synthetic data in tests
    assert main(["demo", "mnist", "--steps", "20", "--every", "10", "--no-serve", "--device", "cpu"]) == 0
    rd = RunReader(sorted((tmp_path / ".neuralmap" / "runs").iterdir())[-1])
    nodes = rd.get_graph()["nodes"]
    assert {"conv", "pool", "linear", "activation"} <= {n["kind"] for n in nodes}
    assert len(rd.get_frames()) == 2
    assert not [n["id"] for n in nodes if (n.get("meta") or {}).get("unsupported")]


def test_cifar_demo_short(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEURALMAP_SYNTHETIC_CIFAR", "1")
    assert main(["demo", "cifar", "--steps", "20", "--every", "10", "--no-serve", "--device", "cpu"]) == 0
    rd = RunReader(sorted((tmp_path / ".neuralmap" / "runs").iterdir())[-1])
    nodes = rd.get_graph()["nodes"]
    assert {"conv", "pool", "linear", "activation"} <= {n["kind"] for n in nodes}
    assert len(rd.get_frames()) == 2
    assert not [n["id"] for n in nodes if (n.get("meta") or {}).get("unsupported")]


def test_cli_report_and_synth(tmp_path):
    assert main(["synth", str(tmp_path / "s"), "--steps", "100"]) == 0
    assert main(["report", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s" / "report" / "loss.png").exists()


def test_runs_lists_newest_first(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".neuralmap" / "runs"
    main(["synth", str(root / "a-old"), "--steps", "20"])
    main(["synth", str(root / "b-new"), "--steps", "20"])
    capsys.readouterr()
    assert main(["runs"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "b-new" in out[0] and "a-old" in out[1]


class FakeServer:
    instances = []

    def __init__(self, source, host="127.0.0.1", port=7070, token=None):
        self.source, self.host, self.port, self.token, self.stopped = source, host, port, token, False
        FakeServer.instances.append(self)

    def start(self):
        return f"http://{self.host}:{self.port}/?token={self.token}"

    def access_hint(self):
        return "HINT"

    def stop(self):
        self.stopped = True


@pytest.fixture
def fake_serve(monkeypatch):
    FakeServer.instances = []
    monkeypatch.setattr(cli, "AtlasServer", FakeServer)

    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli.time, "sleep", interrupt)
    return FakeServer


def test_serve_without_runs_fails(tmp_path, monkeypatch, capsys, fake_serve):
    monkeypatch.chdir(tmp_path)
    assert main(["serve"]) == 1
    assert "neuralmap demo" in capsys.readouterr().err
    assert not fake_serve.instances


def test_serve_bad_path_fails(tmp_path, capsys, fake_serve):
    (tmp_path / "empty").mkdir()
    assert main(["serve", str(tmp_path / "empty")]) == 1
    assert "not a NeuralMap run" in capsys.readouterr().err
    assert main(["serve", str(tmp_path / "missing")]) == 1
    assert not fake_serve.instances


def test_serve_newest_run_and_stops(tmp_path, monkeypatch, fake_serve):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".neuralmap" / "runs"
    main(["synth", str(root / "a-old"), "--steps", "20"])
    main(["synth", str(root / "b-new"), "--steps", "20"])
    assert main(["serve"]) == 0
    srv = fake_serve.instances[0]
    assert srv.source.run_dir.name == "b-new" and srv.stopped and srv.token is None


def test_serve_root_option(tmp_path, fake_serve):
    main(["synth", str(tmp_path / "r" / "x-run"), "--steps", "20"])
    assert main(["serve", "--root", str(tmp_path / "r")]) == 0
    assert fake_serve.instances[0].source.run_dir.name == "x-run"


def test_serve_generates_token_on_public_host(tmp_path, fake_serve):
    main(["synth", str(tmp_path / "s"), "--steps", "20"])
    assert main(["serve", str(tmp_path / "s"), "--host", "0.0.0.0"]) == 0
    assert len(fake_serve.instances[0].token) >= 16
    assert main(["serve", str(tmp_path / "s"), "--host", "0.0.0.0", "--token", "tok"]) == 0
    assert fake_serve.instances[1].token == "tok"


def test_report_error_paths(tmp_path, capsys):
    assert main(["report", str(tmp_path / "missing")]) == 1
    (tmp_path / "empty").mkdir()
    assert main(["report", str(tmp_path / "empty")]) == 1
    assert "not a NeuralMap run" in capsys.readouterr().err


def test_runs_error_paths_and_cheap_count(tmp_path, capsys):
    root = tmp_path / "runs"
    assert main(["runs", "--root", str(root)]) == 0
    assert "no runs found under" in capsys.readouterr().out
    main(["synth", str(root / "good"), "--steps", "50", "--every", "10"])
    (root / "junk").mkdir()
    capsys.readouterr()
    assert main(["runs", "--root", str(root)]) == 0
    cap = capsys.readouterr()
    assert "good  5 frames" in cap.out and "junk" not in cap.out
    assert "junk" in cap.err


def test_demo_cuda_without_cuda(monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert main(["demo", "mnist", "--device", "cuda", "--no-serve"]) == 1
    assert "CUDA" in capsys.readouterr().err


def test_ctrl_c_mid_training_saves_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEURALMAP_SYNTHETIC_MNIST", "1")
    orig, calls = session_mod.Session.step, []

    def step(self, *a, **k):
        calls.append(1)
        if len(calls) == 15:
            raise KeyboardInterrupt
        return orig(self, *a, **k)
    monkeypatch.setattr(session_mod.Session, "step", step)
    assert main(["demo", "mnist", "--steps", "100", "--every", "10", "--no-serve", "--device", "cpu"]) == 0
    out = capsys.readouterr()
    assert "interrupted at step 14" in out.out and "Traceback" not in out.err
    rd = RunReader(sorted((tmp_path / ".neuralmap" / "runs").iterdir())[-1])
    assert [f["step"] for f in rd.get_frames()] == [0, 10]
