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
