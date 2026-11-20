from neuralmap.recorder import Recorder, RunReader, default_run_dir
from neuralmap.protocol import Graph, Frame
from neuralmap.synth import synth_run


def test_write_read(tmp_path):
    r = Recorder(tmp_path / "r")
    r.write_meta({"name": "x"}); r.write_graph(Graph("m", "torch", 0, [], []))
    for i in range(3): r.write_frame(Frame(step=i, t=0.0, loss=float(i), layers={}))
    r.write_topk({"a": {}}); r.write_roles({"a": {"role": "x"}})
    rd = RunReader(tmp_path / "r")
    assert rd.get_meta()["name"] == "x" and rd.get_graph()["model_name"] == "m"
    assert [f["step"] for f in rd.get_frames()] == [0, 1, 2]
    assert [f["step"] for f in rd.get_frames(2)] == [2]
    r.write_frame(Frame(step=3, t=0.0, loss=None, layers={}))
    assert len(rd.get_frames()) == 4      # incremental read sees new line
    r.close()


def test_partial_line_ignored(tmp_path):
    d = synth_run(tmp_path / "s", steps=50, every=10)
    with open(d / "frames.ndjson", "a") as f: f.write('{"step": 99')
    assert len(RunReader(d).get_frames()) == 5


def test_default_run_dir(tmp_path):
    a = default_run_dir("demo", tmp_path); b = default_run_dir("demo", tmp_path)
    assert a != b and a.exists() and a.name.endswith("demo")


def test_missing_files(tmp_path):
    rd = RunReader(tmp_path)
    assert rd.get_meta() == {} and rd.get_graph() is None
    assert rd.get_frames() == [] and rd.get_topk() == {} and rd.get_roles() == {}
