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


def test_partial_line_completed_later(tmp_path):
    d = tmp_path / "p"; d.mkdir()
    path = d / "frames.ndjson"
    path.write_bytes(b'{"step": 0}\n{"step": 1')
    rd = RunReader(d)
    assert [f["step"] for f in rd.get_frames()] == [0]
    with open(path, "ab") as f: f.write(b'}\n{"step": 2}\n')
    assert [f["step"] for f in rd.get_frames()] == [0, 1, 2]
    assert [f["step"] for f in rd.get_frames()] == [0, 1, 2]


def test_malformed_line_skipped(tmp_path):
    d = tmp_path / "m"; d.mkdir()
    (d / "frames.ndjson").write_bytes(b'{"step": 0}\nnot json\n{"step": 2}\n')
    rd = RunReader(d)
    assert [f["step"] for f in rd.get_frames()] == [0, 2]
    with open(d / "frames.ndjson", "ab") as f: f.write(b'{"step": 3}\n')
    assert [f["step"] for f in rd.get_frames()] == [0, 2, 3]


def test_truncated_file_resets(tmp_path):
    d = tmp_path / "t"; d.mkdir()
    (d / "frames.ndjson").write_bytes(b'{"step": 0}\n{"step": 1}\n')
    rd = RunReader(d)
    assert len(rd.get_frames()) == 2
    (d / "frames.ndjson").write_bytes(b'{"step": 7}\n')
    assert [f["step"] for f in rd.get_frames(-5)] == [7]


def test_threaded_writer_reader(tmp_path):
    import threading
    N = 300
    r = Recorder(tmp_path / "th")
    rd = RunReader(tmp_path / "th")
    done = threading.Event()
    seen = []

    def reader():
        while not done.is_set():
            seen.append(len(rd.get_frames()))

    t = threading.Thread(target=reader); t.start()
    for i in range(N):
        r.write_frame(Frame(step=i, t=0.0, loss=0.0, layers={}))
    done.set(); t.join(); r.close()
    assert [f["step"] for f in rd.get_frames()] == list(range(N))
    assert seen == sorted(seen)
