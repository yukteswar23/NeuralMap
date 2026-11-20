import json, torch, torch.nn as nn
import neuralmap
from neuralmap.recorder import RunReader

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(1, 4, 3, padding=1); self.r = nn.ReLU(); self.fc = nn.Linear(4*8*8, 3)
    def forward(self, x): return self.fc(torch.flatten(self.r(self.c(x)), 1))

def train(sess, model, steps=25):
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        x = torch.randn(8, 1, 8, 8); y = torch.randint(0, 3, (8,))
        opt.zero_grad(); loss = nn.functional.cross_entropy(model(x), y); loss.backward(); opt.step()
        sess.step(loss=loss, inputs=x)
    sess.close()

def test_watch_records_frames(tmp_path):
    m = Net()
    s = neuralmap.watch(m, every=5, run_dir=tmp_path / "run", serve=False)
    train(s, m)
    rd = RunReader(tmp_path / "run")
    g = rd.get_graph(); frames = rd.get_frames()
    assert [n["id"] for n in g["nodes"]] == ["c", "r", "fc"]
    assert [f["step"] for f in frames] == [0, 5, 10, 15, 20]
    last = frames[-1]["layers"]
    assert last["fc"]["grad_norm"] > 0 and last["fc"]["weight_norm"] > 0
    assert last["fc"]["update_ratio"] is not None and last["fc"]["update_ratio"] > 0
    assert len(last["c"]["feature_maps"]) == 4
    assert rd.get_topk()["fc"] and rd.get_roles()["fc"]["role"]

def test_attention_weights_captured(tmp_path):
    class A(nn.Module):
        def __init__(self):
            super().__init__(); self.attn = nn.MultiheadAttention(8, 2, batch_first=True); self.o = nn.Linear(8, 2)
        def forward(self, x): return self.o(self.attn(x, x, x, average_attn_weights=False)[0])
    m = A(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "a", serve=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    for _ in range(2):
        opt.zero_grad(); m(torch.randn(2, 6, 8)).sum().backward(); opt.step(); s.step(loss=0.0)
    s.close()
    fr = RunReader(tmp_path / "a").get_frames()[-1]
    assert len(fr["layers"]["attn"]["attn"]["entropy"]) == 2

def test_hook_failure_does_not_crash(tmp_path, monkeypatch):
    import neuralmap.adapters.torch_adapter as ta
    monkeypatch.setattr(ta, "activation_stats", lambda *a, **k: 1/0)
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "f", serve=False)
    train(s, m, steps=2)

def test_serve_live(tmp_path):
    import urllib.request
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "l", port=7831)
    try:
        train_steps = 3
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        for _ in range(train_steps):
            opt.zero_grad(); loss = m(torch.randn(2,1,8,8)).sum(); loss.backward(); opt.step(); s.step(loss=loss)
        import time; time.sleep(0.5)
        base = s.url.split("?")[0].rstrip("/")
        frames = json.loads(urllib.request.urlopen(base + "/api/frames", timeout=5).read())
        assert len(frames) == 3
    finally:
        s.close()


# --- additional tests ---

def test_eval_step_under_no_grad(tmp_path):
    m = Net()
    with neuralmap.watch(m, every=1, run_dir=tmp_path / "e", serve=False) as s:
        m.eval()
        with torch.no_grad():
            for _ in range(2):
                x = torch.randn(4, 1, 8, 8)
                s.step(loss=m(x).sum(), inputs=x)
    frames = RunReader(tmp_path / "e").get_frames()
    assert [f["step"] for f in frames] == [0, 1]
    fc = frames[-1]["layers"]["fc"]
    assert fc["grad_norm"] is None and fc["weight_norm"] > 0


def test_topk_skips_mismatched_batch(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "t", serve=False)
    x = torch.randn(8, 1, 8, 8)
    m(x).sum().backward()
    s.step(loss=1.0, inputs=torch.randn(3, 1, 8, 8))  # batch 3 != 8 -> no top-k offers
    s.close()
    rd = RunReader(tmp_path / "t")
    assert rd.get_topk() == {}
    assert len(rd.get_frames()) == 1


def test_topk_integer_inputs_and_inactive_hooks(tmp_path):
    class E(nn.Module):
        def __init__(self):
            super().__init__(); self.e = nn.Embedding(10, 4); self.o = nn.Linear(4, 2)
        def forward(self, idx): return self.o(self.e(idx))
    m = E(); s = neuralmap.watch(m, every=3, run_dir=tmp_path / "i", serve=False)
    for _ in range(4):
        idx = torch.randint(0, 10, (5, 7))
        m(idx).sum().backward(); s.step(inputs=idx)
        if s.step_count % 3:
            assert not s.adapter.active
    s.close(); s.close()  # idempotent
    rd = RunReader(tmp_path / "i")
    assert [f["step"] for f in rd.get_frames()] == [0, 3]
    sample = rd.get_topk()["o"]["0"][0]["sample"]
    assert isinstance(sample, list) and len(sample) == 7 and all(isinstance(v, int) for v in sample)
    assert rd.get_meta()["framework"] == "torch"


def test_hook_failure_marks_layers_unsupported(tmp_path, monkeypatch):
    import neuralmap.adapters.torch_adapter as ta
    monkeypatch.setattr(ta, "activation_stats", lambda *a, **k: 1/0)
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "u", serve=False)
    train(s, m, steps=2)
    rd = RunReader(tmp_path / "u")
    assert all(n["meta"].get("unsupported") for n in rd.get_graph()["nodes"])
    assert [f["step"] for f in rd.get_frames()] == [0, 1]


def test_sample_reprs():
    from neuralmap.session import sample_reprs
    imgs = torch.randn(4, 3, 20, 20)
    r = sample_reprs(imgs, [0, 2])
    assert set(r) == {0, 2} and isinstance(r[0]["image"], str)
    assert sample_reprs(torch.randn(4, 5), [1]) == {}          # 1-d float samples: no representation
    assert sample_reprs(torch.arange(200).reshape(2, 100), [1])[1] == list(range(100, 164))
    assert sample_reprs(torch.arange(6).reshape(2, 3), [0], decode=lambda x: "tok" + str(int(x[0]))) == {0: "tok0"}
