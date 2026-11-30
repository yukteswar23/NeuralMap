import json, pytest, torch, torch.nn as nn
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
        import time
        base = s.url.split("?")[0].rstrip("/")
        deadline = time.monotonic() + 10
        while True:  # the background writer publishes asynchronously
            frames = json.loads(urllib.request.urlopen(base + "/api/frames", timeout=5).read())
            if len(frames) >= 3 or time.monotonic() > deadline:
                break
            time.sleep(0.05)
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
    tab = sample_reprs(torch.randn(4, 5), [1])[1]
    assert tab["kind"] == "tabular" and len(tab["values"]) == 5 and isinstance(tab["image"], str)
    assert sample_reprs(torch.arange(200).reshape(2, 100), [1])[1] == list(range(100, 164))
    assert sample_reprs(torch.arange(6).reshape(2, 3), [0], decode=lambda x: "tok" + str(int(x[0]))) == {0: "tok0"}


# --- review fixes ---

def _grad_norm(m, attr):
    return float(torch.cat([p.grad.reshape(-1) for p in getattr(m, attr).parameters()]).norm())


def test_grad_norm_reads_accumulated_grads(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "acc", serve=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    opt.zero_grad()
    for _ in range(2):  # two micro-batches accumulate into p.grad
        m(torch.randn(4, 1, 8, 8)).pow(2).mean().backward()
    expected = _grad_norm(m, "fc")      # ||g1 + g2||
    opt.step(); s.step(loss=1.0); s.close()
    fc = RunReader(tmp_path / "acc").get_frames()[0]["layers"]["fc"]
    assert abs(fc["grad_norm"] - expected) < 1e-4 * expected


def test_grad_norm_is_unscaled_after_gradscaler_style_unscale(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "sc", serve=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    scale = 1024.0
    (m(torch.randn(4, 1, 8, 8)).pow(2).mean() * scale).backward()
    for p in m.parameters():  # what GradScaler.unscale_/step does before the update
        p.grad.div_(scale)
    expected = _grad_norm(m, "fc")
    opt.step(); s.step(loss=1.0); s.close()
    fc = RunReader(tmp_path / "sc").get_frames()[0]["layers"]["fc"]
    assert abs(fc["grad_norm"] - expected) < 1e-4 * expected


def test_grad_norm_falls_back_to_hooks_when_grads_zeroed_before_step(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "z", serve=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    m(torch.randn(4, 1, 8, 8)).pow(2).mean().backward()
    expected = _grad_norm(m, "fc")
    opt.step(); opt.zero_grad(); s.step(loss=1.0); s.close()
    fc = RunReader(tmp_path / "z").get_frames()[0]["layers"]["fc"]
    assert abs(fc["grad_norm"] - expected) < 1e-4 * expected


def test_no_update_ratio_without_gradient(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "ng", serve=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    m(torch.randn(4, 1, 8, 8)).sum().backward(); opt.step(); s.step()
    with torch.no_grad():
        m(torch.randn(4, 1, 8, 8))
    s.step(); s.close()
    fc = RunReader(tmp_path / "ng").get_frames()[1]["layers"]["fc"]
    assert fc["grad_norm"] is None and fc["update_ratio"] is None


def test_snapshots_on_host_and_capped(tmp_path):
    from neuralmap.adapters.torch_adapter import TorchAdapter
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Net().to(dev)
    fc_bytes = sum(p.numel() * p.element_size() for p in m.fc.parameters())
    ad = TorchAdapter(m, snapshot_bytes=2 * fc_bytes)  # room for exactly one layer (two buffers)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for step in range(2):
        opt.zero_grad(); m(torch.randn(4, 1, 8, 8, device=dev)).sum().backward(); opt.step()
        stats, _ = ad.collect(step=step)
    ad.close()
    assert stats["c"].update_ratio is not None and stats["c"].update_ratio > 0  # first layer fits
    assert stats["fc"].update_ratio is None                                      # over the cap
    m2 = Net().to(dev); ad2 = TorchAdapter(m2)
    m2(torch.randn(2, 1, 8, 8, device=dev)).sum().backward(); ad2.collect(step=0)
    for b in ad2._snap["fc"].prev:
        assert b.device.type == "cpu" and b.is_pinned() == (dev == "cuda")
    ad2.close()


def test_graph_reemitted_when_layer_becomes_unsupported(tmp_path, monkeypatch):
    import neuralmap.adapters.torch_adapter as ta
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "re", serve=False)
    x = torch.randn(2, 1, 8, 8)
    m(x).sum().backward(); s.step()
    monkeypatch.setattr(ta, "feature_maps_tensor", lambda *a, **k: 1/0)  # conv layer starts failing
    m(x).sum().backward(); s.step(); s.close()
    nodes = {n["id"]: n for n in RunReader(tmp_path / "re").get_graph()["nodes"]}
    assert nodes["c"]["meta"].get("unsupported") and not nodes["fc"]["meta"].get("unsupported")


def test_exit_without_close_flushes(tmp_path):
    import subprocess, sys, textwrap
    run = tmp_path / "exit"
    script = textwrap.dedent(f"""
        import torch, torch.nn as nn, neuralmap
        m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
        s = neuralmap.watch(m, every=1, run_dir={str(run)!r}, serve=False)
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        for _ in range(3):
            opt.zero_grad(); m(torch.randn(5, 4)).sum().backward(); opt.step(); s.step(loss=1.0)
        raise SystemExit(3)  # no close()
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert r.returncode == 3, r.stderr
    rd = RunReader(run)
    assert len(rd.get_frames()) == 3 and (run / "roles.json").exists() and rd.get_roles()


def test_close_never_masks_user_exception(tmp_path):
    m = Net()
    with pytest.raises(KeyError):
        with neuralmap.watch(m, every=1, run_dir=tmp_path / "x", serve=False) as s:
            s.adapter.close = lambda: 1/0  # teardown failure is logged, not raised
            raise KeyError("user")
    assert s.recorder._frames.closed  # later teardown steps still ran


def test_cnn_with_pool_and_batchnorm_fully_supported(tmp_path):
    class C(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(1, 6, 3, padding=1); self.bn = nn.BatchNorm2d(6); self.r = nn.ReLU()
            self.p = nn.MaxPool2d(2); self.fc = nn.Linear(6 * 4 * 4, 3)
        def forward(self, x): return self.fc(torch.flatten(self.p(self.r(self.bn(self.c(x)))), 1))
    m = C(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "cnn", serve=False)
    train(s, m, steps=2)
    rd = RunReader(tmp_path / "cnn")
    nodes = {n["id"]: n for n in rd.get_graph()["nodes"]}
    assert not any(n["meta"].get("unsupported") for n in nodes.values())
    assert all(nodes[k]["n_units"] == 6 for k in ("c", "bn", "r", "p"))
    last = rd.get_frames()[-1]["layers"]
    assert set(last) == set(nodes) and all(len(last[k]["unit_act"]) == 6 for k in ("bn", "r", "p"))


def test_one_failing_layer_keeps_others_and_roles(tmp_path, monkeypatch, caplog):
    import neuralmap.adapters.torch_adapter as ta
    from neuralmap.adapters.torch_stats import PendingStats
    real = PendingStats.materialise
    def flaky(self, host=None):
        if len(host[0]) == 5 + 32 + 3:  # the "fc" layer (3 units): fail while materialising
            raise RuntimeError("boom")
        return real(self, host)
    monkeypatch.setattr(PendingStats, "materialise", flaky)
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "one", serve=False)
    with caplog.at_level("WARNING", logger="neuralmap"):
        train(s, m, steps=3)
    rd = RunReader(tmp_path / "one")
    frames = rd.get_frames()
    assert len(frames) == 3 and all(set(f["layers"]) == {"c", "r"} for f in frames)
    roles = rd.get_roles()
    assert set(roles) == {"c", "r"} and roles["c"]["role"]
    assert rd.get_graph()["nodes"][2]["meta"].get("unsupported")
    msgs = [r.getMessage() for r in caplog.records]
    assert any("'fc'" in m and "unsupported" in m for m in msgs)
    assert not any("sampling step" in m or "top-k/roles" in m for m in msgs)


def test_update_ratio_estimate_for_large_layer(tmp_path):
    from neuralmap.adapters.torch_adapter import TorchAdapter
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(1024, 1024))  # 1M weights > per-parameter snapshot sample
    ad = TorchAdapter(m)
    w0 = m[0].weight.detach().clone(); b0 = m[0].bias.detach().clone()
    for step, scale in ((0, 0.0), (1, 1e-3)):
        m(torch.randn(2, 1024)).sum().backward()
        with torch.no_grad():
            m[0].weight.add_(torch.randn_like(m[0].weight) * scale)
        stats, _ = ad.collect(step=step)
    ad.close()
    W = torch.cat([m[0].weight.reshape(-1), m[0].bias])
    exact = float(torch.cat([(m[0].weight - w0).reshape(-1), m[0].bias - b0]).norm() / W.norm())
    assert abs(stats["0"].update_ratio - exact) < 0.02 * exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_cnn_sampled_steps(tmp_path):
    class C(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(1, 8, 3, padding=1); self.bn = nn.BatchNorm2d(8); self.r = nn.ReLU()
            self.p = nn.MaxPool2d(2); self.fc = nn.Linear(8 * 4 * 4, 3)
        def forward(self, x): return self.fc(torch.flatten(self.p(self.r(self.bn(self.c(x)))), 1))
    m = C().cuda(); s = neuralmap.watch(m, every=2, run_dir=tmp_path / "cuda", serve=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for _ in range(8):
        x = torch.randn(8, 1, 8, 8, device="cuda"); y = torch.randint(0, 3, (8,), device="cuda")
        opt.zero_grad(); loss = nn.functional.cross_entropy(m(x), y); loss.backward(); opt.step()
        s.step(loss=loss, inputs=x)
    s.close()
    rd = RunReader(tmp_path / "cuda")
    assert not any(n["meta"].get("unsupported") for n in rd.get_graph()["nodes"])
    frames = rd.get_frames()
    assert [f["step"] for f in frames] == [0, 2, 4, 6]
    last = frames[-1]["layers"]
    assert last["fc"]["grad_norm"] > 0 and last["c"]["update_ratio"] > 0 and len(last["c"]["feature_maps"]) == 8
    assert rd.get_topk()["fc"] and rd.get_roles()["fc"]["role"]

def test_failed_sampling_step_keeps_update_ratio(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "fs", serve=False, auto_step=False)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for i in range(4):
        x = torch.randn(8, 1, 8, 8); y = torch.randint(0, 3, (8,))
        opt.zero_grad(); loss = nn.functional.cross_entropy(m(x), y); loss.backward(); opt.step()
        s.step(loss=torch.ones(2) if i == 1 else loss, inputs=x)  # (2,) loss makes step 1 fail
    s.close()
    frames = {f["step"]: f for f in RunReader(tmp_path / "fs").get_frames()}
    assert 1 not in frames
    assert frames[2]["layers"]["fc"]["update_ratio"] is not None
    assert frames[3]["layers"]["fc"]["update_ratio"] is not None

def test_histogram_rerange_when_activations_grow(tmp_path):
    m = nn.Linear(4, 4); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "hr", serve=False)
    for scale in (1.0, 1.0, 50.0, 50.0, 50.0):
        with torch.no_grad():
            m(torch.randn(64, 4) * scale)
        s.step()
    s.close()
    fr = RunReader(tmp_path / "hr").get_frames()
    edges = [next(iter(f["layers"].values()))["hist_edges"] for f in fr]
    assert edges[0] == edges[1] == edges[2]           # fixed while values fit; step 2 clips
    assert edges[3][-1] > 10 * edges[2][-1]           # re-ranged on the next sampled step
    last = next(iter(fr[-1]["layers"].values()))
    assert last["act_hist"][-1] <= 0.01 * sum(last["act_hist"])


# --- final review fixes: non-finite gradients ---

def _frame0(path):
    return RunReader(path).get_frames()[0]


def test_inf_loss_backward_records_nonfinite_grads_and_alerts(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "inf", serve=False)
    loss = m(torch.randn(4, 1, 8, 8)).sum() * float("inf")      # overflows to inf
    loss.backward()
    s.step(loss=loss); s.close()
    fr = _frame0(tmp_path / "inf")
    fc = fr["layers"]["fc"]
    assert fc["grad_norm"] is None and fc["nonfinite"] is True
    kinds = {(a["layer"], a["kind"]) for a in fr["alerts"]}
    assert ("fc", "exploding_grad") in kinds and (None, "nonfinite_loss") in kinds


def test_inf_param_grad_is_not_masked_by_hook_sum(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "pg", serve=False)
    m(torch.randn(4, 1, 8, 8)).pow(2).mean().backward()
    for p in m.fc.parameters():
        p.grad.fill_(float("inf"))                               # blown up after backward
    s.step(loss=1.0); s.close()
    fr = _frame0(tmp_path / "pg")
    assert fr["layers"]["fc"]["grad_norm"] is None and fr["layers"]["fc"]["nonfinite"] is True
    assert ("fc", "exploding_grad") in {(a["layer"], a["kind"]) for a in fr["alerts"]}
    assert fr["layers"]["c"]["nonfinite"] is False               # finite layers unaffected


def test_meta_reports_not_live_after_close_keep_serving(tmp_path):
    import urllib.request
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "ks", port=0)
    meta = lambda: json.loads(urllib.request.urlopen(f"http://127.0.0.1:{s.server.port}/api/meta", timeout=5).read())
    try:
        assert meta()["live"] is True
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        opt.zero_grad(); m(torch.randn(2, 1, 8, 8)).sum().backward(); opt.step(); s.step(loss=1.0)
        s.close(keep_serving=True)
        assert meta()["live"] is False             # training is over: the atlas is now a replay
    finally:
        s.server.stop()

def test_close_keep_serving_announces_end(tmp_path):
    m = Net(); s = neuralmap.watch(m, every=1, run_dir=tmp_path / "end", serve=True, port=7590)
    sent = []
    orig = s.server.publish
    s.server.publish = lambda ev, d: (sent.append(ev), orig(ev, d))
    s.step(); s.close(keep_serving=True)
    try:
        assert "end" in sent and s.source.live is False
    finally:
        s.server.stop()
