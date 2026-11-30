"""Torch census runner, probe set and session wiring (spec sections 3, 4, 5, 8, 12).

The hand-audited cases build networks whose census values are known analytically (a unit that is
provably silent on the probe, delta-kernel convs with known support boxes, edge scores by hand)
and require the census to match them exactly.
"""
import base64
import hashlib
import json
import threading
import time
import zlib

import numpy as np
import pytest
import torch
import torch.nn as nn

import neuralmap
from neuralmap.adapters.torch_adapter import TorchAdapter
from neuralmap.adapters.torch_census import CensusRunner, ProbeSet
from neuralmap.census import (FLAG_GRAD_STALE, FLAG_NO_SUPPORT, FLAG_SILENT, CensusReader)
from neuralmap.recorder import RunReader

PAD = 0xFFFFFFFF


def traced(model, *inputs):
    """The v1 traced graph of `model` (one forward pass), with the adapter's hooks removed."""
    ad = TorchAdapter(model)
    ad.active = False
    with torch.no_grad():
        model(*inputs)
    ad.close()
    assert ad.graph is not None
    return lambda: ad.graph


def census(model, probe_x, step=0, prev=None, **kw):
    probe = ProbeSet.from_inputs([probe_x], size=len(probe_x))
    runner = CensusRunner(model, traced(model, probe_x[:2]), probe, **kw)
    return runner.run(step, prev)


def layer_rows(meta, lid):
    entry = next(e for e in meta.layers if e["id"] == lid)
    return slice(entry["offset"], entry["offset"] + entry["n"]), entry


# --------------------------------------------------------------------------- hand-audited: Linear/ReLU

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.relu, self.fc2 = nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [-1., -1.]]))
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(torch.tensor([[1., -2., 3.], [0.5, 0., -1.]]))
            self.fc2.bias.zero_()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


MLP_PROBE = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., 1.]])  # x >= 0: relu unit 2 = relu(-x0-x1) = 0


def test_hand_audited_linear_relu():
    m = TinyMLP()
    m.fc2.weight.grad = torch.tensor([[3., 4., 0.], [0., 0., 0.]])
    meta, arrays, state = census(m, MLP_PROBE)
    assert [(e["id"], e["n"], e["offset"], e["censused"]) for e in meta.layers] == [
        ("fc1", 3, 0, True), ("relu", 3, 3, True), ("fc2", 2, 6, True)]
    assert meta.n == 8
    mean_abs = arrays["metrics"][:, 0].astype(np.float64)
    # fc1 = (x0, x1, -x0-x1); relu = (x0, x1, 0); fc2 = (x0 - 2 x1, 0.5 x0)
    np.testing.assert_allclose(mean_abs[:3], [1.0, 0.75, 1.75], rtol=1e-3)
    np.testing.assert_allclose(mean_abs[3:6], [1.0, 0.75, 0.0], rtol=1e-3)
    np.testing.assert_allclose(mean_abs[6:], [(1 + 2 + 1 + 0) / 4, (0.5 + 0 + 0.5 + 1) / 4], rtol=1e-3)
    silent = (arrays["flags"][:, 0] & FLAG_SILENT) != 0
    assert silent.tolist() == [False, False, False, False, False, True, False, False]
    # grad = ||dL/dW[i,:]||_2 of the neuron's own row; None grads -> NaN; all-zero grad tensor = fresh
    grad = arrays["metrics"][:, 1].astype(np.float64)
    assert np.isnan(grad[:6]).all()
    np.testing.assert_allclose(grad[6:], [5.0, 0.0])
    assert not (arrays["flags"][:, 0] & FLAG_GRAD_STALE).any()
    # top-3 probe samples of relu:0 (values 1, 0, 1, 2): sample 3, then the tie 0 < 2 by sample id
    assert arrays["top"][3].tolist() == [3, 0, 2]
    assert arrays["topv"][3].astype(float).tolist() == [2.0, 1.0, 1.0]
    # edge scores fc2 <- relu: s_ij = |W_ij| * mean|relu_j| ; mean|relu| = (1, 0.75, 0)
    assert arrays["in_id"][6].tolist() == [4, 3, 5]
    np.testing.assert_allclose(arrays["in_s"][6].astype(float), [-1.5, 1.0, 0.0])
    assert arrays["in_id"][7].tolist() == [3, 4, 5]
    np.testing.assert_allclose(arrays["in_s"][7].astype(float), [0.5, 0.0, 0.0])
    # outgoing from relu:0 to fc2:0 (1.0) and fc2:1 (0.5); only two consumers -> padded
    assert arrays["out_id"][3].tolist() == [6, 7, PAD]
    np.testing.assert_allclose(arrays["out_s"][3].astype(float), [1.0, 0.5, 0.0])
    # fc1 is fed by the model input; relu has no weight: no edges computed
    assert (arrays["in_id"][:6] == PAD).all() and (arrays["out_id"][:3] == PAD).all()
    assert (arrays["layer"][:, 0] == [0, 0, 0, 1, 1, 1, 2, 2]).all()
    assert arrays["index"][:, 0].tolist() == [0, 1, 2, 0, 1, 2, 0, 1]
    # vector layers have no support box
    assert (arrays["flags"][:, 0] & FLAG_NO_SUPPORT).all()
    assert state["ids"].shape == (8,)


def test_zeroed_grads_are_flagged_stale():
    m = TinyMLP()
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    _, arrays, _ = census(m, MLP_PROBE)
    flags = arrays["flags"][:, 0]
    assert ((flags[[0, 1, 2, 6, 7]] & FLAG_GRAD_STALE) != 0).all()
    assert (arrays["metrics"][[0, 1, 2, 6, 7], 1].astype(float) == 0).all()


# --------------------------------------------------------------------------- hand-audited: conv support

class DeltaCNN(nn.Module):
    """conv1 (3x3, pad 1) -> maxpool 2 -> conv2 (3x3, no pad); channel 0 passes the input through
    (centre-tap kernels), channel 1 has zero weights (silent)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 2, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(2, 2, 3)
        with torch.no_grad():
            for c in (self.conv1, self.conv2):
                c.weight.zero_(); c.bias.zero_()
            self.conv1.weight[0, 0, 1, 1] = 1.0
            self.conv2.weight[0, 0, 1, 1] = 1.0

    def forward(self, x):
        return self.conv2(self.pool(self.conv1(x)))


def delta_probe():
    x = torch.zeros(3, 1, 8, 8)
    x[0, 0, 2, 5], x[1, 0, 5, 2], x[2, 0, 4, 4] = 1.0, 2.0, 3.0
    return x


def test_hand_audited_conv_support_boxes():
    meta, arrays, _ = census(DeltaCNN(), delta_probe())
    box = arrays["box"].reshape(-1, 3, 4)
    flags = arrays["flags"][:, 0]
    # channel 0 of each layer: top samples 2, 1, 0 (values 3, 2, 1)
    c1, _ = layer_rows(meta, "conv1")
    p, _ = layer_rows(meta, "pool")
    c2, entry = layer_rows(meta, "conv2")
    assert entry["box"] == "support"
    for rows in (c1, p, c2):
        assert arrays["top"][rows.start].tolist() == [2, 1, 0]
        assert not flags[rows.start] & FLAG_NO_SUPPORT
    # conv1: size 3, stride 1, offset -1 ; pixels (4,4), (5,2), (2,5)
    assert box[c1.start].tolist() == [[3, 3, 6, 6], [4, 1, 7, 4], [1, 4, 4, 7]]
    # pool: size 4, stride 2, offset -1 ; pooled positions (2,2), (2,1), (1,2)
    assert box[p.start].tolist() == [[3, 3, 7, 7], [3, 1, 7, 5], [1, 3, 5, 7]]
    # conv2: size 8, stride 2, offset -1 ; positions (1,1), (1,0), (0,1), clipped to 8x8
    assert box[c2.start].tolist() == [[1, 1, 8, 8], [1, 0, 8, 7], [0, 1, 7, 8]]
    # silent channel 1 everywhere
    assert all(flags[r.start + 1] & FLAG_SILENT for r in (c1, p, c2))
    # conv edge score: s_ij = ||W[i,j]||_1 * mean|pool_j|; mean|pool_0| = mean(1, 2, 3) / 16
    assert arrays["in_id"][c2.start].tolist() == [p.start, p.start + 1, PAD]
    np.testing.assert_allclose(arrays["in_s"][c2.start].astype(float), [0.125, 0.0, 0.0])
    np.testing.assert_allclose(arrays["metrics"][p.start, 0].astype(float), 0.125)


def test_flatten_linear_support_from_weights():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 1)
            self.fc = nn.Linear(16, 2)
            self.act = nn.ReLU()
            with torch.no_grad():
                self.conv.weight.fill_(1.0); self.conv.bias.zero_()
                self.fc.weight.zero_(); self.fc.bias.fill_(1.0)
                self.fc.weight[0, 5] = 1.0           # (1, 1) in the 4x4 map
                self.fc.weight[1, 0] = 1.0           # (0, 0) ...
                self.fc.weight[1, 15] = -1.0         # ... to (3, 3)

        def forward(self, x):
            return self.act(self.fc(self.conv(x).flatten(1)))

    meta, arrays, _ = census(Net(), torch.rand(4, 1, 4, 4))
    box = arrays["box"].reshape(-1, 3, 4)
    fc, entry = layer_rows(meta, "fc")
    act, act_entry = layer_rows(meta, "act")
    assert entry["box"] == "weights" and act_entry["box"] == "weights"
    assert box[fc.start].tolist() == [[1, 1, 2, 2]] * 3
    assert box[fc.start + 1].tolist() == [[0, 0, 4, 4]] * 3
    assert box[act.start + 1].tolist() == [[0, 0, 4, 4]] * 3


def test_functional_op_breaks_support():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Conv2d(1, 2, 3, padding=1), nn.Conv2d(2, 2, 3, padding=1)

        def forward(self, x):
            return self.b(nn.functional.interpolate(self.a(x), scale_factor=2))

    meta, arrays, _ = census(Net(), torch.rand(4, 1, 6, 6))
    b, entry = layer_rows(meta, "b")
    assert entry["box"] is None and "support" in entry["support_reason"]
    assert (arrays["flags"][b, 0] & FLAG_NO_SUPPORT).all()
    a, entry = layer_rows(meta, "a")
    assert entry["box"] == "support"
    # the interpolated input is not a direct module output: no edge scores for b
    assert (arrays["in_id"][b] == PAD).all()


# --------------------------------------------------------------------------- coverage

def test_coverage_reasons():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(10, 4)
            self.pos = nn.Embedding(6, 4)          # output (T, 4): no batch axis
            self.rnn = nn.GRU(4, 4, batch_first=True)
            self.up = nn.ConvTranspose1d(4, 3, 2)
            self.head = nn.Linear(3, 5)

        def forward(self, idx):
            x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
            x, _ = self.rnn(x)
            return self.head(self.up(x.transpose(1, 2)).transpose(1, 2))

    meta, arrays, _ = census(Net(), torch.randint(0, 10, (6, 6)))
    by = {e["id"]: e for e in meta.layers}
    assert by["tok"]["censused"] and by["head"]["censused"]
    assert not by["pos"]["censused"] and "batch" in by["pos"]["reason"]
    assert not by["rnn"]["censused"] and "recurrent" in by["rnn"]["reason"]
    assert not by["up"]["censused"] and "transposed" in by["up"]["reason"]
    assert meta.n == 4 + 5 and by["pos"]["n"] == 0
    # token inputs: a sequence layer's box is the argmax token window
    tok, entry = layer_rows(meta, "tok")
    assert entry["box"] == "token"
    assert meta.provenance["coverage"][1]["id"] == "pos"


def test_embedding_gradient_metric_uses_embedding_dimensions():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(3, 5)  # vocabulary is deliberately smaller than width
            self.head = nn.Linear(5, 2)

        def forward(self, idx):
            return self.head(self.emb(idx))

    model = Net()
    inputs = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]])
    model(inputs).sum().backward()
    meta, arrays, _ = census(model, inputs)
    rows, entry = layer_rows(meta, "emb")
    assert entry["n"] == 5
    assert arrays["metrics"][rows, 1].shape == (5,)
    assert np.isfinite(arrays["metrics"][rows, 1]).all()


def test_reused_module_and_tied_params_noted():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(7, 4)
            self.fc = nn.Linear(4, 4)
            self.out = nn.Linear(4, 7)
            self.out.weight = self.emb.weight     # tied

        def forward(self, idx):
            return self.out(self.fc(self.fc(self.emb(idx))))

    meta, _, _ = census(Net(), torch.randint(0, 7, (5, 3)))
    by = {e["id"]: e for e in meta.layers}
    assert any("reused" in n for n in by["fc"]["notes"])
    assert any("tied" in n for n in by["emb"]["notes"]) and any("tied" in n for n in by["out"]["notes"])


# --------------------------------------------------------------------------- side effects

class BNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 3, 3)
        self.bn = nn.BatchNorm2d(3)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(3 * 6 * 6, 2))

    def forward(self, x):
        return self.head(self.drop(self.bn(self.conv(x))))


def test_census_leaves_training_state_untouched():
    torch.manual_seed(0)
    m = BNNet()
    m.train()
    m.head.eval()                                 # one submodule left in eval by the user
    x = torch.randn(8, 1, 8, 8)
    graph_fn = traced(m, x)                       # tracing is a training forward: before the snapshot
    m(x).sum().backward()
    flags = {n: mod.training for n, mod in m.named_modules()}
    buffers = {n: b.clone() for n, b in m.named_buffers()}
    grads = {n: p.grad.clone() for n, p in m.named_parameters()}
    weights = {n: p.detach().clone() for n, p in m.named_parameters()}
    probe = ProbeSet.from_inputs([torch.randn(10, 1, 8, 8)], size=10)
    CensusRunner(m, graph_fn, probe).run(0, None)
    assert {n: mod.training for n, mod in m.named_modules()} == flags
    for n, b in m.named_buffers():
        assert torch.equal(b, buffers[n]), n
    for n, p in m.named_parameters():
        assert torch.equal(p.grad, grads[n]) and torch.equal(p.detach(), weights[n]), n


def test_census_deterministic():
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(5, 40), nn.Tanh(), nn.Linear(40, 30))
    x = torch.randn(32, 5)
    _, a, _ = census(m, x, seed=3)
    _, b, _ = census(m, x, seed=3)
    for name in a:
        assert np.array_equal(a[name], b[name], equal_nan=True), name
    # tanh layer has a saturation fraction, others NaN
    sat = a["metrics"][:, 2].astype(float)
    assert np.isfinite(sat[40:80]).all() and np.isnan(sat[:40]).all()


def test_alignment_uses_previous_census():
    torch.manual_seed(2)
    m = nn.Sequential(nn.Linear(6, 50), nn.ReLU(), nn.Linear(50, 20))
    x = torch.randn(40, 6)
    meta0, a0, s0 = census(m, x, step=0)
    meta1, a1, _ = census(m, x, step=10, prev=s0)
    assert meta1.diagnostics["n_shared"] > 0
    assert meta1.diagnostics["alignment_rms"] < 1e-2  # same model, same probe: same geometry
    assert {c["id"] for c in meta1.clusters} == {c["id"] for c in meta0.clusters}


# --------------------------------------------------------------------------- probe set

def test_probe_from_dataloader_and_hash(tmp_path):
    ds = torch.utils.data.TensorDataset(torch.arange(50.).reshape(25, 2), torch.zeros(25))
    dl = torch.utils.data.DataLoader(ds, batch_size=4)
    p = ProbeSet.from_probe(dl, size=10)
    assert p.kind == "explicit" and p.size == 10
    assert torch.equal(p.tensors[0], torch.arange(20.).reshape(10, 2))
    p.save(tmp_path)
    meta = json.loads((tmp_path / "probe" / "meta.json").read_text())
    assert meta["hash"] == p.hash and meta["kind"] == "explicit" and meta["size"] == 10
    t = torch.load(tmp_path / "probe" / "tensors.pt")
    h = hashlib.sha256()
    for x in t:
        h.update(f"{x.dtype}|{tuple(x.shape)}|".encode()); h.update(x.contiguous().numpy().tobytes())
    assert h.hexdigest() == p.hash
    assert ProbeSet.from_probe((torch.ones(3, 2), torch.zeros(3, 4)), size=8).size == 3


def test_image_probe_sheet_and_text_probe(tmp_path):
    p = ProbeSet.from_probe(torch.rand(5, 3, 10, 12), size=256)
    p.save(tmp_path / "a")
    png = (tmp_path / "a" / "probe" / "sheet.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    meta = json.loads((tmp_path / "a" / "probe" / "meta.json").read_text())
    assert meta["input_kind"] == "image" and meta["sheet"]["tile_h"] == 10 and meta["sheet"]["cols"] == 3
    q = ProbeSet.from_probe(torch.randint(0, 3, (4, 5)), size=256)
    q.save(tmp_path / "b", decode=lambda t: "".join("abc"[i] for i in t.tolist()))
    text = json.loads((tmp_path / "b" / "probe" / "text.json").read_text())
    assert len(text["samples"]) == 4 and all(len(s) == 5 for s in text["samples"])


# --------------------------------------------------------------------------- session wiring

def train(sess, model, steps, batch=8, shape=(1, 8, 8)):
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(steps):
        x = torch.randn(batch, *shape); y = torch.randint(0, 2, (batch,))
        opt.zero_grad(); loss = nn.functional.cross_entropy(model(x), y); loss.backward(); opt.step()
        sess.step(loss=loss, inputs=x)
    sess.close()


def test_session_accumulates_training_probe_and_censuses(tmp_path):
    torch.manual_seed(0)
    m = BNNet()
    s = neuralmap.watch(m, every=1, run_dir=tmp_path / "r", serve=False, census_every=4, probe_size=20)
    train(s, m, steps=10)
    probe = json.loads((tmp_path / "r" / "probe" / "meta.json").read_text())
    assert probe["kind"] == "training" and probe["size"] == 20
    assert probe["sample_ids"][:3] == [[0, 0], [0, 1], [0, 2]] and probe["sample_ids"][-1] == [2, 3]
    idx = CensusReader(tmp_path / "r").index()
    # frames 0..9; probe complete after step 2; censuses at frames 4 and 8 (steps 3, 7) and close (9)
    assert [e["step"] for e in idx] == [3, 7, 9]
    meta = CensusReader(tmp_path / "r").meta(idx[-1]["k"])
    assert meta["provenance"]["probe"]["hash"] == probe["hash"]
    t = meta["timings"]
    assert {"forward", "statistics", "layout", "overhead_pct", "census_s"} <= set(t)
    run_meta = json.loads((tmp_path / "r" / "meta.json").read_text())
    assert run_meta["census"]["count"] == 3 and run_meta["census"]["overhead_pct"] >= 0


def test_census_every_zero_and_census_at_close(tmp_path):
    m = BNNet()
    train(neuralmap.watch(m, every=1, run_dir=tmp_path / "off", serve=False, census_every=0), m, steps=3)
    assert not (tmp_path / "off" / "census").exists() and not (tmp_path / "off" / "probe").exists()
    m = BNNet()
    s = neuralmap.watch(m, every=1, run_dir=tmp_path / "close", serve=False, census_every=1000,
                        probe=torch.randn(6, 1, 8, 8))
    train(s, m, steps=3)
    idx = CensusReader(tmp_path / "close").index()
    assert [e["step"] for e in idx] == [2]
    assert json.loads((tmp_path / "close" / "probe" / "meta.json").read_text())["kind"] == "explicit"


def png_size(b: bytes) -> tuple[int, int]:
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
    return w, h


def test_frames_carry_live_image_for_image_inputs(tmp_path):
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.r, self.c2 = nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 2, 3)
            self.fc = nn.Linear(2 * 14 * 6, 2)

        def forward(self, x):
            return self.fc(self.c2(self.r(self.c1(x))).flatten(1))

    m = CNN()
    s = neuralmap.watch(m, every=2, run_dir=tmp_path / "img", serve=False, census_every=0)
    train(s, m, steps=4, shape=(3, 16, 8))
    frames = RunReader(tmp_path / "img").get_frames()
    assert len(frames) == 2
    for f in frames:
        li = f["live_image"]
        assert png_size(base64.b64decode(li["png_b64"])) == (32, 64)   # W x H, longest side 64
        assert set(li["heat"]) == {"c1", "c2"}
        assert all(len(base64.b64decode(v)) == 256 for v in li["heat"].values())
    m = TinyMLP()
    s = neuralmap.watch(m, every=1, run_dir=tmp_path / "vec", serve=False, census_every=0)
    train(s, m, steps=2, shape=(2,))
    assert all(f["live_image"]["modality"] == "tabular" for f in RunReader(tmp_path / "vec").get_frames())


def test_png_encoder_roundtrip():
    from neuralmap.protocol import png_bytes
    a = (np.arange(6 * 5 * 3) % 256).astype(np.uint8).reshape(6, 5, 3)
    b = png_bytes(a)
    assert png_size(b) == (5, 6)
    # decode the single IDAT (filter byte 0 per row)
    i = b.index(b"IDAT")
    n = int.from_bytes(b[i - 4:i], "big")
    raw = zlib.decompress(b[i + 4:i + 4 + n])
    rows = np.frombuffer(raw, np.uint8).reshape(6, 1 + 5 * 3)
    assert (rows[:, 0] == 0).all() and np.array_equal(rows[:, 1:].reshape(6, 5, 3), a)


# --------------------------------------------------------------------------- server

def http(url, headers=None):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_probe_endpoints_and_live_census_event(tmp_path):
    torch.manual_seed(0)
    m = BNNet()
    s = neuralmap.watch(m, every=1, run_dir=tmp_path / "live", port=0, census_every=2,
                        probe=torch.randn(6, 1, 8, 8))
    events = []
    publish = s.server.publish
    s.server.publish = lambda ev, data: (events.append((ev, data)), publish(ev, data))
    try:
        opt = torch.optim.SGD(m.parameters(), lr=0.05)
        for _ in range(4):
            x = torch.randn(8, 1, 8, 8)
            opt.zero_grad(); loss = m(x).sum(); loss.backward(); opt.step(); s.step(loss=loss, inputs=x)
        base = f"http://127.0.0.1:{s.server.port}"
        code, _, body = http(base + "/api/probe/meta")
        assert code == 200 and json.loads(body)["kind"] == "explicit"
        code, h, body = http(base + "/api/probe/sheet.png")
        assert code == 200 and h["Content-Type"] == "image/png" and body[:4] == b"\x89PNG"
        assert http(base + "/api/probe/text")[0] == 404           # image probe: no text
        code, _, body = http(base + "/api/census")
        ks = [e["k"] for e in json.loads(body)["censuses"]]
        assert code == 200 and len(ks) == 2
        code, _, body = http(f"{base}/api/census/{ks[-1]}/flags")
        assert code == 200 and body == CensusReader(tmp_path / "live").raw_bytes(ks[-1], "flags")
    finally:
        s.close()
    census_events = [d for ev, d in events if ev == "census"]
    assert [d["step"] for d in census_events] == [1, 3]
    assert [d["k"] for d in census_events] == ks


class AblationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.r, self.b = nn.Linear(1, 2, bias=False), nn.ReLU(), nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.a.weight.copy_(torch.tensor([[1.], [2.]]))
            self.b.weight.copy_(torch.tensor([[3., 4.]]))

    def forward(self, x):
        return self.b(self.r(self.a(x)))


def test_ablation_matches_analytic_delta_and_loss():
    model = AblationNet()
    x = torch.tensor([[1.], [2.]])
    targets = torch.zeros(2, 1)
    probe = ProbeSet.from_inputs([x], size=2)
    runner = CensusRunner(model, traced(model, x), probe,
                          loss_fn=lambda out, target: ((out - target) ** 2).mean(),
                          probe_targets=targets)
    result = runner.ablate("a:0")
    by_layer = {item["layer"]: item["neurons"] for item in result["downstream"]}
    assert by_layer["r"][0]["index"] == 0 and by_layer["r"][0]["mean_abs_delta"] == 1.5
    assert by_layer["b"][0]["mean_abs_delta"] == 4.5
    assert result["delta_loss"] is not None and result["delta_loss"] < 0


def test_ablation_preserves_module_modes_batchnorm_and_grads():
    torch.manual_seed(3)
    model = BNNet().train()
    model.head.eval()
    x = torch.randn(4, 1, 8, 8)
    graph_fn = traced(model, x)
    model(x).sum().backward()
    modes = {m: m.training for m in model.modules()}
    buffers = {n: b.clone() for n, b in model.named_buffers()}
    grads = {n: p.grad.clone() if p.grad is not None else None for n, p in model.named_parameters()}
    runner = CensusRunner(model, graph_fn, ProbeSet.from_inputs([x], size=4))
    assert runner.ablate("conv:0")["downstream"]
    assert {m: m.training for m in model.modules()} == modes
    assert all(torch.equal(b, dict(model.named_buffers())[n]) for n, b in buffers.items())
    assert all((p.grad is None) == (grads[n] is None) and
               (p.grad is None or torch.equal(p.grad, grads[n]))
               for n, p in model.named_parameters())


def test_erf_for_single_conv_matches_kernel_footprint():
    class OneConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 3, bias=False)
            with torch.no_grad():
                self.conv.weight.fill_(1)

        def forward(self, x):
            return self.conv(x)

    model = OneConv()
    x = torch.ones(4, 1, 3, 3)
    runner = CensusRunner(model, traced(model, x), ProbeSet.from_inputs([x], size=4))
    result = runner.erf("conv:0")
    assert len(result["maps"]) == 3
    raw = base64.b64decode(result["maps"][0]["map_b64"])
    assert len(raw) == 32 * 32 and min(raw) == max(raw) == 255


def test_live_action_runs_on_next_session_step(tmp_path):
    model = AblationNet()
    x = torch.tensor([[1.], [2.]])
    session = neuralmap.watch(model, every=1, run_dir=tmp_path / "live-action", port=0,
                              token="secret", census_every=0, probe=x)
    try:
        model(x); session.step(inputs=x)  # establish the graph and drain training stats
        base = f"http://127.0.0.1:{session.server.port}/api/ablate?token=secret&neuron=a:0"
        results = []
        thread = threading.Thread(target=lambda: results.append(http(base)))
        thread.start()
        deadline = time.monotonic() + 2
        while session._action_queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not session._action_queue.empty()
        model(x); session.step(inputs=x)
        thread.join(5)
        assert results and results[0][0] == 200 and json.loads(results[0][2])["neuron"] == "a:0"
    finally:
        session.close()


def test_live_erf_endpoint_runs_on_next_step(tmp_path):
    class OneConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 3, bias=False)
            with torch.no_grad():
                self.conv.weight.fill_(1)

        def forward(self, x):
            return self.conv(x)

    model = OneConv()
    x = torch.ones(4, 1, 3, 3)
    session = neuralmap.watch(model, every=1, run_dir=tmp_path / "live-erf", port=0,
                              token="secret", census_every=0, probe=x)
    try:
        model(x); session.step(inputs=x)
        url = f"http://127.0.0.1:{session.server.port}/api/erf?token=secret&neuron=conv:0"
        results = []
        thread = threading.Thread(target=lambda: results.append(http(url)))
        thread.start()
        deadline = time.monotonic() + 2
        while session._action_queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not session._action_queue.empty()
        model(x); session.step(inputs=x)
        thread.join(5)
        assert results and results[0][0] == 200
        assert len(json.loads(results[0][2])["maps"][0]["map_b64"]) == 1368
    finally:
        session.close()
