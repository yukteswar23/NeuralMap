# NeuralMap v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pip-installable `neuralmap` package that hooks a PyTorch model during training, records a framework-neutral stream of per-layer statistics, serves a live three.js 3D brain atlas with a scientific inspector, and produces a headless matplotlib report.

**Architecture:** `protocol.py` defines the only data contract. The torch adapter (`adapters/torch_adapter.py` + `adapters/torch_stats.py`) produces `Graph` and `Frame` objects; `analysis.py` adds alerts, role labels, top-k inputs; `recorder.py` persists runs; `server.py` (stdlib HTTP + SSE) serves JSON and the static web app; `web/` is plain ES modules + vendored three.js (no build step); `report.py` renders figures offline.

**Tech Stack:** Python ≥3.10, torch ≥2.0, numpy, matplotlib; pytest; three.js 0.187.0 vendored; vanilla JS ES modules.

## Global Constraints

- Runtime dependencies: `numpy`, `matplotlib` only. `torch` is an optional extra (`neuralmap[torch]`); importing `neuralmap.protocol`, `recorder`, `server`, `report`, `analysis` must work without torch.
- No websocket library. Server = `http.server.ThreadingHTTPServer` + Server-Sent Events.
- Server binds `127.0.0.1` by default; `--host 0.0.0.0` requires a token (auto-generated with `secrets.token_urlsafe(16)`).
- Port fallback: try `port … port+10`.
- Hook failures never crash training: catch, log once per layer via `logging.getLogger("neuralmap")`, mark layer `meta["unsupported"]=True`.
- Non-finite stats are serialised as JSON `null`.
- Max sampled units per layer: 128. Histogram bins: 32. Feature-map / attention thumbnails: 16×16 uint8, base64.
- Palette: black `#000000`, blue `#1f3bff`, yellow `#f4e409`, red `#ff2a1f`, white `#f2f2f2`, grey `#3a3a3a`.
- Web: no bundler, no npm runtime deps; three.js and addons vendored under `neuralmap/web/vendor/` and loaded via an import map.
- Report figures: PDF + PNG at 300 dpi, consistent style (one rcParams block in `report.py`).
- Run directory layout: `meta.json`, `graph.json`, `frames.ndjson`, `topk.json`, `roles.json`. Default location `./.neuralmap/runs/<YYYYmmdd-HHMMSS>-<name>/`.
- Commit after each task. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Windows dev machine: use forward slashes / `pathlib`; tests must pass on Windows.

## File Map

```
pyproject.toml
README.md
neuralmap/
  __init__.py            exports watch, Session, __version__
  __main__.py            python -m neuralmap -> cli.main()
  protocol.py            dataclasses + (de)serialisation
  synth.py               torch-free synthetic run generator (dev fixture for web + tests)
  analysis.py            Analyzer (alerts, roles), TopK
  recorder.py            Recorder, RunReader
  server.py              AtlasServer, MemorySource
  session.py             Session, watch()  (framework-agnostic orchestration)
  report.py              generate_report()
  cli.py                 serve / report / demo / synth
  adapters/__init__.py
  adapters/torch_stats.py  tensor -> LayerStats pieces
  adapters/torch_adapter.py TorchAdapter: tracing graph, hooks, grads, update ratio
  demos/__init__.py
  demos/chargpt.py
  demos/mnist.py
  web/index.html
  web/vendor/...           three.module.js + addons
  web/src/*.js
tests/
  test_protocol.py test_synth.py test_torch_stats.py test_graph.py
  test_analysis.py test_recorder.py test_server.py test_session.py
  test_report.py test_demos.py test_web_assets.py
```

---

### Task 1: Scaffold, protocol, synthetic run generator

**Files:**
- Create: `pyproject.toml`, `neuralmap/__init__.py`, `neuralmap/protocol.py`, `neuralmap/synth.py`, `neuralmap/adapters/__init__.py` (empty), `tests/test_protocol.py`, `tests/test_synth.py`, `.gitignore`

**Interfaces — Produces:**
```python
# neuralmap/protocol.py
KINDS = ("linear","conv","attention","embedding","norm","activation","pool","other")
ALERT_KINDS = ("dead","saturated","vanishing_grad","exploding_grad","stalled","loss_spike")

@dataclass
class LayerNode:
    id: str; kind: str; label: str
    in_shape: list[int] | None; out_shape: list[int] | None
    params: int; n_units: int; sampled_units: list[int]; depth: int
    meta: dict = field(default_factory=dict)

@dataclass
class Edge:
    src: str; dst: str; kind: str = "data"      # "data" | "skip"

@dataclass
class Graph:
    model_name: str; framework: str; param_count: int
    nodes: list[LayerNode]; edges: list[Edge]

@dataclass
class LayerStats:
    act_mean: float | None; act_std: float | None
    act_hist: list[int]; hist_edges: list[float]        # len 32 / 33
    dead_frac: float; sat_frac: float
    unit_act: list[float]                               # mean |act| per sampled unit
    grad_norm: float | None = None
    weight_norm: float | None = None
    update_ratio: float | None = None
    nonfinite: bool = False
    feature_maps: list[str] | None = None               # base64 16x16 uint8, <=8
    attn: dict | None = None    # {"patterns":[b64 16x16 per head],"entropy":[..],"diag":[..],"prev":[..],"first":[..]}

@dataclass
class Alert:
    step: int; layer: str | None; kind: str; message: str; evidence: dict

@dataclass
class Frame:
    step: int; t: float; loss: float | None
    layers: dict[str, LayerStats]
    alerts: list[Alert] = field(default_factory=list)

def clean(x): ...                    # recursively: non-finite float -> None; numpy scalars -> python; tuples -> lists
def to_dict(obj) -> dict              # dataclasses.asdict + clean
def graph_from_dict(d: dict) -> Graph
def frame_from_dict(d: dict) -> Frame
def encode_u8_16x16(arr) -> str       # numpy (16,16) float -> min-max to uint8 -> base64 str
def decode_u8_16x16(s: str) -> np.ndarray  # (16,16) uint8

# neuralmap/synth.py
def synth_run(run_dir: Path, steps: int = 400, every: int = 10, seed: int = 0) -> Path
```
`synth_run` writes a full run directory (layout per Global Constraints) for a fake 10-layer transformer-ish model (embedding, 2×[norm, attention, norm, linear, activation, linear], norm, linear head) with plausible evolving stats: loss decays exponentially with noise, one linear layer's dead_frac climbs to 0.8 after step 200, attention heads with distinct patterns (diagonal, previous-token, first-token, uniform), one `vanishing_grad` alert, roles.json and topk.json populated (topk samples are strings). Graph includes 2 skip edges. It writes JSON directly (no recorder dependency yet) using `to_dict`.

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "neuralmap"
version = "0.1.0"
description = "A live 3D brain atlas of neural networks while they train."
requires-python = ">=3.10"
dependencies = ["numpy>=1.24", "matplotlib>=3.7"]

[project.optional-dependencies]
torch = ["torch>=2.0"]
dev = ["pytest>=7"]

[project.scripts]
neuralmap = "neuralmap.cli:main"

[tool.setuptools.packages.find]
include = ["neuralmap*"]

[tool.setuptools.package-data]
neuralmap = ["web/**/*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`.gitignore`: `__pycache__/`, `*.egg-info/`, `.neuralmap/`, `.pytest_cache/`, `report_out/`, `data/`.

- [ ] **Step 2: Write failing tests**

```python
# tests/test_protocol.py
import json, math
import numpy as np
from neuralmap.protocol import (LayerNode, Edge, Graph, LayerStats, Alert, Frame,
    to_dict, graph_from_dict, frame_from_dict, clean, encode_u8_16x16, decode_u8_16x16)

def _graph():
    n = LayerNode(id="fc1", kind="linear", label="Linear(4→8)", in_shape=[2,4], out_shape=[2,8],
                  params=40, n_units=8, sampled_units=list(range(8)), depth=0)
    return Graph(model_name="M", framework="torch", param_count=40, nodes=[n], edges=[Edge("fc1","fc1","skip")])

def test_graph_roundtrip_json():
    g = _graph()
    d = json.loads(json.dumps(to_dict(g)))
    g2 = graph_from_dict(d)
    assert g2 == g

def test_frame_roundtrip_and_nonfinite_to_null():
    s = LayerStats(act_mean=float("nan"), act_std=1.0, act_hist=[0]*32, hist_edges=[0.0]*33,
                   dead_frac=0.0, sat_frac=0.0, unit_act=[1.0, float("inf")], grad_norm=np.float32(2.0))
    f = Frame(step=3, t=1.5, loss=0.7, layers={"fc1": s},
              alerts=[Alert(step=3, layer="fc1", kind="dead", message="m", evidence={"x": 1})])
    d = to_dict(f)
    text = json.dumps(d, allow_nan=False)        # must not raise
    d2 = json.loads(text)
    assert d2["layers"]["fc1"]["act_mean"] is None
    assert d2["layers"]["fc1"]["unit_act"] == [1.0, None]
    assert isinstance(d2["layers"]["fc1"]["grad_norm"], float)
    f2 = frame_from_dict(d2)
    assert f2.alerts[0].kind == "dead" and f2.layers["fc1"].act_std == 1.0

def test_clean_nested():
    assert clean({"a": (1, float("-inf"), [np.int64(3)])}) == {"a": [1, None, [3]]}

def test_u8_codec():
    a = np.linspace(0, 1, 256).reshape(16, 16)
    s = encode_u8_16x16(a)
    b = decode_u8_16x16(s)
    assert b.shape == (16, 16) and b.dtype == np.uint8 and b[0,0] == 0 and b[-1,-1] == 255
    assert decode_u8_16x16(encode_u8_16x16(np.zeros((16,16)))).max() == 0
```

```python
# tests/test_synth.py
import json
from neuralmap.synth import synth_run
from neuralmap.protocol import graph_from_dict, frame_from_dict

def test_synth_run_layout(tmp_path):
    rd = synth_run(tmp_path / "run", steps=200, every=10)
    for f in ["meta.json","graph.json","frames.ndjson","topk.json","roles.json"]:
        assert (rd / f).exists(), f
    g = graph_from_dict(json.loads((rd/"graph.json").read_text()))
    kinds = {n.kind for n in g.nodes}
    assert {"embedding","attention","linear","norm","activation"} <= kinds
    assert any(e.kind == "skip" for e in g.edges)
    lines = (rd/"frames.ndjson").read_text().strip().splitlines()
    assert len(lines) == 20
    fr = frame_from_dict(json.loads(lines[-1]))
    assert set(fr.layers) == {n.id for n in g.nodes}
    att = next(n for n in g.nodes if n.kind == "attention")
    assert len(fr.layers[att.id].attn["patterns"]) == att.n_units
```

- [ ] **Step 3: Run tests — expect ImportError FAIL**: `python -m pytest tests/test_protocol.py tests/test_synth.py -q`
- [ ] **Step 4: Implement `protocol.py`, `synth.py`, `neuralmap/__init__.py`** (`__version__ = "0.1.0"`; `watch`/`Session` exported lazily via `__getattr__` importing `neuralmap.session` so the package imports without torch). `frame_from_dict` must rebuild `LayerStats` and `Alert` objects; unknown keys ignored.
- [ ] **Step 5: `pip install -e .[dev]` then run tests — expect PASS**
- [ ] **Step 6: Commit** `feat: protocol, synthetic run generator, packaging`

---

### Task 2: Torch tensor statistics

**Files:** Create `neuralmap/adapters/torch_stats.py`, `tests/test_torch_stats.py`

**Interfaces:**
- Consumes: `LayerStats`, `encode_u8_16x16` from Task 1.
- Produces:
```python
def select_units(n_units: int, k: int = 128) -> list[int]          # all if n<=k else evenly spaced deterministic np.linspace(0,n-1,k).round().astype(int) unique
def per_sample_units(act: Tensor, kind: str) -> Tensor              # -> (B, n_units) float32
    # conv (B,C,*spatial): amax over spatial of |act|? NO: mean over spatial (signed) -> (B,C)
    # attention/other with ndim>=3 (B,T,F): amax over T of act  -> (B,F)
    # ndim==2: as is; ndim==1: unsqueeze(0)
def flat_values(act: Tensor, max_values: int = 65536) -> Tensor     # flatten, deterministic stride subsample, float32
def init_hist_edges(values: Tensor, bins: int = 32) -> list[float]  # r = 1.5*max|v| (r=1 if 0 or nonfinite); linspace(-r, r, bins+1); if all v>=0 use linspace(0, r, ...)
def histogram(values: Tensor, edges: list[float]) -> list[int]      # values clamped into [edges[0], edges[-1]]; len(edges)-1 counts
def activation_stats(act: Tensor, kind: str, sampled: list[int], edges: list[float] | None,
                     saturating: str | None = None) -> tuple[LayerStats, list[float], Tensor]
    # returns (stats with grad/weight fields None, edges used, per-sample (B, len(sampled)) tensor for top-k)
    # dead unit: max over batch of |per_sample[:,u]| < 1e-6   -> dead_frac over sampled units
    # sat: saturating=="tanh": frac |v|>0.97 ; "sigmoid": frac v<0.015 or v>0.985 ; else 0.0
    # unit_act: mean over batch of |per_sample| per sampled unit
    # nonfinite: True if any non-finite in values; then act_mean/std None, NaNs replaced by 0 before hist
def feature_maps(act: Tensor, sampled: list[int], max_maps: int = 8) -> list[str]
    # act (B,C,H,W): sample 0, first `max_maps` of sampled channels, adaptive_avg_pool2d to 16x16, encode_u8_16x16 each
def attention_summary(weights: Tensor) -> dict
    # weights (B,H,T,S) or (B,T,S) (treated H=1). Uses sample-mean over B.
    # patterns: adaptive_avg_pool2d -> 16x16 per head, encoded
    # entropy: mean over query rows of -sum p log p, normalised by log(S)  -> [0,1]
    # diag: mean over rows i<min(T,S) of p[i,i]; prev: mean over rows i>=1 of p[i,i-1]; first: mean over rows of p[:,0]
    # all lists of python floats, len H
```

- [ ] **Step 1: Write failing tests**

```python
# tests/test_torch_stats.py
import math, torch
from neuralmap.adapters.torch_stats import (select_units, per_sample_units, flat_values,
    init_hist_edges, histogram, activation_stats, feature_maps, attention_summary)
from neuralmap.protocol import decode_u8_16x16

def test_select_units():
    assert select_units(5) == [0,1,2,3,4]
    s = select_units(1000, 128)
    assert len(s) == 128 and s[0] == 0 and s[-1] == 999 and s == sorted(set(s))

def test_per_sample_shapes():
    assert per_sample_units(torch.randn(4,3,8,8), "conv").shape == (4,3)
    assert per_sample_units(torch.randn(4,10,6), "linear").shape == (4,6)
    assert per_sample_units(torch.randn(4,6), "linear").shape == (4,6)

def test_hist_counts_sum():
    v = torch.randn(1000)
    e = init_hist_edges(v)
    assert len(e) == 33 and e[0] < 0 < e[-1]
    assert sum(histogram(v, e)) == 1000
    assert init_hist_edges(torch.rand(10))[0] == 0.0

def test_dead_and_sat():
    act = torch.zeros(8, 4); act[:, 0] = 1.0           # units 1..3 dead
    st, edges, ps = activation_stats(act, "activation", [0,1,2,3], None)
    assert st.dead_frac == 0.75 and ps.shape == (8,4)
    t = torch.full((8,4), 0.99)
    st2, _, _ = activation_stats(t, "activation", [0,1,2,3], None, saturating="tanh")
    assert st2.sat_frac == 1.0

def test_nonfinite_flag():
    a = torch.randn(4,4); a[0,0] = float("nan")
    st, _, _ = activation_stats(a, "linear", [0,1,2,3], None)
    assert st.nonfinite and st.act_mean is None and sum(st.act_hist) == 16

def test_feature_maps():
    fm = feature_maps(torch.randn(2,10,28,28), list(range(10)))
    assert len(fm) == 8 and decode_u8_16x16(fm[0]).shape == (16,16)

def test_attention_summary_previous_token():
    T = 20
    w = torch.zeros(2, 1, T, T)
    w[:, 0, 0, 0] = 1
    for i in range(1, T): w[:, 0, i, i-1] = 1
    s = attention_summary(w)
    assert s["prev"][0] > 0.9 and s["diag"][0] < 0.1 and s["entropy"][0] < 0.05
    u = attention_summary(torch.full((1, 2, T, T), 1.0 / T))
    assert all(abs(x - 1.0) < 1e-4 for x in u["entropy"]) and len(u["patterns"]) == 2
```

- [ ] **Step 2: Run — FAIL**: `python -m pytest tests/test_torch_stats.py -q`
- [ ] **Step 3: Implement** per interface comments. All functions wrap work in `torch.no_grad()` and call `.detach().float()`; reductions on the tensor's device, only small results go `.cpu()`.
- [ ] **Step 4: Run — PASS**
- [ ] **Step 5: Commit** `feat: torch activation/attention statistics`

---

### Task 3: Torch graph tracer

**Files:** Create `neuralmap/adapters/torch_adapter.py` (graph part), `tests/test_graph.py`

**Interfaces:**
- Consumes: `LayerNode`, `Edge`, `Graph` (Task 1); `select_units` (Task 2).
- Produces:
```python
def classify(module) -> str | None     # kind, or None = skip (Dropout, Identity, Flatten, containers)
    # Linear/LazyLinear/Bilinear->linear; Conv1d/2d/3d/ConvTranspose*->conv; MultiheadAttention or class name
    # containing "attention"/"attn" (case-insens.)->attention; Embedding/EmbeddingBag->embedding;
    # LayerNorm/BatchNorm*/GroupNorm/InstanceNorm*/RMSNorm (by class name contains "Norm")->norm;
    # ReLU/GELU/Tanh/Sigmoid/SiLU/LeakyReLU/ELU/Softmax/Mish/Softplus/Hardswish->activation;
    # *Pool*->pool; Dropout*/Identity/Flatten/Unflatten->None; other leaf with params->other; other leaf w/o params->None
def candidate_modules(model) -> dict[str, nn.Module]
    # walk named_modules; attention-kind modules are taken as leaves (their descendants excluded);
    # otherwise modules with no children whose classify() is not None. Root module excluded unless it is itself a leaf.
def n_units_for(module, kind, out_shape) -> int
    # linear out_features; conv out_channels; embedding embedding_dim; attention: first int attr among
    # num_heads, n_head, n_heads, heads (default 1); else out_shape[1] if len==4 else out_shape[-1] (1 if None)
def saturating_for(module) -> str | None   # "tanh" | "sigmoid" | None

class GraphTracer:
    def __init__(self, model, max_units: int = 128)
    modules: dict[str, nn.Module]
    def attach(self) -> None          # registers forward hooks recording one forward pass
    def done(self) -> bool
    def build(self) -> Graph          # call after the first forward pass completes
    def detach(self) -> None
```
Tracing rules: during the first forward pass, each candidate's forward hook records (in call order, first call only) `in_shape` (first tensor input's shape), `out_shape` (first tensor in output — if tuple, element 0), and edges: for each tensor in inputs whose `id()` is in `producer` (id→node id, built from outputs of earlier candidates), add `Edge(src, dst)`. Keep a strong reference list to recorded outputs during tracing so ids are not reused. A node with no matched inbound edge and depth>0 gets `Edge(prev_node_in_call_order, node)`. Any edge whose `depth(dst) - depth(src) > 1` gets `kind="skip"`. Deduplicate edges. `done()` becomes True when the root module's forward returns (register a forward hook on the root). Nodes never called are dropped. `label` = e.g. `"Linear 64→256"`, `"Conv2d 1→16 k3"`, `"Attention ×4h"`, otherwise class name. `params` = sum numel of the module's parameters (recursive for attention leaves). `meta` includes `class`, and `saturating` when not None, and `n_heads` for attention.

- [ ] **Step 1: Failing tests**

```python
# tests/test_graph.py
import torch, torch.nn as nn
from neuralmap.adapters.torch_adapter import GraphTracer, classify

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 3))
    def forward(self, x): return self.net(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 3, padding=1); self.a = nn.ReLU(); self.p = nn.MaxPool2d(2)
        self.fc = nn.Linear(8*4*4, 10)
    def forward(self, x): return self.fc(torch.flatten(self.p(self.a(self.c1(x))), 1))

class Block(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.ln = nn.LayerNorm(d); self.attn = nn.MultiheadAttention(d, 4, batch_first=True); self.ff = nn.Linear(d, d)
    def forward(self, x):
        h = self.ln(x)
        a = self.attn(h, h, h)[0]
        return self.ff(x) + a          # ff consumes the block input directly -> skip edge emb -> b.ff

class TinyT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 16); self.b = Block(); self.head = nn.Linear(16, 20)
    def forward(self, idx): 
        e = self.emb(idx)
        return self.head(self.b(e) + e)

def trace(model, x):
    t = GraphTracer(model); t.attach(); model(x); assert t.done(); g = t.build(); t.detach(); return g

def test_classify():
    assert classify(nn.Dropout()) is None and classify(nn.ReLU()) == "activation"
    assert classify(nn.MultiheadAttention(8, 2)) == "attention"

def test_mlp_graph():
    g = trace(MLP(), torch.randn(2, 4))
    assert [n.kind for n in g.nodes] == ["linear", "activation", "linear"]
    assert [(e.src, e.dst) for e in g.edges] == [("net.0","net.1"), ("net.1","net.3")]
    assert g.nodes[0].n_units == 16 and g.param_count == 4*16+16+16*3+3
    assert g.nodes[0].out_shape == [2, 16]

def test_cnn_graph():
    g = trace(CNN(), torch.randn(2, 1, 8, 8))
    kinds = {n.id: n.kind for n in g.nodes}
    assert kinds == {"c1": "conv", "a": "activation", "p": "pool", "fc": "linear"}
    assert g.nodes[0].n_units == 8
    assert ("p", "fc") in [(e.src, e.dst) for e in g.edges]     # fallback chain through flatten

def test_transformer_graph_attention_leaf_and_skip():
    g = trace(TinyT(), torch.randint(0, 20, (2, 5)))
    ids = [n.id for n in g.nodes]
    assert "b.attn" in ids and not any(i.startswith("b.attn.") for i in ids)
    att = next(n for n in g.nodes if n.id == "b.attn")
    assert att.kind == "attention" and att.n_units == 4 and att.meta["n_heads"] == 4
    assert any(e.kind == "skip" for e in g.edges)
```

- [ ] **Step 2: Run — FAIL**
- [ ] **Step 3: Implement.** Note: `nn.MultiheadAttention` contains `out_proj` (NonDynamicallyQuantizableLinear) — excluded because the attention module is a leaf.
- [ ] **Step 4: Run — PASS** (`python -m pytest tests/test_graph.py -q`)
- [ ] **Step 5: Commit** `feat: torch graph tracer`

---

### Task 4: Analysis engine (alerts, roles, top-k)

**Files:** Create `neuralmap/analysis.py`, `tests/test_analysis.py`

**Interfaces:**
- Consumes: `Graph`, `Frame`, `LayerStats`, `Alert` (Task 1).
- Produces:
```python
class Analyzer:
    def __init__(self, graph: Graph, dead_k: int = 5, spike_window: int = 20)
    def update(self, frame: Frame) -> list[Alert]   # computes new alerts, appends them to frame.alerts, returns them
    def roles(self) -> dict[str, dict]              # {layer_id: {"role": str, "evidence": str, "hypothesis": bool, "heads": [ {"head": int, "role": str, "evidence": str} ]?}}

class TopK:
    def __init__(self, k: int = 8)
    def offer(self, layer: str, unit: int, value: float, step: int, sample) -> None   # keep k largest values per (layer, unit); sample is JSON-able (str or dict)
    def to_dict(self) -> dict      # {layer: {str(unit): [{"value","step","sample"}, ... sorted desc]}}
```
Alert rules (evaluated per frame; an alert for a (layer, kind) fires only on the transition from inactive→active; it becomes inactive when its condition is false on a later frame):
- `dead`: `dead_frac > 0.5` on `dead_k` consecutive frames. evidence `{"dead_frac":…, "frames": dead_k}`.
- `saturated`: `sat_frac > 0.5` on `dead_k` consecutive frames.
- `vanishing_grad`: `grad_norm` not None and (`< 1e-7` or `< median/1000`), median over layers with non-None grad_norm in that frame (needs ≥3 such layers for the median test).
- `exploding_grad`: `nonfinite` True, or grad_norm `> 100*median` (≥3 layers).
- `stalled`: `update_ratio` not None and `< 1e-5`.
- `loss_spike` (layer None): ≥10 previous losses in window and `loss > mean + 3*std` of the previous `spike_window` losses.
Messages are short human sentences, e.g. `"net.1: 82% of units dead for 5 sampled steps"`.
Roles (from latest frame + counters):
- active `dead` → role `"dead layer"`, hypothesis False.
- active `vanishing_grad` → `"gradient bottleneck"`, hypothesis False.
- active `saturated` → `"saturated"`, hypothesis False.
- attention layer: per head h from `attn`: `prev>0.4`→`"previous-token head"`; `diag>0.5`→`"self/current-token head"`; `first>0.5`→`"attention-sink head"`; `entropy>0.9`→`"broad averaging head"`; `entropy<0.3`→`"sharp/focused head"`; else `"mixed head"`. Evidence e.g. `"prev=0.62, entropy=0.21"`. Layer role = `"attention: " + most common head role`, hypothesis True.
- else `"healthy {kind}"`, hypothesis False, evidence `"dead=3%, grad=1.2e-03, upd=4.1e-04"`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_analysis.py
from neuralmap.protocol import LayerNode, Graph, LayerStats, Frame
from neuralmap.analysis import Analyzer, TopK

def node(i, kind="linear"):
    return LayerNode(id=i, kind=kind, label=i, in_shape=None, out_shape=None, params=1, n_units=4,
                     sampled_units=[0,1,2,3], depth=0)

def st(dead=0.0, grad=1e-2, upd=1e-3, attn=None, nonfinite=False):
    return LayerStats(act_mean=0.0, act_std=1.0, act_hist=[0]*32, hist_edges=[0.0]*33, dead_frac=dead,
                      sat_frac=0.0, unit_act=[1.0]*4, grad_norm=grad, update_ratio=upd, attn=attn, nonfinite=nonfinite)

G = Graph("m", "torch", 4, [node("a"), node("b"), node("c"), node("att", "attention")], [])

def frame(step, loss=1.0, **over):
    layers = {k: st() for k in ["a","b","c"]}
    layers["att"] = st(attn={"patterns": [], "entropy": [0.2, 0.95], "diag": [0.1, 0.05], "prev": [0.7, 0.05], "first": [0.1, 0.05]})
    layers.update(over)
    return Frame(step=step, t=0.0, loss=loss, layers=layers)

def test_dead_fires_once_after_k():
    an = Analyzer(G, dead_k=3)
    kinds = [[a.kind for a in an.update(frame(i, a=st(dead=0.8)))] for i in range(5)]
    assert kinds == [[], [], ["dead"], [], []]
    assert an.roles()["a"]["role"] == "dead layer"

def test_vanishing_and_exploding():
    an = Analyzer(G)
    al = an.update(frame(0, a=st(grad=1e-9), b=st(grad=1e3)))
    k = {(x.layer, x.kind) for x in al}
    assert ("a", "vanishing_grad") in k and ("b", "exploding_grad") in k
    al2 = an.update(frame(1, c=st(nonfinite=True, grad=None)))
    assert ("c", "exploding_grad") in {(x.layer, x.kind) for x in al2}

def test_stalled_and_loss_spike():
    an = Analyzer(G)
    for i in range(12): an.update(frame(i, loss=1.0 + 0.01*(i % 2)))
    al = an.update(frame(12, loss=5.0, a=st(upd=1e-7)))
    kinds = {x.kind for x in al}
    assert {"loss_spike", "stalled"} <= kinds
    assert next(x for x in al if x.kind == "loss_spike").layer is None

def test_attention_head_roles():
    an = Analyzer(G); an.update(frame(0))
    r = an.roles()["att"]
    assert r["hypothesis"] is True
    assert [h["role"] for h in r["heads"]] == ["previous-token head", "broad averaging head"]
    assert an.roles()["b"]["role"] == "healthy linear"

def test_topk():
    t = TopK(k=2)
    for v in [0.1, 0.9, 0.5]: t.offer("a", 3, v, step=1, sample=f"s{v}")
    d = t.to_dict()
    assert [e["value"] for e in d["a"]["3"]] == [0.9, 0.5] and d["a"]["3"][0]["sample"] == "s0.9"
```

- [ ] **Step 2: Run — FAIL**  - [ ] **Step 3: Implement**  - [ ] **Step 4: Run — PASS**
- [ ] **Step 5: Commit** `feat: analysis engine (alerts, roles, top-k)`

---

### Task 5: Recorder and RunReader

**Files:** Create `neuralmap/recorder.py`, `tests/test_recorder.py`

**Interfaces:**
- Consumes: `to_dict`, `Graph`, `Frame`.
- Produces:
```python
def default_run_dir(name: str, root: Path | str = ".neuralmap/runs") -> Path   # root/<YYYYmmdd-HHMMSS>-<name>, created; suffix -2, -3 if exists

class Recorder:
    def __init__(self, run_dir: Path)       # mkdir parents
    def write_meta(self, meta: dict) -> None    # meta.json (overwrite)
    def write_graph(self, graph: Graph) -> None
    def write_frame(self, frame: Frame) -> None # append one JSON line, flush
    def write_topk(self, topk: dict) -> None
    def write_roles(self, roles: dict) -> None
    def close(self) -> None
    # all JSON writes for whole-files go to tmp then os.replace (atomic)

class RunReader:          # also satisfies the server "source" protocol
    live = False
    def __init__(self, run_dir: Path)
    def get_meta(self) -> dict          # {} if missing
    def get_graph(self) -> dict | None
    def get_frames(self, start: int = 0) -> list[dict]   # frames[start:], incremental: caches parsed lines and file offset, ignores a trailing partial line
    def get_topk(self) -> dict
    def get_roles(self) -> dict
```

- [ ] **Step 1: Failing tests**

```python
# tests/test_recorder.py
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
```

- [ ] Steps 2–4: FAIL → implement → PASS.  - [ ] **Step 5: Commit** `feat: run recorder and reader`

---

### Task 6: Atlas server (HTTP + SSE)

**Files:** Create `neuralmap/server.py`, `tests/test_server.py`; create placeholder `neuralmap/web/index.html` containing `<!doctype html><title>NeuralMap</title>` (Task 10 replaces it).

**Interfaces:**
- Consumes: `RunReader` (Task 5) as a source.
- Produces:
```python
class MemorySource:
    live = True
    def __init__(self, meta: dict | None = None)
    def set_graph(self, g: dict) -> None; def add_frame(self, f: dict) -> None
    def set_topk(self, d: dict) -> None; def set_roles(self, d: dict) -> None; def set_meta(self, d: dict) -> None
    def get_meta(self) -> dict; get_graph(self) -> dict | None; get_frames(self, start=0) -> list[dict]
    def get_topk(self) -> dict; get_roles(self) -> dict
    # thread-safe (threading.Lock)

class AtlasServer:
    def __init__(self, source, host: str = "127.0.0.1", port: int = 7070, token: str | None = None,
                 web_root: Path | None = None)   # web_root default: Path(__file__).parent / "web"
    url: str | None           # set by start(); includes ?token=... when token
    port: int                 # actual bound port
    def start(self) -> str    # binds first free port in [port, port+10], serves on daemon thread, returns url
    def publish(self, event: str, data: dict) -> None   # SSE broadcast: "event: <e>\ndata: <json>\n\n"
    def stop(self) -> None
    def access_hint(self) -> str   # multi-line: URL + "Remote? ssh -L {p}:localhost:{p} {user}@{host}" (getpass.getuser(), socket.gethostname())
```
Routes (GET only): `/` and `/index.html` → `web/index.html`; any other path not under `/api/` → file under web_root (reject `..` traversal → 404; content types: .html .js .mjs .css .json .png .svg .woff2); `/api/meta` (`meta` + `{"live": source.live}`), `/api/graph` (404 JSON `{"error": "no graph yet"}` if None), `/api/frames?from=N`, `/api/topk`, `/api/roles`, `/api/stream` (SSE; first sends `event: hello` with `{"live": …, "frames": len(frames)}`; heartbeat comment `: ping` every 15 s; each client has a `queue.Queue(maxsize=1000)`, dropping oldest when full). If `token` set: every request must carry `?token=<token>` else 403. Responses include `Cache-Control: no-store` for `/api/*`. Server request logging silenced. When host is not loopback and token is None, `__init__` raises `ValueError`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_server.py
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
```

- [ ] Steps 2–4: FAIL → implement → PASS.  - [ ] **Step 5: Commit** `feat: stdlib HTTP+SSE atlas server`

---

### Task 7: Session / `watch()` (torch hooks end-to-end)

**Files:** Modify `neuralmap/adapters/torch_adapter.py` (add `TorchAdapter`), create `neuralmap/session.py`, `tests/test_session.py`

**Interfaces:**
- Consumes: `GraphTracer`, torch_stats functions, `Analyzer`, `TopK`, `Recorder`, `default_run_dir`, `AtlasServer`, `MemorySource`, `to_dict`.
- Produces:
```python
# torch_adapter.py
class TorchAdapter:
    def __init__(self, model, max_units: int = 128)
    graph: Graph | None                         # set after first forward
    active: bool                                # set by Session before forward; hooks no-op when False
    def collect(self) -> tuple[dict[str, LayerStats], dict[str, Tensor]]
        # returns stats for layers seen this active step (+ grad_norm, weight_norm, update_ratio filled)
        # and per-sample (B, n_sampled) tensors for top-k; clears pending buffers
    def close(self) -> None
# Behaviour: forward hooks on candidate modules: if active, compute activation_stats (edges persisted per layer
# after first frame), feature_maps for conv, attention_summary for attention when weights available:
# output tuple element 1 that is a tensor with ndim 3/4, or module attribute `last_attn` / `attn_weights` (tensor).
# Parameter grads: for each node's direct parameters (recursive for attention), p.register_hook adds grad
# squared norm into pending (only when active). weight_norm = sqrt(sum ||p||^2).
# update_ratio = ||W - W_prev|| / (||W|| * steps_since_snapshot) where W_prev snapshot is taken at collect() time
# for layers with params <= 50_000_000 (else None). Every hook body wrapped in try/except -> log once, meta unsupported.

# session.py
class Session:
    def __init__(self, model, every: int = 10, name: str | None = None, run_dir=None, serve: bool = True,
                 host: str = "127.0.0.1", port: int = 7070, token: str | None = None, open_browser: bool = False,
                 max_units: int = 128, topk: int = 8, decode=None)
    run_dir: Path; url: str | None; graph: Graph | None; step_count: int
    def step(self, loss=None, inputs=None) -> None
    def close(self) -> None
    def __enter__/__exit__
def watch(model, **kwargs) -> Session
```
Session semantics:
- `__init__`: build adapter; `adapter.active = True` for the first step (step 0 is always sampled). Recorder at `run_dir or default_run_dir(name or model class name)`; writes meta `{"name","model","every","started","framework":"torch","host": socket.gethostname()}`. If `serve`: `MemorySource` + `AtlasServer`, `start()`, print `access_hint()` once via `print(..., flush=True)`; if `open_browser`: `webbrowser.open(url)`.
- `step(loss, inputs)`: if the current step is active: `stats, per_sample = adapter.collect()`; if adapter.graph exists and not yet emitted → recorder.write_graph, source.set_graph, publish("graph"). Build `Frame(step, time.time(), float(loss) if loss is not None else None, stats)`; `analyzer.update(frame)`; top-k: for each layer and sampled unit, take batch argmax of per_sample[:, j] and `topk.offer(layer, unit, value, step, sample_repr(inputs[b]))` when `inputs` is a tensor whose first dim equals B. `sample_repr`: if `decode` given → `decode(x)` (str); integer tensor → list of ints (≤64); float tensor with ≥2 dims → `{"image": encode_u8_16x16(adaptive pooled mean-over-channels image)}`; otherwise None (skip). Dispatch frame to a background worker thread (queue) that writes recorder, updates source, publishes `"frame"`; every 10 emitted frames and on close: write/publish topk and roles (`"roles"` event with `{"roles":…, "topk":…}`). Then `step_count += 1`; `adapter.active = (step_count % every == 0)`.
- `close()`: flush queue, final topk/roles, recorder.close(); server keeps serving only if called via `Session.close(keep_serving=True)` — default stops server. Idempotent.
- `loss` may be a tensor: use `.item()`.

- [ ] **Step 1: Failing tests**

```python
# tests/test_session.py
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
```

- [ ] Steps 2–4: FAIL → implement → PASS (`python -m pytest tests/test_session.py -q`, then full suite).
- [ ] **Step 5: Commit** `feat: watch() session with torch hooks, live serving and recording`

---

### Task 8: Headless report

**Files:** Create `neuralmap/report.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `RunReader`, `graph_from_dict`.
- Produces: `def generate_report(run_dir: Path, out_dir: Path | None = None) -> list[Path]` (default out_dir `run_dir/"report"`; returns all written files).

Figures (each saved as `<name>.pdf` and `<name>.png` at 300 dpi; matplotlib `Agg`; one `STYLE` rcParams dict: serif-free sans (DejaVu Sans), 8 pt base, 0.6 lw spines, top/right spines off, colorblind-safe palette `["#1f3bff","#ff2a1f","#e0a800","#2a9d8f","#6c3483","#555555"]`):
1. `loss` — loss vs step; raw (thin, alpha .35) + EMA (α=0.1); x "training step", y "loss".
2. `grad_norm_heatmap` — layers (rows, depth order, labelled by id) × step, `log10(grad_norm)`, colorbar "log₁₀ ‖∇W‖₂"; null → masked.
3. `dead_fraction_heatmap` — same layout, dead_frac 0–1, colorbar "dead fraction".
4. `update_ratio` — one line per parametrised layer, log y, reference band 1e-4–1e-2 shaded grey labelled "typical".
5. `attention_entropy` — only if any attention layer: per layer×head final entropy as grouped bars, y "normalised entropy". Skip file otherwise.
6. `activation_histograms` — small multiples (≤12 layers, 4 cols): final frame histogram as step plot, x "activation", y "count".
`atlas.md`: title, run meta table, summary (param count, steps, final loss), "Alerts" (table step/layer/kind/message), "Layer atlas" table (id, kind, units, final dead %, grad norm, update ratio, role, evidence, hypothesis flag), "Figures" list with one-sentence caption each and relative PNG links.

- [ ] **Step 1: Failing test**

```python
# tests/test_report.py
from neuralmap.synth import synth_run
from neuralmap.report import generate_report

def test_report(tmp_path):
    d = synth_run(tmp_path / "s", steps=300, every=10)
    files = generate_report(d)
    names = {f.name for f in files}
    for n in ["loss", "grad_norm_heatmap", "dead_fraction_heatmap", "update_ratio", "attention_entropy", "activation_histograms"]:
        assert f"{n}.pdf" in names and f"{n}.png" in names
    md = (d / "report" / "atlas.md").read_text(encoding="utf-8")
    assert "Layer atlas" in md and "vanishing_grad" in md and "previous-token" in md
```

- [ ] Steps 2–4: FAIL → implement → PASS.  - [ ] **Step 5: Commit** `feat: headless matplotlib report and atlas.md`

---

### Task 9: CLI and demos

**Files:** Create `neuralmap/cli.py`, `neuralmap/__main__.py`, `neuralmap/demos/__init__.py`, `neuralmap/demos/chargpt.py`, `neuralmap/demos/mnist.py`, `tests/test_demos.py`

**Interfaces:**
```python
# cli.py
def main(argv: list[str] | None = None) -> int
# subcommands:
#   serve RUN_DIR [--host H] [--port P] [--token T] [--open]   -> AtlasServer(RunReader), print access_hint, block until Ctrl+C
#   report RUN_DIR [--out DIR]                                  -> generate_report, print written paths
#   demo {chargpt,mnist} [--steps N] [--every K] [--port P] [--no-serve] [--device cpu|cuda] [--open] [--keep-serving]
#   synth OUT_DIR [--steps N]                                   -> synth_run
#   runs [--root .neuralmap/runs]                               -> list run dirs with step count
#   (`serve` with no RUN_DIR serves the most recent run under .neuralmap/runs)

# demos/chargpt.py
class CausalSelfAttention(nn.Module)   # n_head, stores self.last_attn = att.detach() (B,H,T,T)
class GPT(nn.Module)                    # vocab from text, d=64, n_layer=2, n_head=4, block=64; tok+pos Embedding, blocks(ln1, attn, ln2, mlp: Linear 4d, GELU, Linear), ln_f, head
def run(steps=1500, every=10, device=None, serve=True, port=7070, open_browser=False, keep_serving=False) -> Path
    # trains on TEXT (an embedded ~3-4 KB public-domain passage, e.g. opening of Darwin's "Origin of Species" intro),
    # AdamW lr 3e-3, batch 32; passes inputs=idx and decode=lambda t: "".join(itos[i] for i in t.tolist());
    # prints loss every 100 steps; returns run_dir. keep_serving -> after training, block serving until Ctrl+C.
# demos/mnist.py
def run(steps=600, every=10, device=None, serve=True, port=7070, open_browser=False, keep_serving=False) -> Path
    # CNN: Conv(1,16,3)-ReLU-MaxPool-Conv(16,32,3)-ReLU-MaxPool-Linear(32*7*7,128)-ReLU-Linear(128,10)
    # data: torchvision MNIST downloaded to ./data if available & downloadable; on any exception use synthetic
    # 28x28 images of 10 procedurally drawn digit-like shapes + noise (deterministic seed).
```

- [ ] **Step 1: Failing tests**

```python
# tests/test_demos.py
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
```

- [ ] Steps 2–4: FAIL → implement (honour `NEURALMAP_SYNTHETIC_MNIST=1`) → PASS.
- [ ] **Step 5: Commit** `feat: CLI and chargpt/mnist demos`

---

### Task 10: Web foundation — vendored three.js, data client, scene, layout

**Files:** Create `neuralmap/web/index.html`, `neuralmap/web/vendor/` (three.module.js, three.core.js if referenced, `addons/controls/OrbitControls.js`, `addons/postprocessing/{EffectComposer,RenderPass,ShaderPass,MaskPass,Pass,UnrealBloomPass,OutputPass}.js`, `addons/shaders/{CopyShader,LuminosityHighPassShader,OutputShader}.js` — copy exactly the files these import, from the `three@0.187.0` npm tarball: `npm pack three@0.187.0` in a scratch dir, extract, copy `build/three.module.js` (+ `build/three.core.js` if imported) and needed `examples/jsm/...` files preserving relative paths under `vendor/addons/`), `neuralmap/web/src/{main,theme,data,store,layout,scene}.js`, `tests/test_web_assets.py`.

**Interfaces (JS, ES modules):**
```js
// theme.js
export const C = { bg:0x000000, blue:0x1f3bff, yellow:0xf4e409, red:0xff2a1f, white:0xf2f2f2, grey:0x3a3a3a };
export const CSS = { bg:'#000', blue:'#1f3bff', yellow:'#f4e409', red:'#ff2a1f', white:'#f2f2f2', grey:'#3a3a3a', dim:'#8a8a8a' };
// data.js
export class DataClient {
  constructor({ base = '', token = null, runPath = null })  // runPath => static mode: fetch `${runPath}/graph.json`, `/frames.ndjson`, `/meta.json`, `/topk.json`, `/roles.json`
  async init()  // -> { meta, graph, frames, topk, roles, live }
  connect({ onGraph, onFrame, onRoles, onStatus })   // live mode only: EventSource('/api/stream?token=') with backoff reconnect (1s→10s); on reconnect fetches /api/frames?from=<n> to fill gaps
}
// store.js
export class Store extends EventTarget {
  // fields: meta, graph, frames[], topk, roles, live, cursor (index into frames), follow (bool, true in live), selection {layer|null, unit|null}
  setGraph(g) addFrame(f) setRoles({roles, topk}) setCursor(i) select(layer, unit)
  current()  // frames[cursor] or null
  history(layerId, key)  // array of {step, v} across frames for LayerStats[key]
  // dispatches 'graph' 'frame' 'cursor' 'select' 'roles' events
}
// layout.js
export function computeLayout(graph)  // -> Map(id -> {x, y, z, w, d, h, depth}); nodes ordered by depth along -Y (vertical tower, top = input) with
  // consecutive nodes spaced 3.2 units; footprint w/d scales with sqrt(n_units) clamped [2, 10];
  // embedding/attention get wider footprint; skip edges reported separately: layout.skips = [{src,dst}]
// scene.js
export class AtlasScene {
  constructor(canvas, store)
  // OrthographicCamera isometric (position (1, 0.82, 1)*k looking at tower centre), OrbitControls (damping, zoom),
  // EffectComposer + RenderPass + UnrealBloomPass(strength .9, radius .4, threshold .15) + OutputPass,
  // fog-free black bg, subtle grid floor (grey lines, opacity .15), resize handling, raycast picking on click ->
  // store.select(layerId, unitIndex|null), hover -> CSS cursor pointer, picture-in-picture focus camera rendering a
  // 30%-width viewport (scissor) bottom-right framing the selected layer, labelled "FOCUS".
  addLayerObject(id, object3d, pickables)   // used by glyphs (Task 11)
  onTick(fn)                                 // per-animation-frame callbacks (dt, t)
  focus(id)                                  // tween controls target to layer
}
// main.js: parse location.search (?token=, ?run=), create DataClient, Store, AtlasScene; render a plain
// placeholder box per node (replaced in Task 11 by glyphs); show "connecting…" / errors in #status.
```
`index.html`: black page, `<canvas id="atlas">`, overlay containers `#hud`, `#inspector`, `#timeline`, `#status`; import map `{"three": "./vendor/three.module.js", "three/addons/": "./vendor/addons/"}`; font stack `"JetBrains Mono", "SFMono-Regular", Consolas, monospace` (no external font fetch); `<script type="module" src="./src/main.js">`.

Dev loop: `python -m neuralmap synth .neuralmap/runs/synth && python -m neuralmap serve .neuralmap/runs/synth --port 7070` then open http://127.0.0.1:7070. Static mode check: `python -m http.server` from repo root and open `/neuralmap/web/?run=/.neuralmap/runs/synth`.

- [ ] **Step 1: Failing test**

```python
# tests/test_web_assets.py
import re
from pathlib import Path
WEB = Path(__file__).resolve().parents[1] / "neuralmap" / "web"

def test_index_and_importmap():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert '"three": "./vendor/three.module.js"' in html and 'src="./src/main.js"' in html
    assert "http://" not in html and "https://" not in html      # fully offline

def test_all_relative_imports_resolve():
    for js in (WEB / "src").rglob("*.js"):
        for spec in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", js.read_text(encoding="utf-8")):
            assert (js.parent / spec).resolve().exists(), f"{js.name}: {spec}"
    for js in (WEB / "vendor").rglob("*.js"):
        for spec in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", js.read_text(encoding="utf-8")):
            assert (js.parent / spec).resolve().exists(), f"{js.name}: {spec}"

def test_js_syntax():
    import shutil, subprocess
    node = shutil.which("node")
    if not node: return
    for js in (WEB / "src").rglob("*.js"):
        r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
```

- [ ] Step 2: FAIL. - [ ] Step 3: vendor three + write modules. - [ ] Step 4: PASS, and manual check: serve synth run, confirm boxes render, orbit/zoom, click selects (log), PiP shows. Take a screenshot with headless browser if available (see Task 13) or describe.
- [ ] **Step 5: Commit** `feat(web): vendored three.js, data client, store, isometric scene`

---

### Task 11: Web glyphs and signal flow

**Files:** Create `neuralmap/web/src/glyphs.js`, `neuralmap/web/src/flow.js`; modify `main.js` to use them.

**Interfaces:**
```js
// glyphs.js
export function createGlyph(node, box)   // box from computeLayout; returns
  // { group: THREE.Group, pickables: THREE.Object3D[], update(stats, frameDelta), setSelected(bool), setAlert(kind|null), unitAt(intersection) -> int|null }
// Kinds:
//  linear     : InstancedMesh pillar field, grid ceil(sqrt(k)) per side over the footprint; pillar height = 0.15 + 2.2*norm(unit_act)
//               (normalised by running max per layer); colour lerp blue->yellow by normalised activation; dead units (unit_act < 1e-6) grey.
//  activation : thin "collar" ring (TorusGeometry) whose emissive intensity = mean |act|; saturating layers tint red by sat_frac.
//  norm       : translucent plate (BoxGeometry h=0.08) white, opacity .35; scale y by act_std (clamped).
//  conv       : stack of up to 8 tiles (PlaneGeometry) side by side, each a DataTexture (16x16 LuminanceFormat -> use RedFormat + custom
//               ShaderMaterial mapping value to blue->yellow->white ramp) updated from feature_maps; behind them an InstancedMesh row of
//               channel pillars as in linear.
//  attention  : ring of n_heads spheres (radius by 1-entropy); for each head a small 16x16 pattern tile floating above it (same ramp
//               shader); arcs (QuadraticBezier lines, yellow, opacity by prev/diag/first mass) linking heads to the layer centre; the
//               "chandelier": vertical red/yellow threads hanging from the ring (LineSegments) whose length pulses with attention sharpness.
//  embedding  : lattice of small cubes (InstancedMesh, up to 128) on a dark-blue plate; brightness by unit_act.
//  pool/other : simple wireframe box, grey/white.
// All glyphs: outline (EdgesGeometry, white .25 opacity); setSelected -> outline yellow opacity 1;
// setAlert(kind) -> outline red pulsing (sin) for dead/vanishing/exploding/stalled/saturated.
// Floating text label (CanvasTexture sprite, monospace 11px, white/dim) with node.label and id, placed left of glyph.

// flow.js
export class SignalFlow {
  constructor(scene3d, graph, layout)
  // spine: vertical TubeGeometry through layer centres, blue emissive (residual stream / data path)
  // data edges: straight CatmullRom curves; skip edges: arcs bulging +X, drawn yellow, opacity .5
  // particles: Points (additive blending, size attenuation off) moving along curves.
  pulseForward(frame)   // spawn yellow particles along every data edge (count ∝ log(1+mean |act|))
  pulseBackward(frame)  // spawn red particles travelling dst->src; brightness ∝ normalised log10 grad_norm; vanishing -> few, dim
  tick(dt)
}
```
`main.js`: on each new frame (live) or cursor change (replay), call `glyph.update(frame.layers[id])`, `setAlert` from active alerts (alerts in frames up to cursor, last 5 frames), and `flow.pulseForward/Backward`. Replay "play" advances cursor at ~8 frames/s.

- [ ] **Step 1:** Write modules. **Step 2:** `python -m pytest tests/test_web_assets.py -q` PASS. **Step 3:** Manual check against synth run and a live `neuralmap demo chargpt --steps 400`: every kind renders, colours follow palette, ≥50 fps on the demo (check `renderer.info` / devtools), alerts flash on the dead layer in synth. **Step 4: Commit** `feat(web): layer glyphs and forward/backward signal flow`

---

### Task 12: HUD, timeline, inspector

**Files:** Create `neuralmap/web/src/hud.js`, `neuralmap/web/src/timeline.js`, `neuralmap/web/src/inspector.js`, `neuralmap/web/src/charts.js`, `neuralmap/web/src/style.css` (linked from index.html); modify `main.js`.

**Interfaces:**
```js
// charts.js — 2D canvas, devicePixelRatio aware, scientific style: thin axes, tick labels (3-5 nice ticks), axis titles with units, no gridlines except faint y
export function lineChart(canvas, series /* [{points:[{x,y}], color, label}] */, { xLabel, yLabel, logY=false, band=null /* [lo,hi] shaded */ })
export function heatmap(canvas, matrix /* rows x cols, null allowed */, { xLabel, yLabel, colorbarLabel, vmin, vmax, ramp='inferno-ish blue->yellow' })
export function histogram(canvas, counts, edges, { xLabel, yLabel })
export function patternTile(canvas, b64)   // 16x16 decoded, nearest-neighbour upscaled, ramp
// hud.js
export class Hud { constructor(el, store) }   // top-left monospace block: MODEL, PARAMS, STEP, LOSS (+ sparkline 120x24), FRAMES, MODE LIVE/REPLAY, alert feed (last 6, red), legend of colours
// timeline.js
export class Timeline { constructor(el, store) }  // bottom bar: play/pause, range slider over frames, step label, "LIVE" button that re-enables follow; keyboard: space play/pause, ←/→ step, L live
// inspector.js
export class Inspector { constructor(el, store) }  // right panel, hidden until selection. Sections:
//  header: id, kind, label, shapes, params, units sampled/total
//  ROLE: role + evidence; badge "MEASURED" (white) or "HYPOTHESIS" (yellow) — per head list for attention
//  activation histogram over time: heatmap (x step, y bin centre, colour log count) + current histogram
//  dead / saturated fraction vs step (lineChart, y 0-1)
//  gradient norm vs step (logY, label "‖∇W‖₂")
//  update ratio vs step (logY, band [1e-4,1e-2] labelled typical)
//  conv: current feature maps grid; attention: per-head pattern tiles + entropy bars
//  unit view (when a unit selected): unit activation vs step + TOP-ACTIVATING INPUTS from topk[layer][unit]: strings shown in
//  monospace with value & step; image samples drawn as 16x16 tiles
//  alerts for this layer
// Close button and Esc deselect.
```
- [ ] **Step 1:** Implement. **Step 2:** `python -m pytest -q` (whole suite) PASS. **Step 3:** Manual check on synth run: select each kind, all charts show axes/labels, replay scrubbing updates 3D + inspector, live mode follows. **Step 4: Commit** `feat(web): HUD, timeline and scientific inspector`

---

### Task 13: Integration, visual verification, README

**Files:** Create `README.md`, `scripts/screenshot.py` (optional helper); modify anything needed for fixes.

- [ ] **Step 1:** Run `python -m pytest -q` — all pass.
- [ ] **Step 2:** End-to-end live: `python -m neuralmap demo chargpt --steps 600 --port 7070 --keep-serving` in background; fetch `/api/graph`, `/api/frames` to confirm live data; screenshot the page with a headless browser (Playwright if installed: `python -m playwright` — otherwise Chrome/Edge `--headless --screenshot --window-size=1600,1000 --virtual-time-budget=8000 <url>`), inspect the image, fix visual issues.
- [ ] **Step 3:** `python -m neuralmap report <run>`; open PNGs and check them.
- [ ] **Step 4:** README: what it is, screenshot, install (`pip install -e .[torch]`), 3-line usage, remote/SSH usage, replay, report, demos, how "roles" are computed and which are hypotheses, architecture diagram, roadmap (v2: Keras/JAX adapters, zero-code `neuralmap run`, Claude Code skill, CKA drift; v3: VS Code).
- [ ] **Step 5: Commit** `docs: README; integration fixes`
