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


# ---- robustness tests ----
import logging
import neuralmap.adapters.torch_adapter as ta


def test_nested_sequential():
    m = nn.Sequential(nn.Sequential(nn.Linear(4, 8), nn.ReLU()), nn.Sequential(nn.Linear(8, 2)))
    g = trace(m, torch.randn(3, 4))
    assert [n.id for n in g.nodes] == ["0.0", "0.1", "1.0"]
    assert [(e.src, e.dst) for e in g.edges] == [("0.0", "0.1"), ("0.1", "1.0")]


def test_module_called_twice_recorded_once():
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(4, 4)
        def forward(self, x): return self.l(self.l(x))
    g = trace(Twice(), torch.randn(2, 4))
    assert [n.id for n in g.nodes] == ["l"] and g.edges == []


def test_tuple_and_dict_outputs():
    class DictOut(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(4, 4)
        def forward(self, x): return {"a": self.l(x)}
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = DictOut(); self.lstm = nn.LSTM(4, 4, batch_first=True); self.b = nn.Linear(4, 4)
        def forward(self, x):
            h = self.d(x)["a"]
            o, _ = self.lstm(h.unsqueeze(1))
            return self.b(o)
    g = trace(M(), torch.randn(2, 4))
    assert [n.id for n in g.nodes] == ["d.l", "lstm", "b"]
    lstm = g.nodes[1]
    assert lstm.out_shape == [2, 1, 4] and lstm.kind == "other"
    assert [(e.src, e.dst) for e in g.edges] == [("d.l", "lstm"), ("lstm", "b")]


def test_kwargs_only_input_makes_edge():
    class KW(nn.Module):
        def __init__(self):
            super().__init__(); self.w = nn.Linear(4, 4)
        def forward(self, *, z): return self.w(z)
    class Outer(nn.Module):
        def __init__(self):
            super().__init__(); self.a = nn.Linear(4, 4); self.kw = KW()
        def forward(self, x): return self.kw(z=self.a(x))
    class OuterLeaf(nn.Module):
        def __init__(self):
            super().__init__(); self.a = nn.Linear(4, 4); self.act = nn.ReLU()
        def forward(self, x): return self.act(input=self.a(x))
    g = trace(Outer(), torch.randn(2, 4))
    assert [(e.src, e.dst) for e in g.edges] == [("a", "kw.w")]
    g = trace(OuterLeaf(), torch.randn(2, 4))
    assert g.edges[0].src == "a" and g.edges[0].dst == "act" and g.nodes[1].in_shape == [2, 4]


def test_hf_style_attention_leaf_with_children():
    class LlamaAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 8
            self.q_proj = nn.Linear(16, 16); self.k_proj = nn.Linear(16, 16); self.o_proj = nn.Linear(16, 16)
        def forward(self, x): return self.o_proj(self.q_proj(x) + self.k_proj(x))
    g = trace(nn.Sequential(nn.Linear(16, 16), LlamaAttention()), torch.randn(2, 5, 16))
    assert [n.id for n in g.nodes] == ["0", "1"]
    att = g.nodes[1]
    assert att.kind == "attention" and att.n_units == 8 and att.params == 3 * (16 * 16 + 16)
    assert att.label == "Attention ×8h" and att.meta["n_heads"] == 8


def test_detach_removes_all_hooks_and_stops_tracing():
    m = MLP()
    t = GraphTracer(m); t.attach(); m(torch.randn(2, 4)); g1 = t.build(); t.detach()
    for mod in m.modules():
        assert not mod._forward_hooks and not mod._forward_hooks_with_kwargs
    m(torch.randn(5, 4))
    assert t.build() == g1 and g1.nodes[0].out_shape == [2, 16]


def test_failing_hook_does_not_break_forward(monkeypatch, caplog):
    m = MLP().eval()
    x = torch.randn(2, 4)
    expected = m(x)
    def boom(*a, **k): raise RuntimeError("boom")
    monkeypatch.setattr(ta, "_tensors", boom)
    t = GraphTracer(m); t.attach()
    with caplog.at_level(logging.WARNING, logger="neuralmap"):
        out = m(x)
    assert torch.equal(out, expected) and t.done()
    g = t.build(); t.detach()
    assert len(g.nodes) == 3 and all(n.meta.get("unsupported") for n in g.nodes)
    assert len(caplog.records) == 3  # once per layer


def test_activations_released_after_forward():
    m = MLP()
    t = GraphTracer(m); t.attach(); m(torch.randn(2, 4))
    assert t.done() and t._keep == []
    t.detach()
