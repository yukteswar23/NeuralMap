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
