from neuralmap.protocol import LayerNode, Graph, LayerStats, Frame
from neuralmap.analysis import Analyzer, TopK


def node(i, kind="linear"):
    return LayerNode(id=i, kind=kind, label=i, in_shape=None, out_shape=None, params=1, n_units=4,
                     sampled_units=[0, 1, 2, 3], depth=0)


def st(dead=0.0, grad=1e-2, upd=1e-3, attn=None, nonfinite=False):
    return LayerStats(act_mean=0.0, act_std=1.0, act_hist=[0] * 32, hist_edges=[0.0] * 33, dead_frac=dead,
                      sat_frac=0.0, unit_act=[1.0] * 4, grad_norm=grad, update_ratio=upd, attn=attn, nonfinite=nonfinite)


G = Graph("m", "torch", 4, [node("a"), node("b"), node("c"), node("att", "attention")], [])


def frame(step, loss=1.0, **over):
    layers = {k: st() for k in ["a", "b", "c"]}
    layers["att"] = st(attn={"patterns": [], "entropy": [0.2, 0.95], "diag": [0.1, 0.05],
                             "prev": [0.7, 0.05], "first": [0.1, 0.05]})
    layers.update(over)
    return Frame(step=step, t=0.0, loss=loss, layers=layers)


def test_dead_fires_once_after_k():
    an = Analyzer(G, dead_k=3)
    kinds = [[a.kind for a in an.update(frame(i, a=st(dead=0.8)))] for i in range(5)]
    assert kinds == [[], [], ["dead"], [], []]
    assert an.roles()["a"]["role"] == "dead layer"
    assert an.roles()["a"]["hypothesis"] is False


def test_vanishing_and_exploding():
    an = Analyzer(G)
    al = an.update(frame(0, a=st(grad=1e-9), b=st(grad=1e3)))
    k = {(x.layer, x.kind) for x in al}
    assert ("a", "vanishing_grad") in k and ("b", "exploding_grad") in k
    assert an.roles()["a"]["role"] == "gradient bottleneck"
    al2 = an.update(frame(1, c=st(nonfinite=True, grad=None)))
    assert ("c", "exploding_grad") in {(x.layer, x.kind) for x in al2}


def test_stalled_and_loss_spike():
    an = Analyzer(G)
    for i in range(12):
        an.update(frame(i, loss=1.0 + 0.01 * (i % 2)))
    al = an.update(frame(12, loss=5.0, a=st(upd=1e-7)))
    kinds = {x.kind for x in al}
    assert {"loss_spike", "stalled"} <= kinds
    assert next(x for x in al if x.kind == "loss_spike").layer is None


def test_attention_head_roles():
    an = Analyzer(G)
    an.update(frame(0))
    r = an.roles()["att"]
    assert r["hypothesis"] is True
    assert [h["role"] for h in r["heads"]] == ["previous-token head", "broad averaging head"]
    assert an.roles()["b"]["role"] == "healthy linear"


def test_alert_refires_after_recovery_and_frame_appended():
    an = Analyzer(G)
    f = frame(0, a=st(upd=1e-7))
    assert [x.kind for x in an.update(f)] == ["stalled"] and f.alerts
    assert an.update(frame(1, a=st(upd=1e-7))) == []
    assert an.update(frame(2)) == []
    assert [x.kind for x in an.update(frame(3, a=st(upd=1e-7)))] == ["stalled"]


def test_roles_omit_unseen_layers():
    assert Analyzer(G).roles() == {}


def test_topk():
    t = TopK(k=2)
    for v in [0.1, 0.9, 0.5]:
        t.offer("a", 3, v, step=1, sample=f"s{v}")
    d = t.to_dict()
    assert [e["value"] for e in d["a"]["3"]] == [0.9, 0.5] and d["a"]["3"][0]["sample"] == "s0.9"
