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


def sat(frac):
    s = st()
    s.sat_frac = frac
    return s


def test_saturated_alert_and_role():
    an = Analyzer(G, dead_k=2)
    kinds = [[a.kind for a in an.update(frame(i, b=sat(0.9)))] for i in range(3)]
    assert kinds == [[], ["saturated"], []]
    r = an.roles()["b"]
    assert r["role"] == "saturated" and r["hypothesis"] is False


def test_precedence_dead_over_exploding_over_attention():
    an = Analyzer(G, dead_k=1)
    an.update(frame(0, a=st(dead=0.9, nonfinite=True), att=st(nonfinite=True, attn=frame(0).layers["att"].attn)))
    r = an.roles()
    assert r["a"]["role"] == "dead layer"
    assert r["att"]["role"] == "unstable (exploding gradients)"
    an.update(frame(1, b=st(upd=1e-9)))
    assert an.roles()["b"]["role"] == "stalled (weights not updating)"
    assert an.roles()["att"]["role"].startswith("attention:")


def test_head_tie_break_and_evidence():
    attn = {"patterns": [], "entropy": [0.2, 0.95], "diag": [0.8, 0.0], "prev": [0.0, 0.0], "first": [0.0, 0.0]}
    an = Analyzer(G)
    an.update(frame(0, att=st(attn=attn)))
    r = an.roles()["att"]
    assert r["role"] == "attention: self/current-token head"  # tie -> first head
    assert "diag=0.80" in r["heads"][0]["evidence"] and "entropy=0.20" in r["heads"][0]["evidence"]
    mixed = Analyzer._head_role({"entropy": [0.5, None], "diag": [], "prev": [None], "first": None}, 0)
    assert mixed["role"] == "mixed head" and "first=" in mixed["evidence"]


def test_attention_without_pattern_data():
    an = Analyzer(G)
    an.update(frame(0, att=st()))
    assert an.roles()["att"]["role"] == "attention (no pattern data)"


def test_median_rules_need_three_layers():
    g3 = Graph("m", "torch", 4, [node("a"), node("b"), node("c")], [])
    an = Analyzer(g3)
    al = an.update(Frame(0, 0.0, 1.0, {"a": st(grad=1e-5), "b": st(grad=1.0), "c": st(grad=1.0)}))
    assert [(x.layer, x.kind) for x in al] == [("a", "vanishing_grad")]
    al = Analyzer(g3).update(Frame(0, 0.0, 1.0, {"a": st(grad=1e-5), "b": st(grad=1.0)}))
    assert al == []
    al = Analyzer(g3).update(Frame(0, 0.0, 1.0, {"a": st(grad=500.0), "b": st(grad=1.0), "c": st(grad=1.0)}))
    assert [(x.layer, x.kind) for x in al] == [("a", "exploding_grad")]
    al = Analyzer(g3).update(Frame(0, 0.0, 1.0, {"a": st(grad=500.0), "b": st(grad=1.0)}))
    assert al == []


def test_loss_spike_state_after_nonfinite_loss():
    an = Analyzer(G)
    for i in range(12):
        an.update(frame(i, loss=1.0 + 0.01 * (i % 2)))
    assert any(a.kind == "loss_spike" for a in an.update(frame(12, loss=5.0)))
    an.update(frame(13, loss=float("nan")))
    assert any(a.kind == "loss_spike" for a in an.update(frame(14, loss=9.0)))


def test_topk_skips_nonfinite_and_copies():
    t = TopK(k=2)
    t.offer("a", 0, float("nan"), 0, "x")
    t.offer("a", 0, float("inf"), 0, "x")
    assert t.to_dict() == {}
    t.offer("a", 0, 1.0, 0, "x")
    t.to_dict()["a"]["0"][0]["value"] = 99
    assert t.to_dict()["a"]["0"][0]["value"] == 1.0


def test_every_role_has_evidence_and_flag():
    an = Analyzer(G, dead_k=1)
    an.update(frame(0, a=st(dead=0.9), b=st(grad=1e-9), c=sat(0.9)))
    for lid, r in an.roles().items():
        assert r["evidence"], lid
        assert r["hypothesis"] is (lid == "att"), lid


def test_specialised_head_outranks_mixed_majority():
    attn = {"patterns": [], "entropy": [0.6, 0.05, 0.6, 0.6], "diag": [0.1] * 4,
            "prev": [0.1, 0.97, 0.1, 0.1], "first": [0.0] * 4}
    an = Analyzer(G)
    an.update(frame(0, att=st(attn=attn)))
    r = an.roles()["att"]
    assert r["role"] == "attention: previous-token head" and r["hypothesis"]
    assert r["evidence"] == "4 heads: 3 mixed head, 1 previous-token head"
    attn["prev"] = [0.1] * 4; attn["entropy"] = [0.6] * 4
    an.update(frame(1, att=st(attn=attn)))
    assert an.roles()["att"]["role"] == "attention: mixed head"


def test_no_loss_spike_on_noise_near_zero_loss():
    an = Analyzer(G)
    an.update(frame(0, loss=2.3))
    for i in range(1, 25):  # the 2.3 leaves the 20-loss window
        an.update(frame(i, loss=4e-6 + 1e-8 * (i % 2)))
    assert not any(a.kind == "loss_spike" for a in an.update(frame(25, loss=9e-6)))
    assert any(a.kind == "loss_spike" for a in an.update(frame(26, loss=0.5)))


# --- final review fixes ---

def test_nonfinite_loss_raises_model_alert():
    an = Analyzer(G)
    al = an.update(frame(0, loss=float("inf")))
    assert [(a.layer, a.kind) for a in al] == [(None, "nonfinite_loss")]
    assert "non-finite" in al[0].message
    assert an.update(frame(1, loss=float("nan"))) == []          # still active: not repeated
    an.update(frame(2, loss=1.0))                                 # recovers
    assert [a.kind for a in an.update(frame(3, loss=float("nan")))] == ["nonfinite_loss"]


def test_head_roles_are_hypotheses():
    an = Analyzer(G)
    an.update(frame(0))
    heads = an.roles()["att"]["heads"]
    assert heads and all(h["hypothesis"] is True for h in heads)


def test_layer_over_dead_threshold_is_dying_not_healthy():
    an = Analyzer(G)
    an.update(frame(0, a=st(dead=0.8)))
    an.update(frame(1, a=st(dead=0.8)))
    r = an.roles()["a"]
    assert r["role"].startswith("dying") and "2 of 5" in r["evidence"]
    sat = st()
    sat.sat_frac = 0.9
    an.update(frame(2, a=sat))
    assert an.roles()["a"]["role"].startswith("saturating")
