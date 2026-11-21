import math, torch
from neuralmap.adapters.torch_stats import (select_units, per_sample_units, flat_values,
    init_hist_edges, histogram, activation_stats as _activation_stats, feature_maps, attention_summary,
    feature_maps_tensor, attention_tensors, to_host)
from neuralmap.protocol import decode_u8_16x16


def activation_stats(*a, **k):
    """activation_stats with its device-side PendingStats materialised to LayerStats."""
    pending, edges, ps = _activation_stats(*a, **k)
    return pending.materialise(), edges, ps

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

def test_sigmoid_saturation():
    t = torch.full((8, 4), 0.995)
    st, _, _ = activation_stats(t, "activation", [0, 1, 2, 3], None, saturating="sigmoid")
    assert st.sat_frac == 1.0
    st, _, _ = activation_stats(torch.full((8, 4), 0.5), "activation", [0, 1, 2, 3], None, saturating="sigmoid")
    assert st.sat_frac == 0.0


def test_nonfinite_skipped_by_stride():
    a = torch.randn(300, 300)  # 90000 > 65536 -> stride 2
    a[1, 1] = float("nan")      # flat index 301, odd -> skipped
    st, _, _ = activation_stats(a, "linear", list(range(300)), None)
    assert st.nonfinite and st.act_mean is None


def test_fp16_input():
    a = torch.randn(4, 3, 8, 8).half()
    st, e, ps = activation_stats(a, "conv", [0, 1, 2], None)
    assert not st.nonfinite and ps.dtype == torch.float32 and sum(st.act_hist) == 4 * 3 * 64
    assert len(feature_maps(a, [0, 1, 2])) == 3


def test_edges_reused_and_clamped():
    e = [-1.0 + 2.0 * i / 32 for i in range(33)]
    st, e2, _ = activation_stats(torch.full((4, 4), 5.0), "linear", [0, 1, 2, 3], e)
    assert e2 == e and st.hist_edges == e
    assert st.act_hist[-1] == 16 and sum(st.act_hist) == 16
    h = histogram(torch.tensor([-9.0, 9.0, 0.0]), e)
    assert h[0] == 1 and h[-1] == 1 and sum(h) == 3


def test_attention_non_square_values():
    s = attention_summary(torch.full((1, 3, 5), 0.2))
    assert abs(s["first"][0] - 0.2) < 1e-6 and abs(s["diag"][0] - 0.2) < 1e-6
    assert abs(s["prev"][0] - 0.2) < 1e-6 and abs(s["entropy"][0] - 1.0) < 1e-5


def test_neg_inf_skipped_by_stride_3d():
    a = torch.randn(4, 20000, 1)  # 80000 elems -> stride 2
    a[0, 1, 0] = float("-inf")     # flat index 1, skipped; amax ignores -inf
    st, _, _ = activation_stats(a, "linear", [0], None)
    assert st.nonfinite


def test_pending_stats_materialise_from_one_transfer():
    a = torch.randn(4, 3, 8, 8)
    w = torch.softmax(torch.randn(2, 2, 5, 5), -1)
    p, _, _ = _activation_stats(a, "conv", [0, 1, 2], None)
    p.feature_maps = feature_maps_tensor(a, [0, 1, 2])
    p.attn = attention_tensors(w)
    assert isinstance(p.packed, torch.Tensor)
    st = p.materialise(to_host(p.tensors()))
    assert sum(st.act_hist) == 4 * 3 * 64 and len(st.unit_act) == 3
    assert st.feature_maps == feature_maps(a, [0, 1, 2])
    assert st.attn == attention_summary(w)


def test_hist_clipped_rule():
    from neuralmap.adapters.torch_stats import hist_clipped
    sym, pos = [-3.0, -1.0, 1.0, 3.0], [0.0, 1.0, 2.0, 3.0]
    assert not hist_clipped([0, 0, 0], sym)
    assert not hist_clipped([1, 198, 1], sym)       # 1% in the end bins is fine
    assert hist_clipped([5, 95, 0], sym) and hist_clipped([0, 95, 5], sym)
    assert not hist_clipped([90, 10, 0], pos)       # zeros piled at a 0 lower bound are real
    assert hist_clipped([50, 0, 50], pos)
