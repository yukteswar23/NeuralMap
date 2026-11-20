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

def test_attention_non_square():
    s = attention_summary(torch.full((1, 3, 5), 0.2))
    assert len(s["diag"]) == 1 and len(s["prev"]) == 1
