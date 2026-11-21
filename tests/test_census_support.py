import numpy as np
import pytest
import torch
import torch.nn as nn

from neuralmap.census.support import Support, box_for, linear_after_flatten_support, module_support, propagate
from neuralmap.census.edges import edge_scores_linear, edge_scores_conv


def test_conv_stack_matches_gradient_bbox():
    torch.manual_seed(2)
    mods = [nn.Conv2d(1, 1, 3, stride=2, padding=2, dilation=2, bias=False),
            nn.Conv2d(1, 1, 3, stride=1, padding=1, bias=False),
            nn.Conv2d(1, 1, 2, stride=1, padding=0, bias=False)]
    x = torch.randn(1, 1, 27, 29, requires_grad=True)
    y = x
    for m in mods:
        nn.init.ones_(m.weight)
        y = m(y)
    sup = Support((1, 1), (1, 1), (0., 0.), True)
    graph = {'nodes': [], 'edges': []}
    modules = {}
    prev = None
    for i, m in enumerate(mods):
        name = str(i)
        graph['nodes'].append({'id': name, 'kind': 'conv', 'in_shape': None, 'out_shape': None, 'depth': i})
        if prev is not None:
            graph['edges'].append({'src': prev, 'dst': name, 'kind': 'data'})
        modules[name] = m
        prev = name
    supports = propagate(graph, modules, (27, 29))
    for yy, xx in [(0, 0), (1, 1), (2, 3), (4, 2), (5, 5)]:
        y[0, 0, yy, xx].backward(retain_graph=True)
        nz = torch.nonzero(x.grad[0, 0], as_tuple=False)
        expected = (int(nz[:, 0].min()), int(nz[:, 1].min()), int(nz[:, 0].max()) + 1, int(nz[:, 1].max()) + 1)
        assert box_for(supports['2'], yy, xx, (27, 29)) == expected
        x.grad.zero_()


def test_module_pool_and_boxes_clip():
    sup = module_support(nn.MaxPool2d(3, stride=2, padding=1))
    assert sup.stride == (2, 2)
    assert box_for(Support((5, 5), (2, 2), (0., 0.), True), 0, 0, (4, 4)) == (0, 0, 4, 4)


def test_linear_flatten_threshold():
    w = np.array([[1, 0, .005, 0, 0, 0, 0, 0]], dtype=np.float32)
    assert np.array_equal(linear_after_flatten_support(w, (1, 2, 4)), [[0, 0, 1, 1]])


def test_unsupported_reason_propagates():
    graph = {'nodes': [{'id': 'u', 'kind': 'other'}, {'id': 'd', 'kind': 'conv'}],
             'edges': [{'src': 'u', 'dst': 'd', 'kind': 'data'}]}
    result = propagate(graph, {'d': nn.Conv2d(1, 1, 3)}, (8, 8))
    assert isinstance(result['u'], str) and isinstance(result['d'], str)
    assert 'u' in result['d'] or 'support' in result['d'].lower()


def test_edge_scores_linear():
    w = np.array([[1, -2, 0, 4], [-3, 0, 2, 1], [0, 1, -1, 0]], dtype=np.float32)
    got = edge_scores_linear(w, np.array([1, 2, 3, 4]), k=2)
    assert [a.shape for a in got] == [(3, 2), (3, 2), (4, 2), (4, 2)]
    assert got[0].dtype == np.uint32 and got[1].dtype == np.float16
    assert got[0][0].tolist() == [3, 1]
    assert got[1][0].tolist() == [16, -4]


def test_edge_scores_linear_groups_flattened_spatial_weights_by_channel():
    w = np.array([[1, -2, 3, 4, -5, 6], [2, 0, 0, -1, -1, -1]], dtype=np.float32)
    in_id, in_s, out_id, out_s = edge_scores_linear(w, np.array([2.0, 1.0]), k=2)
    assert np.array_equal(in_id, [[1, 0], [0, 1]])
    assert np.allclose(np.abs(in_s.astype(float)), [[15, 12], [4, 3]])
    assert out_id.shape == (2, 2) and out_s.shape == (2, 2)


def test_edge_scores_conv():
    w = np.arange(2 * 3 * 3 * 3, dtype=np.float32).reshape(2, 3, 3, 3) - 20
    got = edge_scores_conv(w, np.array([1, 2, 3]), k=4)
    assert [a.shape for a in got] == [(2, 4), (2, 4), (3, 4), (3, 4)]
    assert got[0].dtype == np.uint32 and got[1].dtype == np.float16
    assert 0xFFFFFFFF in got[2]


def test_residual_merge_uses_union_of_branch_supports():
    import torch.nn as nn
    from neuralmap.census.support import propagate
    mods = {"a": nn.Conv2d(1, 1, 3, padding=1), "b": nn.Conv2d(1, 1, 3, padding=1),
            "c": nn.Conv2d(1, 1, 1)}
    graph = {"nodes": [{"id": "a", "depth": 0}, {"id": "b", "depth": 1}, {"id": "c", "depth": 2}],
             "edges": [{"src": "a", "dst": "b"}, {"src": "a", "dst": "c", "kind": "skip"},
                       {"src": "b", "dst": "c"}]}
    sup = propagate(graph, mods, (16, 16))
    assert sup["c"].size == (5, 5) and sup["c"].stride == (1, 1) and sup["c"].offset == (-2.0, -2.0)


def test_edge_top_k_vectorised_matches_bruteforce():
    import numpy as np
    from neuralmap.census.edges import edge_scores_linear
    rng = np.random.default_rng(0)
    W = rng.normal(size=(50, 40)); a = rng.random(40)
    in_id, in_s, out_id, out_s = edge_scores_linear(W, a, k=3)
    mag = np.abs(W) * a
    for i in range(50):
        want = np.argsort(-mag[i])[:3]
        assert in_id[i].tolist() == want.tolist()
        assert np.allclose(in_s[i].astype(float), (mag[i, want] * np.sign(W[i, want])), rtol=1e-2)
    assert out_id.shape == (40, 3)
