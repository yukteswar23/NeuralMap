import json, math
import numpy as np
from neuralmap.protocol import (LayerNode, Edge, Graph, LayerStats, Alert, Frame,
    to_dict, frame_to_dict, graph_from_dict, frame_from_dict, clean, encode_u8_16x16, decode_u8_16x16)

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
    assert frame_to_dict(f) == d

def test_clean_nested():
    assert clean({"a": (1, float("-inf"), [np.int64(3)])}) == {"a": [1, None, [3]]}

def test_u8_codec():
    a = np.linspace(0, 1, 256).reshape(16, 16)
    s = encode_u8_16x16(a)
    b = decode_u8_16x16(s)
    assert b.shape == (16, 16) and b.dtype == np.uint8 and b[0,0] == 0 and b[-1,-1] == 255
    assert decode_u8_16x16(encode_u8_16x16(np.zeros((16,16)))).max() == 0

def test_unknown_keys_ignored():
    d = to_dict(_graph())
    d["extra"] = 1
    d["nodes"][0]["future"] = 2
    assert graph_from_dict(d) == _graph()
