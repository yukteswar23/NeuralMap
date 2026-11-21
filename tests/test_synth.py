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

def test_synth_details(tmp_path):
    rd = synth_run(tmp_path / "run", steps=400, every=10)
    g = graph_from_dict(json.loads((rd/"graph.json").read_text()))
    assert len([e for e in g.edges if e.kind == "skip"]) == 2
    assert all(n.n_units >= len(n.sampled_units) and len(n.sampled_units) <= 128 for n in g.nodes)
    frames = [frame_from_dict(json.loads(l)) for l in (rd/"frames.ndjson").read_text().splitlines()]
    assert frames[0].loss > frames[-1].loss
    for n in g.nodes:
        st = frames[-1].layers[n.id]
        assert len(st.unit_act) == len(n.sampled_units)
        assert len(st.act_hist) == 32 and len(st.hist_edges) == 33
    assert sum(a.kind == "vanishing_grad" for f in frames for a in f.alerts) == 1
    dead = frames[-1].layers["blocks.0.mlp.fc1"].dead_frac
    assert dead >= 0.79 and frames[10].layers["blocks.0.mlp.fc1"].dead_frac < 0.1
    roles = json.loads((rd/"roles.json").read_text())
    assert any("previous-token" in h["role"] for r in roles.values() for h in r.get("heads", []))
    topk = json.loads((rd/"topk.json").read_text())
    ex = next(iter(next(iter(topk.values())).values()))[0]
    assert isinstance(ex["sample"], str) and {"value", "step"} <= set(ex)
    meta = json.loads((rd/"meta.json").read_text())
    assert {"name","model","every","started","framework"} <= set(meta)

def test_synth_attention_entropy_normalised(tmp_path):
    rd = synth_run(tmp_path / "run", steps=100, every=10)
    for line in (rd / "frames.ndjson").read_text().splitlines():
        for st in json.loads(line)["layers"].values():
            if st.get("attn"):
                assert all(0.0 <= e <= 1.0 for e in st["attn"]["entropy"])
                for k in ("diag", "prev", "first"):
                    assert all(0.0 <= v <= 1.0 for v in st["attn"][k])


def test_synth_roles_and_alerts_come_from_the_analyzer(tmp_path):
    """synth runs its frames through the real Analyzer: same role shape, names and thresholds as a run."""
    import subprocess, sys
    from neuralmap.analysis import Analyzer
    from neuralmap.synth import DEAD_LAYER, VANISH_LAYER
    rd = synth_run(tmp_path / "run", steps=400, every=10)
    g = graph_from_dict(json.loads((rd / "graph.json").read_text()))
    frames = [frame_from_dict(json.loads(l)) for l in (rd / "frames.ndjson").read_text().splitlines()]
    roles = json.loads((rd / "roles.json").read_text())
    written = [(f.step, a.layer, a.kind) for f in frames for a in f.alerts]
    an = Analyzer(g)
    replayed = []
    for f in frames:
        f.alerts = []
        replayed += [(f.step, a.layer, a.kind) for a in an.update(f)]
    assert written == replayed
    assert json.loads(json.dumps(an.roles())) == roles
    kinds = {(layer, kind) for _, layer, kind in written}
    assert (DEAD_LAYER, "dead") in kinds and (VANISH_LAYER, "vanishing_grad") in kinds
    assert roles[DEAD_LAYER]["role"] == "dead layer" and roles[VANISH_LAYER]["role"] == "gradient bottleneck"
    assert all(isinstance(r["hypothesis"], bool) for r in roles.values())
    heads = [h for r in roles.values() for h in r.get("heads", [])]
    assert heads and all(h["hypothesis"] is True and h["role"].endswith(" head") for h in heads)
    first = {kind: step for step, layer, kind in reversed(written) if layer in (DEAD_LAYER, VANISH_LAYER)}
    assert 200 < first["dead"] < 400 and 100 < first["vanishing_grad"] < 400   # they appear mid-run
    out = subprocess.run([sys.executable, "-c", "import sys, neuralmap.synth; print('torch' in sys.modules)"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
