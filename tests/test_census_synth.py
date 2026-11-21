"""Synthetic census: `neuralmap synth DIR --neurons N` writes readable, aligned censuses."""
import json

import numpy as np

from neuralmap.census import FLAG_CONSTANT, FLAG_SILENT, CensusReader
from neuralmap.census.synth import synth_census
from neuralmap.cli import main
from neuralmap.synth import DEAD_LAYER, DEAD_ONSET


def test_synth_neurons_writes_aligned_censuses(tmp_path):
    run = tmp_path / "s"
    assert main(["synth", str(run), "--steps", "300", "--neurons", "5000"]) == 0
    reader = CensusReader(run)
    index = reader.index()
    assert len(index) >= 3
    steps = [e["step"] for e in index]
    assert any(s <= DEAD_ONSET for s in steps) and any(s > DEAD_ONSET for s in steps)

    for e in index:
        k = e["k"]
        meta = reader.meta(k)
        assert e["n"] == meta["n"] == 5000
        assert sum(layer["n"] for layer in meta["layers"]) == 5000
        for name in ("pos", "pos_raw", "metrics", "flags", "layer", "cluster", "index", "top",
                     "topv", "box", "in_id", "in_s", "out_id", "out_s", "e8"):
            assert len(reader.array(k, name)) == 5000, name
        assert np.isfinite(reader.array(k, "pos")).all()

        flags = np.asarray(reader.array(k, "flags"))[:, 0]
        silent = (flags & FLAG_SILENT) > 0
        layer = np.asarray(reader.array(k, "layer"))[:, 0]
        dead = next(i for i, lay in enumerate(meta["layers"]) if lay["id"] == DEAD_LAYER)
        if e["step"] <= DEAD_ONSET:
            assert not silent.any()
        else:
            assert silent.any()
            assert (layer[silent] == dead).all()
            assert ((flags[silent] & FLAG_CONSTANT) > 0).all()

        if k > 0:  # aligned onto the previous census
            assert meta["diagnostics"]["n_shared"] > 4000
            assert meta["diagnostics"]["alignment_rms"] is not None
            assert any(c["stability"] is not None for c in meta["clusters"])

    first = index[0]["k"]
    assert reader.meta(first)["diagnostics"]["trustworthiness"] > 0.5
    provenance = json.loads((run / "census" / "index.json").read_text())["provenance"]
    assert provenance["probe"]["kind"] == "synthetic"


def test_synth_census_uses_graph_widths(tmp_path):
    graph = {"nodes": [
        {"id": "a", "kind": "linear", "out_shape": [1, 40]},
        {"id": "b", "kind": "activation", "out_shape": [1, 40]},
        {"id": "c", "kind": "linear", "out_shape": [1, 10]},
    ], "edges": [{"src": "a", "dst": "b", "kind": "data"}, {"src": "b", "dst": "c", "kind": "data"}]}
    synth_census(tmp_path, graph, [10, 20, 30], None, seed=1)
    reader = CensusReader(tmp_path)
    assert [e["n"] for e in reader.index()] == [90, 90, 90]
    in_id = np.asarray(reader.array(2, "in_id"))
    layer = np.asarray(reader.array(2, "layer"))[:, 0]
    # incoming edges of layer b come from layer a (rows 0..39); layer a has none
    assert (in_id[layer == 1] < 40).all()
    assert (in_id[layer == 0] == 0xFFFFFFFF).all()


def test_synth_without_neurons_writes_no_census(tmp_path):
    assert main(["synth", str(tmp_path / "s"), "--steps", "20"]) == 0
    assert not (tmp_path / "s" / "census").exists()
