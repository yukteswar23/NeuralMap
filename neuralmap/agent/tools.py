"""Read-only tools for querying recorded NeuralMap runs."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from ..census.schema import CensusReader, FLAG_SILENT, METRIC_COLS
from ..recorder import RunReader


def _ctx(path, census=-1):
    run = RunReader(Path(path)); reader = CensusReader(Path(path)); index = reader.index()
    entry = index[census] if census < 0 else next(e for e in index if e["k"] == census)
    k = entry["k"]; meta = reader.meta(k)
    arrays = {name: reader.array(k, name) for name in (
        "metrics", "flags", "layer", "index", "cluster", "pos", "pos_raw")}
    return run, reader, entry, meta, k, arrays


def _prov(k, step, field): return {"census": k, "step": step, "field": field}
def _error(exc): return {"error": str(exc)}


def _row(meta, arrays, neuron_id):
    if not isinstance(neuron_id, str) or ":" not in neuron_id: raise ValueError("neuron_id must be 'layer_id:index'")
    layer_id, index = neuron_id.rsplit(":", 1)
    try: index = int(index); layer = next(x for x in meta["layers"] if x["id"] == layer_id)
    except (ValueError, StopIteration): raise ValueError(f"unknown neuron id {neuron_id!r}") from None
    if index < 0 or index >= layer["n"]: raise ValueError(f"neuron index out of range: {neuron_id!r}")
    row = layer["offset"] + index
    result = {"neuron_id": neuron_id, "row": row, "layer": layer_id, "index": index}
    result.update(dict(zip(METRIC_COLS, map(float, arrays["metrics"][row]))))
    result.update({"flags": int(arrays["flags"][row, 0]), "cluster": int(arrays["cluster"][row, 0]), "pos": [float(v) for v in arrays["pos"][row]]})
    return row, result


def run_summary(run_dir: Path, **kw):
    try:
        run, reader, _, meta, k, _ = _ctx(run_dir)
        return {"meta": run.get_meta(), "step": meta["step"], "censuses": reader.index(), "provenance": _prov(k, meta["step"], "run summary")}
    except Exception as exc: return _error(exc)


def list_layers(run_dir: Path, **kw):
    try:
        _, _, _, meta, k, _ = _ctx(run_dir); return {"layers": meta["layers"], "provenance": _prov(k, meta["step"], "layers")}
    except Exception as exc: return _error(exc)


def layer_stats(run_dir: Path, layer: str, last: int = 50, **kw):
    try:
        frames = RunReader(Path(run_dir)).get_frames()[-int(last):]
        stats = [{"step": f["step"], **f.get("layers", {}).get(layer, {})} for f in frames if layer in f.get("layers", {})]
        return {"layer": layer, "stats": stats, "provenance": _prov(None, stats[-1]["step"] if stats else None, f"frames.layers.{layer}")}
    except Exception as exc: return _error(exc)


def alerts(run_dir: Path, kind=None, **kw):
    try:
        out = []
        for frame in RunReader(Path(run_dir)).get_frames():
            out.extend({"step": frame["step"], **a} for a in frame.get("alerts", []) if kind is None or a.get("kind") == kind)
        return {"alerts": out, "provenance": _prov(None, None, "frames.alerts")}
    except Exception as exc: return _error(exc)


def roles(run_dir: Path, **kw):
    try: return {"roles": RunReader(Path(run_dir)).get_roles(), "provenance": _prov(None, None, "roles.json")}
    except Exception as exc: return _error(exc)


def neuron(run_dir: Path, neuron_id: str, census=-1, **kw):
    try:
        _, _, _, meta, k, arrays = _ctx(run_dir, census); _, result = _row(meta, arrays, neuron_id)
        result["provenance"] = _prov(k, meta["step"], "neuron census arrays"); return result
    except Exception as exc: return _error(exc)


def cluster(run_dir: Path, cluster_id, census=-1, **kw):
    try:
        _, _, _, meta, k, arrays = _ctx(run_dir, census); cid = int(cluster_id)
        ids = np.flatnonzero(arrays["cluster"][:, 0] == cid)
        return {"cluster_id": cid, "neurons": [int(i) for i in ids], "provenance": _prov(k, meta["step"], "cluster")}
    except Exception as exc: return _error(exc)


def find_neurons(run_dir: Path, criterion: str, value=None, limit=20, census=-1, **kw):
    try:
        _, _, _, meta, k, a = _ctx(run_dir, census); n = len(a["flags"]); ids = np.arange(n)
        layers = np.empty(n, dtype=object)
        for layer in meta["layers"]: layers[layer["offset"]:layer["offset"] + layer["n"]] = layer["id"]
        flags = a["flags"][:, 0]; metrics = a["metrics"]
        if criterion == "silent": ids = ids[(flags & FLAG_SILENT) != 0]
        elif criterion == "most_active": ids = ids[np.argsort(-metrics[:, 0], kind="stable")]
        elif criterion == "highest_grad": ids = ids[np.argsort(-metrics[:, 1], kind="stable")]
        elif criterion == "layer": ids = ids[layers == str(value)]
        elif criterion == "cluster": ids = ids[a["cluster"][:, 0] == int(value)]
        else: raise ValueError(f"unknown criterion {criterion!r}")
        rows = []
        for row in ids[:max(0, int(limit))]:
            layer = next(x for x in meta["layers"] if x["offset"] <= row < x["offset"] + x["n"])
            rows.append(_row(meta, a, f"{layer['id']}:{row-layer['offset']}")[1])
        return {"neurons": rows, "provenance": _prov(k, meta["step"], "census arrays")}
    except Exception as exc: return _error(exc)


def edges(run_dir: Path, neuron_id: str, hops=1, census=-1, **kw):
    try:
        _, reader, _, meta, k, a = _ctx(run_dir, census); row, item = _row(meta, a, neuron_id)
        out = {"neuron": item, "inputs": [], "outputs": []}
        for side in ("in", "out"):
            try:
                ids = reader.array(k, side + "_id"); scores = reader.array(k, side + "_s")
                # Census edge arrays use UINT32_MAX as their padding sentinel; zero is
                # a valid neuron index and must remain queryable.
                out["inputs" if side == "in" else "outputs"] = [
                    {"id": int(i), "score": float(s)}
                    for i, s in zip(ids[row], scores[row]) if int(i) != 0xFFFFFFFF
                ]
            except KeyError: pass
        out["hops"] = int(hops); out["provenance"] = _prov(k, meta["step"], "edge arrays"); return out
    except Exception as exc: return _error(exc)


def census_diff(run_dir: Path, a=-2, b=-1, top=20, **kw):
    try:
        _, _, _, ma, ka, aa = _ctx(run_dir, a); _, _, _, mb, kb, ab = _ctx(run_dir, b)
        def neuron_keys(meta, arrays):
            keys = [None] * len(arrays["pos"])
            layer_names = [layer["id"] for layer in meta["layers"]]
            for row, (layer_no, unit_no) in enumerate(zip(arrays["layer"][:, 0], arrays["index"][:, 0])):
                layer_no = int(layer_no)
                if 0 <= layer_no < len(layer_names):
                    keys[row] = (layer_names[layer_no], int(unit_no))
            return keys

        keys_a, keys_b = neuron_keys(ma, aa), neuron_keys(mb, ab)
        rows_a = {key: row for row, key in enumerate(keys_a) if key is not None}
        rows_b = {key: row for row, key in enumerate(keys_b) if key is not None}
        shared = sorted(rows_a.keys() & rows_b.keys())
        delta = np.asarray([
            np.linalg.norm(ab["pos"][rows_b[key]].astype(float) - aa["pos"][rows_a[key]].astype(float))
            for key in shared
        ])
        order = np.argsort(-delta, kind="stable")[:max(0, int(top))]
        changes = []
        for i in order:
            key = shared[int(i)]; ra, rb = rows_a[key], rows_b[key]
            changes.append({"neuron_id": f"{key[0]}:{key[1]}", "position_change": float(delta[i]),
                            "cluster_a": int(aa["cluster"][ra, 0]), "cluster_b": int(ab["cluster"][rb, 0])})
        cluster_changes = sum(int(aa["cluster"][rows_a[key], 0]) != int(ab["cluster"][rows_b[key], 0])
                              for key in shared)
        return {"neurons": changes, "cluster_changes": cluster_changes, "n_shared": len(shared),
                "provenance": _prov(kb, mb["step"], f"pos/cluster census {ka}->{kb}")}
    except Exception as exc: return _error(exc)


def receptive_field(run_dir: Path, neuron_id: str, census=-1, **kw):
    try:
        _, reader, _, meta, k, a = _ctx(run_dir, census); row, item = _row(meta, a, neuron_id)
        try: boxes = reader.array(k, "box")[row].tolist()
        except KeyError: boxes = None
        return {"neuron": item, "boxes": boxes, "provenance": _prov(k, meta["step"], "box")}
    except Exception as exc: return _error(exc)


def figures(run_dir: Path, **kw):
    try:
        paths = sorted(str(p.relative_to(Path(run_dir))) for p in Path(run_dir).rglob("*.png"))
        return {"figures": paths, "provenance": _prov(None, None, "run png files")}
    except Exception as exc: return _error(exc)


def measurement_definition(run_dir: Path, name: str, **kw):
    try:
        text = (Path(__file__).parents[2] / "docs" / "measurements.md").read_text(encoding="utf-8")
        marker = f"## {name}"; start = text.find(marker)
        if start < 0: raise ValueError(f"unknown measurement {name!r}")
        end = text.find("\n## ", start + len(marker)); section = text[start:end if end >= 0 else None].strip()
        return {"name": name, "definition": section, "provenance": _prov(None, None, "docs/measurements.md")}
    except Exception as exc: return _error(exc)


_PARAMS = {
    "run_summary": {}, "list_layers": {}, "layer_stats": {"layer": "string", "last": "integer (default 50)"},
    "alerts": {"kind": "string | null"}, "roles": {},
    "neuron": {"neuron_id": "layer_id:index"},
    "cluster": {"cluster_id": "integer", "census": "integer (default -1, latest)"},
    "find_neurons": {"criterion": "silent | most_active | highest_grad | layer | cluster",
                      "value": "string | number | null", "limit": "integer (default 20)",
                      "census": "integer (default -1, latest)"},
    "edges": {"neuron_id": "layer_id:index", "hops": "integer (default 1)"},
    "census_diff": {"a": "integer (default -2)", "b": "integer (default -1)", "top": "integer (default 20)"},
    "receptive_field": {"neuron_id": "layer_id:index"}, "figures": {},
    "measurement_definition": {"name": "measurement section title"},
}
TOOLS = {name: {"function": fn, "doc": fn.__doc__ or fn.__name__, "params": _PARAMS[name]} for name, fn in {
    "run_summary": run_summary, "list_layers": list_layers, "layer_stats": layer_stats, "alerts": alerts,
    "roles": roles, "neuron": neuron, "cluster": cluster, "find_neurons": find_neurons, "edges": edges,
    "census_diff": census_diff, "receptive_field": receptive_field, "figures": figures,
    "measurement_definition": measurement_definition}.items()}
