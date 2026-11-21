"""Synthetic census for synth runs: structured made-up fingerprints through the real layout.

Fingerprints are invented; everything downstream is not. Each census goes through
``run_layout`` (aligned to the previous one by canonical neuron id) and is written with
``CensusWriter``, so the files have exactly the shape of a recorded census.

Story per layer: neurons belong to a few response groups living in a layer-specific subspace
of probe-response space; the group centres rotate slowly over training (drift). In the synth
run's "dead" layer a growing group of neurons goes silent on the probe after the onset step.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .. import __version__
from .layout import neuron_key, run_layout
from .schema import FLAG_CONSTANT, FLAG_NO_SUPPORT, FLAG_SILENT, CensusMeta, CensusWriter

PROBE = 32            # synthetic probe samples; sequence layers get (mean, max) pairs -> 64 columns
SUBSPACE = 6          # rank of each layer's response subspace
CANDIDATES = 12       # fixed candidate producers/consumers per neuron for edge scores
NO_EDGE = 0xFFFFFFFF


def _width(node: dict) -> int:
    shape = node.get("out_shape") or []
    return int(shape[-1]) if shape else int(node.get("n_units", 1))


def _is_sequence(node: dict) -> bool:
    return len(node.get("out_shape") or []) >= 3


class _Layer:
    """Persistent synthetic structure of one layer (fixed across censuses)."""

    def __init__(self, number: int, node: dict, n: int, offset: int, rng: np.random.Generator):
        self.number, self.id, self.kind, self.n, self.offset = number, node["id"], node["kind"], n, offset
        self.sequence = _is_sequence(node)
        self.seq_len = int(node["out_shape"][-2]) if self.sequence else 1
        cols = 2 * PROBE if self.sequence else PROBE
        self.basis = rng.normal(size=(SUBSPACE, cols)) / np.sqrt(SUBSPACE)
        n_groups = int(np.clip(n // 64 + 2, 2, 8))
        self.centres = rng.normal(0, 3.0, (2, n_groups, SUBSPACE))   # drift endpoints
        self.group = rng.integers(0, n_groups, n)
        self.offsets = rng.normal(0, 0.6, (n, SUBSPACE))
        self.bias = rng.normal(0, 0.5, cols)
        self.silence_rank = rng.permutation(n)
        self.argmax_pos = rng.integers(0, self.seq_len, (n, 3))
        self.grad_scale = rng.lognormal(0.0, 0.4, n)

    def fingerprints(self, phase: float, silent_frac: float, rng) -> tuple[np.ndarray, np.ndarray]:
        theta = 0.8 * phase
        centres = np.cos(theta) * self.centres[0] + np.sin(theta) * self.centres[1]
        F = (centres[self.group] + self.offsets) @ self.basis + self.bias
        F += rng.normal(0, 0.15, F.shape)
        if self.kind == "activation":
            F = np.logaddexp(0.0, F)                       # softplus: non-negative like GELU/ReLU
        silent = self.silence_rank < int(round(silent_frac * self.n))
        F[silent] = 0.0
        return F.astype(np.float32), silent


def _edge_candidates(cons: int, prod: int, rng) -> tuple[np.ndarray, np.ndarray]:
    cand = rng.integers(0, prod, (cons, min(CANDIDATES, prod)))
    return cand, rng.normal(0, 1.0, cand.shape)


def _top3(ids: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-3 by |score| per row, padded with NO_EDGE / 0 when fewer than 3 candidates."""
    order = np.argsort(-np.abs(scores), axis=1, kind="stable")[:, :3]
    out_id = np.full((len(ids), 3), NO_EDGE, np.uint32)
    out_s = np.zeros((len(ids), 3), np.float32)
    take = order.shape[1]
    out_id[:, :take] = np.take_along_axis(ids, order, axis=1)
    out_s[:, :take] = np.take_along_axis(scores, order, axis=1)
    return out_id, out_s


def _describe(members: np.ndarray, layers: list[_Layer], layer_of: np.ndarray,
              mean_abs: np.ndarray, silent: np.ndarray) -> str:
    """Descriptor from inspectable evidence only: layer composition, activity quartile, silence."""
    counts = np.bincount(layer_of[members], minlength=len(layers))
    top = int(counts.argmax())
    parts = [f"{100 * counts[top] / len(members):.0f} % {layers[top].id}"]
    q1, q3 = np.quantile(mean_abs, [0.25, 0.75])
    median = float(np.median(mean_abs[members]))
    parts.append("upper-quartile activity" if median >= q3 else
                 "lower-quartile activity" if median <= q1 else "mid activity")
    frac = float(silent[members].mean())
    if frac > 0:
        parts.append(f"{100 * frac:.0f} % silent on probe")
    return " · ".join(parts)


def synth_census(run_dir: Path, graph: dict, steps: list[int], n_per_layer: dict[str, int] | None,
                 seed=0) -> None:
    """Write one synthetic census per step in `steps` under run_dir/census.

    graph: v1 graph dict (nodes with id, kind, out_shape; edges with src, dst, kind).
    n_per_layer: neurons per layer id (layers not listed keep their graph width); None = widths
    from the graph.
    """
    from ..synth import DEAD_LAYER, DEAD_ONSET  # late import: neuralmap.synth imports this module

    rng = np.random.default_rng(seed)
    layers, offset = [], 0
    for number, node in enumerate(graph["nodes"]):
        n = (n_per_layer or {}).get(node["id"], _width(node))
        layers.append(_Layer(number, node, n, offset, rng))
        offset += n
    total = offset
    by_id = {layer.id: layer for layer in layers}
    layer_of = np.concatenate([np.full(layer.n, layer.number) for layer in layers])
    within = np.concatenate([np.arange(layer.n) for layer in layers])
    keys = neuron_key(layer_of, within)

    producer = {}
    for edge in graph.get("edges", []):
        if edge.get("kind", "data") == "data" and edge["dst"] in by_id and edge["src"] in by_id:
            producer.setdefault(edge["dst"], by_id[edge["src"]])
    consumer = {}
    for dst, src in producer.items():
        consumer.setdefault(src.id, by_id[dst])
    in_cand = {lid: _edge_candidates(by_id[lid].n, src.n, rng) for lid, src in producer.items()}
    out_cand = {lid: _edge_candidates(by_id[lid].n, dst.n, rng) for lid, dst in consumer.items()}

    writer = CensusWriter(Path(run_dir))
    last = max(steps) if steps else 1
    prev = None
    for step in steps:
        t0 = time.perf_counter()
        noise = np.random.default_rng([seed, step])
        blocks, silent_blocks = [], []
        for layer in layers:
            frac = 0.0
            if layer.id == DEAD_LAYER and step > DEAD_ONSET:
                frac = min(0.8, 0.02 + 0.78 * (step - DEAD_ONSET) / 100)
            F, silent = layer.fingerprints(step / last, frac, noise)
            blocks.append(F)
            silent_blocks.append(silent)
        F = np.concatenate(blocks)
        silent = np.concatenate(silent_blocks)
        t_forward = time.perf_counter() - t0

        res = run_layout(F, prev, seed=seed, ids=keys)
        prev = res

        t0 = time.perf_counter()
        mean_abs = np.abs(F).mean(axis=1)
        stat = np.concatenate([b[:, PROBE:] if layer.sequence else b
                               for b, layer in zip(blocks, layers)])   # max over positions
        top = np.argsort(-stat, axis=1, kind="stable")[:, :3]
        grad_decay = np.array([0.2 * np.exp(-step / 40) if layer.kind == "embedding"
                               else 0.5 * np.exp(-step / 300) + 0.05 for layer in layers])
        grad = np.concatenate([layer.grad_scale for layer in layers]) * grad_decay[layer_of] * 0.1
        grad[silent] = 0.0
        metrics = np.column_stack([mean_abs, grad, np.full(total, np.nan), res["residual"]])

        flags = np.zeros(total, np.uint8)
        flags[res["constant"]] |= FLAG_CONSTANT
        flags[silent] |= FLAG_SILENT | FLAG_CONSTANT
        box = np.zeros((total, 3, 4), np.uint16)
        for layer in layers:
            rows = slice(layer.offset, layer.offset + layer.n)
            if layer.sequence:  # causal token window [0, argmax position] for each top sample
                box[rows, :, 2] = 1
                box[rows, :, 3] = layer.argmax_pos + 1
            else:
                flags[rows] |= FLAG_NO_SUPPORT

        in_id = np.full((total, 3), NO_EDGE, np.uint32)
        in_s = np.zeros((total, 3), np.float32)
        out_id, out_s = in_id.copy(), in_s.copy()
        for lid, (cand, w) in in_cand.items():
            layer, src = by_id[lid], producer[lid]
            rows = slice(layer.offset, layer.offset + layer.n)
            scores = w * mean_abs[src.offset + cand]
            in_id[rows], in_s[rows] = _top3(src.offset + cand, scores)
        for lid, (cand, w) in out_cand.items():
            layer, dst = by_id[lid], consumer[lid]
            rows = slice(layer.offset, layer.offset + layer.n)
            scores = w * mean_abs[rows, None]
            out_id[rows], out_s[rows] = _top3(dst.offset + cand, scores)

        clusters = []
        for c in res["clusters"]:
            members = np.flatnonzero(res["cluster"] == c["id"])
            clusters.append(c | {"descriptor": _describe(members, layers, layer_of, mean_abs, silent)})
        arrays = {
            "pos": res["pos"].astype("<f2"), "pos_raw": res["pos_raw"].astype("<f2"),
            "metrics": metrics.astype("<f2"), "flags": flags,
            "layer": layer_of.astype("<u2"), "cluster": res["cluster"].astype("<u2"),
            "index": within.astype("<u4"),
            "top": top.astype("<u2"), "topv": np.take_along_axis(stat, top, axis=1).astype("<f2"),
            "box": box.reshape(total, 12),
            "in_id": in_id, "in_s": in_s.astype("<f2"), "out_id": out_id, "out_s": out_s.astype("<f2"),
            "e8": res["e8"].astype("<f2"),
        }
        meta = CensusMeta(
            step=int(step), n=total,
            layers=[{"id": layer.id, "n": layer.n, "offset": layer.offset, "kind": layer.kind,
                     "censused": True, "reason": None} for layer in layers],
            clusters=clusters,
            diagnostics=res["diagnostics"] | {"silent_frac": float(silent.mean())},
            timings=res["timings"] | {"forward": round(t_forward, 4),
                                      "statistics": round(time.perf_counter() - t0, 4)},
            provenance={"neuralmap": __version__, "model": graph.get("model_name", "synthetic"),
                        "framework": "synthetic", "seed": seed,
                        "probe": {"kind": "synthetic", "size": PROBE, "hash": None},
                        "layout": {"method": "landmark", "embed": 32, "n_landmarks": 4096,
                                   "k": 15, "place_k": 8}},
        )
        writer.write(meta, arrays)
