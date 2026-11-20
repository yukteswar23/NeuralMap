"""Torch-free synthetic run generator: a dev fixture for the web UI and tests."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .protocol import (Alert, Edge, Frame, Graph, LayerNode, LayerStats,
                       encode_u8_16x16, to_dict)

D_MODEL, N_HEADS, D_MLP, VOCAB, SEQ, N_BLOCKS = 64, 4, 256, 65, 32, 2
MAX_SAMPLED = 128
DEAD_LAYER = "blocks.0.mlp.fc1"
VANISH_LAYER = "embed"
HEAD_KINDS = ("diagonal", "previous-token", "first-token", "uniform")
CORPUS = ("First Citizen: Before we proceed any further, hear me speak. "
          "All: Speak, speak. First Citizen: You are all resolved rather to die "
          "than to famish? All: Resolved. resolved.")


def _node(id_, kind, label, params, n_units, meta=None) -> LayerNode:
    stride = max(1, -(-n_units // MAX_SAMPLED))
    return LayerNode(id=id_, kind=kind, label=label, in_shape=[1, SEQ, D_MODEL],
                     out_shape=[1, SEQ, D_MODEL if kind == "attention" else n_units],
                     params=params, n_units=n_units,
                     sampled_units=list(range(0, n_units, stride))[:MAX_SAMPLED],
                     depth=0, meta=meta or {})


def _build_graph() -> Graph:
    nodes = [_node("embed", "embedding", f"Embedding({VOCAB}, {D_MODEL})", VOCAB * D_MODEL, D_MODEL)]
    nodes[0].in_shape = [1, SEQ]
    for b in range(N_BLOCKS):
        p = f"blocks.{b}"
        nodes += [
            _node(f"{p}.norm1", "norm", f"LayerNorm({D_MODEL})", 2 * D_MODEL, D_MODEL),
            _node(f"{p}.attn", "attention", f"MultiheadAttention({D_MODEL}, h={N_HEADS})",
                  4 * D_MODEL * D_MODEL + 4 * D_MODEL, N_HEADS, {"heads": N_HEADS}),
            _node(f"{p}.norm2", "norm", f"LayerNorm({D_MODEL})", 2 * D_MODEL, D_MODEL),
            _node(f"{p}.mlp.fc1", "linear", f"Linear({D_MODEL}->{D_MLP})", D_MODEL * D_MLP + D_MLP, D_MLP),
            _node(f"{p}.mlp.act", "activation", "GELU", 0, D_MLP),
            _node(f"{p}.mlp.fc2", "linear", f"Linear({D_MLP}->{D_MODEL})", D_MLP * D_MODEL + D_MODEL, D_MODEL),
        ]
    nodes += [_node("norm_f", "norm", f"LayerNorm({D_MODEL})", 2 * D_MODEL, D_MODEL),
              _node("head", "linear", f"Linear({D_MODEL}->{VOCAB})", D_MODEL * VOCAB + VOCAB, VOCAB)]
    for i, n in enumerate(nodes):
        n.depth = i
    edges = [Edge(a.id, b.id) for a, b in zip(nodes, nodes[1:])]
    edges += [Edge("embed", "blocks.1.norm1", "skip"), Edge("blocks.1.norm1", "norm_f", "skip")]
    return Graph("SynthTransformer", "synthetic", sum(n.params for n in nodes), nodes, edges)


def _attn_pattern(kind: str, sharp: float, rng) -> np.ndarray:
    """Causal 16x16 attention map for one head; sharp in [0,1] blends from uniform toward the motif."""
    i, j = np.indices((16, 16))
    motif = {"diagonal": i == j, "previous-token": (j == i - 1) | ((i == 0) & (j == 0)),
             "first-token": j == 0, "uniform": np.ones((16, 16), bool)}[kind].astype(float)
    w = (1 - sharp) + sharp * 12.0 * motif
    w = w * (1 + 0.1 * rng.random((16, 16))) * (j <= i)
    return w / w.sum(axis=1, keepdims=True)


def _attn_stats(patterns: list[np.ndarray]) -> dict:
    return {
        "patterns": [encode_u8_16x16(p) for p in patterns],
        "entropy": [float(np.clip(-(p * np.log(p + 1e-12)).sum(axis=1).mean() / np.log(p.shape[1]), 0.0, 1.0))
                    for p in patterns],  # normalised by log(S): 0 = one-hot, 1 = uniform
        "diag": [float(np.diag(p).mean()) for p in patterns],
        "prev": [float(np.diag(p, -1).mean()) for p in patterns],
        "first": [float(p[:, 0].mean()) for p in patterns],
    }


def _hist(rng, mean, std, kind) -> tuple[list[int], list[float]]:
    x = rng.normal(mean, std, 2048)
    if kind == "activation":
        x = np.where(x > 0, x, 0.1 * x)
    edges = np.linspace(-4.0, 4.0, 33)
    counts, _ = np.histogram(np.clip(x, -4.0, 4.0), bins=edges)
    return counts.astype(int).tolist(), edges.tolist()


def _roles(graph: Graph) -> dict:
    roles = {}
    for n in graph.nodes:
        if n.kind == "attention":
            roles[n.id] = {
                "role": "mixes information across token positions",
                "evidence": "Heads show distinct positional patterns (diagonal, previous-token, first-token, uniform).",
                "hypothesis": "Specialised heads route local context and act as attention sinks.",
                "heads": [
                    {"head": 0, "role": "self-attention head", "evidence": "Mass concentrated on the diagonal."},
                    {"head": 1, "role": "previous-token head", "evidence": "Most attention mass on position i-1."},
                    {"head": 2, "role": "attention sink head", "evidence": "Most attention mass on the first token."},
                    {"head": 3, "role": "bag-of-words head", "evidence": "Near-uniform attention over the causal window."},
                ]}
        elif n.kind == "embedding":
            roles[n.id] = {"role": "token identity encoder", "evidence": "Maps each of 65 characters to a 64-d vector.",
                           "hypothesis": "Vowels and consonants cluster in embedding space."}
        elif n.kind == "norm":
            roles[n.id] = {"role": "scale stabiliser", "evidence": "Output std stays near 1 across training.",
                           "hypothesis": "Keeps residual-stream magnitude controlled."}
        elif n.kind == "activation":
            roles[n.id] = {"role": "feature gating", "evidence": "Sparse positive activations after GELU.",
                           "hypothesis": "Units act as sparse feature detectors."}
        elif n.id == DEAD_LAYER:
            roles[n.id] = {"role": "feature expansion (partly dead)",
                           "evidence": "Dead-unit fraction climbs to ~0.8 after step 200.",
                           "hypothesis": "A high learning rate pushed units into the negative regime."}
        elif n.id == "head":
            roles[n.id] = {"role": "next-character classifier", "evidence": "Projects residual stream to 65 logits.",
                           "hypothesis": "Reads out character-frequency and bigram features."}
        else:
            roles[n.id] = {"role": "feature mixing", "evidence": "Dense projection with moderate weight norm.",
                           "hypothesis": "Writes learned features back into the residual stream."}
    return roles


def _topk(graph: Graph, rng, steps: int) -> dict:
    out = {}
    for n in graph.nodes:
        if n.kind != "activation":
            continue
        out[n.id] = {}
        for u in n.sampled_units[:8]:
            exs = []
            for _ in range(5):
                s = int(rng.integers(0, len(CORPUS) - 24))
                exs.append({"value": float(rng.uniform(1.5, 4.0)), "step": int(rng.integers(1, steps + 1)),
                            "sample": CORPUS[s:s + 24]})
            out[n.id][str(u)] = sorted(exs, key=lambda e: -e["value"])
    return out


def synth_run(run_dir: Path, steps: int = 400, every: int = 10, seed: int = 0) -> Path:
    """Write a complete synthetic run directory and return it."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    graph = _build_graph()
    unit_rank = {n.id: rng.permutation(len(n.sampled_units)) for n in graph.nodes}
    meta = {"name": "synthetic", "model": graph.model_name, "every": every, "steps": steps,
            "seed": seed, "framework": "synthetic", "started": datetime.now().isoformat(timespec="seconds")}

    frames, vanish_fired, dead_fired = [], False, False
    for step in range(every, steps + 1, every):
        prog = step / steps
        loss = 4.2 * np.exp(-step / (0.25 * steps)) + 1.3 + rng.normal(0, 0.03)
        layers, alerts = {}, []
        for n in graph.nodes:
            dead = 0.02 + 0.01 * rng.random()
            if n.id == DEAD_LAYER and step > 200:
                dead = min(0.8, 0.02 + 0.78 * (step - 200) / 100)
            std = 1.0 if n.kind == "norm" else 0.6 + 0.8 * prog + 0.05 * rng.random()
            mean = 0.0 if n.kind == "norm" else (0.15 if n.kind == "activation" else 0.02 * rng.normal())
            hist, edges = _hist(rng, mean, std, n.kind)
            unit = np.abs(rng.normal(0.5 + 0.3 * prog, 0.15, len(n.sampled_units)))
            unit[unit_rank[n.id] < int(round(dead * len(unit)))] *= 0.01
            st = LayerStats(act_mean=float(mean), act_std=float(std), act_hist=hist, hist_edges=edges,
                            dead_frac=float(dead), sat_frac=float(0.01 + 0.02 * prog * rng.random()),
                            unit_act=unit.tolist())
            if n.params:
                base = 0.2 * np.exp(-step / 40) if n.id == VANISH_LAYER else 0.5 * np.exp(-step / 300) + 0.05
                st.grad_norm = float(base * (1 + 0.1 * rng.normal()))
                st.weight_norm = float(8.0 * (1 + 0.5 * prog) + 0.1 * rng.normal())
                st.update_ratio = float(max(1e-5, 2e-3 * np.exp(-step / 200) * (1 + 0.2 * rng.normal())))
                if n.id == VANISH_LAYER and not vanish_fired and st.grad_norm < 1e-3:
                    vanish_fired = True
                    alerts.append(Alert(step, n.id, "vanishing_grad",
                                        f"{n.id}: gradient norm collapsed to {st.grad_norm:.1e}",
                                        {"grad_norm": st.grad_norm, "threshold": 1e-3}))
            if n.id == DEAD_LAYER and dead > 0.5 and not dead_fired:
                dead_fired = True
                alerts.append(Alert(step, n.id, "dead", f"{n.id}: {dead:.0%} of units are dead",
                                    {"dead_frac": float(dead)}))
            if n.kind == "attention":
                sharp = min(1.0, prog * 1.5)
                st.attn = _attn_stats([_attn_pattern(HEAD_KINDS[h % 4], sharp, rng) for h in range(n.n_units)])
            layers[n.id] = st
        frames.append(Frame(step=step, t=float(step * 0.05), loss=float(loss), layers=layers, alerts=alerts))

    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "graph.json").write_text(json.dumps(to_dict(graph)), encoding="utf-8")
    with open(run_dir / "frames.ndjson", "w", encoding="utf-8", newline="\n") as fh:
        for f in frames:
            fh.write(json.dumps(to_dict(f), allow_nan=False) + "\n")
    (run_dir / "topk.json").write_text(json.dumps(_topk(graph, rng, steps)), encoding="utf-8")
    (run_dir / "roles.json").write_text(json.dumps(_roles(graph), indent=2), encoding="utf-8")
    return run_dir
