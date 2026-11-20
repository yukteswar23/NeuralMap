"""Torch adapter: graph tracing of an nn.Module by recording its first forward pass."""
from __future__ import annotations

import logging

import torch
import torch.nn as nn

from neuralmap.adapters.torch_stats import select_units
from neuralmap.protocol import Edge, Graph, LayerNode

_ACTIVATIONS = {"ReLU", "GELU", "Tanh", "Sigmoid", "SiLU", "LeakyReLU", "ELU",
                "Softmax", "Mish", "Softplus", "Hardswish"}
_SKIPPED = ("Dropout", "Identity", "Flatten", "Unflatten")
_HEAD_ATTRS = ("num_heads", "n_head", "n_heads", "heads")

log = logging.getLogger("neuralmap")


def _is_leaf(module) -> bool:
    return next(module.children(), None) is None


def classify(module) -> str | None:
    """Layer kind for a module, or None when it should not become a graph node."""
    name = type(module).__name__
    low = name.lower()
    if isinstance(module, nn.MultiheadAttention) or "attention" in low or "attn" in low:
        return "attention"
    if any(name.startswith(s) for s in _SKIPPED):
        return None
    if not _is_leaf(module):  # containers
        return None
    if isinstance(module, (nn.Linear, nn.Bilinear)) or name == "LazyLinear":
        return "linear"
    if isinstance(module, nn.modules.conv._ConvNd):
        return "conv"
    if isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
        return "embedding"
    if "Norm" in name:
        return "norm"
    if name in _ACTIVATIONS:
        return "activation"
    if "Pool" in name:
        return "pool"
    return "other" if next(module.parameters(), None) is not None else None


def candidate_modules(model) -> dict[str, nn.Module]:
    """Traceable leaf modules by qualified name; attention modules count as leaves."""
    out: dict[str, nn.Module] = {}
    attention_prefixes: list[str] = []
    for name, mod in model.named_modules():
        if any(name.startswith(p) for p in attention_prefixes):
            continue
        kind = classify(mod)
        if kind is None:
            continue
        if kind == "attention":
            attention_prefixes.append(name + "." if name else "")
        out[name] = mod
    return out


def _heads(module) -> int:
    for attr in _HEAD_ATTRS:
        v = getattr(module, attr, None)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    return 1


def n_units_for(module, kind, out_shape) -> int:
    if kind == "linear" and hasattr(module, "out_features"):
        return int(module.out_features)
    if kind == "conv" and hasattr(module, "out_channels"):
        return int(module.out_channels)
    if kind == "embedding" and hasattr(module, "embedding_dim"):
        return int(module.embedding_dim)
    if kind == "attention":
        return _heads(module)
    if not out_shape:
        return 1
    return int(out_shape[1] if len(out_shape) == 4 else out_shape[-1])


def saturating_for(module) -> str | None:
    if isinstance(module, nn.Tanh):
        return "tanh"
    if isinstance(module, nn.Sigmoid):
        return "sigmoid"
    return None


def _label(module, kind, n_heads=None) -> str:
    name = type(module).__name__
    if kind == "linear" and hasattr(module, "in_features") and hasattr(module, "out_features"):
        return f"{name} {module.in_features}→{module.out_features}"
    if kind == "conv" and hasattr(module, "in_channels"):
        k = module.kernel_size
        k = k[0] if isinstance(k, (tuple, list)) else k
        return f"{name} {module.in_channels}→{module.out_channels} k{k}"
    if kind == "attention":
        return f"Attention ×{n_heads}h"
    return name


def _tensors(obj, depth=0):
    """Tensors found in obj (tensor, or nested list/tuple/dict), in order."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif depth < 3 and isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _tensors(o, depth + 1)
    elif depth < 3 and isinstance(obj, dict):
        for o in obj.values():
            yield from _tensors(o, depth + 1)


class GraphTracer:
    """Records the first forward pass of a model as a protocol Graph.

    Node depth is the call-order index; any edge spanning more than one depth step
    (non-adjacent in call order) is marked as a "skip" edge.
    """

    def __init__(self, model, max_units: int = 128):
        self.model = model
        self.max_units = max_units
        self.modules = candidate_modules(model)
        self._handles: list = []
        self._done = False
        self._seen: set[str] = set()
        self._order: list[str] = []
        self._rec: dict[str, dict] = {}
        self._producer: dict[int, str] = {}
        self._keep: list = []  # strong refs so tensor ids are not reused during tracing
        self._edges: list[tuple[str, str]] = []

    def attach(self) -> None:
        self.detach()
        self._done = False
        self._seen.clear(); self._order.clear(); self._rec.clear()
        self._producer.clear(); self._keep.clear(); self._edges.clear()
        for name, mod in self.modules.items():
            self._handles.append(mod.register_forward_hook(self._hook(name), with_kwargs=True))
        self._handles.append(self.model.register_forward_hook(self._root_hook))

    def _hook(self, name):
        def hook(module, args, kwargs, output):
            if self._done or name in self._seen:
                return
            self._seen.add(name)
            rec = {"kind": "other", "in_shape": None, "out_shape": None, "unsupported": False}
            self._rec[name] = rec
            prev = self._order[-1] if self._order else None
            self._order.append(name)
            try:
                rec["kind"] = classify(module)
                ins = list(_tensors(args)) + list(_tensors(kwargs))
                outs = list(_tensors(output))
                rec["in_shape"] = list(ins[0].shape) if ins else None
                rec["out_shape"] = list(outs[0].shape) if outs else None
                matched = []
                for t in ins:
                    src = self._producer.get(id(t))
                    if src is not None and src != name and src not in matched:
                        matched.append(src)
                if not matched and prev is not None:
                    matched = [prev]
                self._edges.extend((s, name) for s in matched)
                for t in outs:
                    self._keep.append(t)
                    self._producer[id(t)] = name
            except Exception:
                rec["unsupported"] = True
                log.warning("neuralmap: tracing failed for layer %r", name, exc_info=True)
        return hook

    def _root_hook(self, module, args, output):
        self._done = True
        self._keep.clear()
        self._producer.clear()

    def done(self) -> bool:
        """True once the root module's __call__ has returned (not just its forward body)."""
        return self._done

    def build(self) -> Graph:
        depth = {name: i for i, name in enumerate(self._order)}
        nodes = []
        for name in self._order:
            mod, rec = self.modules[name], self._rec[name]
            kind = rec["kind"]
            n_units = n_units_for(mod, kind, rec["out_shape"])
            meta = {"class": type(mod).__name__}
            if rec["unsupported"]:
                meta["unsupported"] = True
            sat = saturating_for(mod)
            if sat is not None:
                meta["saturating"] = sat
            n_heads = None
            if kind == "attention":
                n_heads = meta["n_heads"] = _heads(mod)
            nodes.append(LayerNode(
                id=name, kind=kind, label=_label(mod, kind, n_heads),
                in_shape=rec["in_shape"], out_shape=rec["out_shape"],
                params=sum(p.numel() for p in mod.parameters()),
                n_units=n_units, sampled_units=select_units(n_units, self.max_units),
                depth=depth[name], meta=meta))
        edges, seen = [], set()
        for s, d in self._edges:
            if (s, d) in seen:
                continue
            seen.add((s, d))
            edges.append(Edge(s, d, "skip" if depth[d] - depth[s] > 1 else "data"))
        return Graph(model_name=type(self.model).__name__, framework="torch",
                     param_count=sum(p.numel() for p in self.model.parameters()),
                     nodes=nodes, edges=edges)

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._keep.clear()
