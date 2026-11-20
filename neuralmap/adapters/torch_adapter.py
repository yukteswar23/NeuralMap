"""Torch adapter: graph tracing of an nn.Module and per-layer statistics hooks for training."""
from __future__ import annotations

import logging
import math
import threading

import torch
import torch.nn as nn

from neuralmap.adapters.torch_stats import activation_stats, attention_summary, feature_maps, select_units
from neuralmap.protocol import Edge, Graph, LayerNode, LayerStats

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


_SNAPSHOT_MAX_PARAMS = 50_000_000
_ATTN_ATTRS = ("last_attn", "attn_weights")


def _attn_weights(module, output):
    """Attention probabilities of a call: output[1] when a 3/4-d tensor, else a cached attribute."""
    if isinstance(output, (tuple, list)) and len(output) > 1:
        w = output[1]
        if isinstance(w, torch.Tensor) and w.ndim in (3, 4):
            return w
    for attr in _ATTN_ATTRS:
        w = getattr(module, attr, None)
        if isinstance(w, torch.Tensor) and w.ndim in (3, 4):
            return w
    return None


class TorchAdapter:
    """Hooks a model for a whole training run.

    The first forward pass is traced into ``graph``. While ``active`` is True, forward hooks
    compute activation statistics and parameter hooks accumulate squared gradient norms;
    otherwise every hook returns on its first line. ``collect()`` drains the pending buffers.
    """

    def __init__(self, model, max_units: int = 128):
        self.model = model
        self.max_units = max_units
        self.graph: Graph | None = None
        self.active = True
        self._tracer = GraphTracer(model, max_units)
        self._tracer.attach()
        self.modules = self._tracer.modules
        self._handles: list = []
        self._lock = threading.Lock()  # grad hooks may run on autograd worker threads
        self._info: dict[str, tuple[str, list[int], str | None]] = {}  # kind, sampled, saturating
        self._edges: dict[str, list[float]] = {}  # histogram edges, fixed after first frame
        self._pending: dict[str, LayerStats] = {}
        self._per_sample: dict[str, torch.Tensor] = {}
        self._grad_sq: dict[str, torch.Tensor] = {}
        self._failed: set[str] = set()
        self._snap: dict[str, tuple[int, list[torch.Tensor]]] = {}  # name -> (step, weights)
        self._collects = 0
        self._params = {name: list(mod.parameters()) for name, mod in self.modules.items()}
        for name, mod in self.modules.items():
            self._handles.append(mod.register_forward_hook(self._stat_hook(name), with_kwargs=True))
        self._handles.append(model.register_forward_hook(self._root_hook))
        owners: dict[int, tuple[nn.Parameter, list[str]]] = {}  # a shared param counts for each owner
        for name, ps in self._params.items():
            for p in ps:
                owners.setdefault(id(p), (p, []))[1].append(name)
        for p, names in owners.values():
            if not p.requires_grad:
                continue
            try:
                self._handles.append(p.register_hook(self._grad_hook(tuple(names))))
            except Exception:
                log.warning("neuralmap: cannot hook gradients of a parameter of %s", names, exc_info=True)

    # ---- hooks ---------------------------------------------------------------------------
    def _fail(self, name: str) -> None:
        if name in self._failed:
            return
        self._failed.add(name)
        log.warning("neuralmap: statistics failed for layer %r; marking it unsupported",
                    name, exc_info=True)
        self._mark_unsupported(name)

    def _mark_unsupported(self, name: str) -> None:
        for n in self.graph.nodes if self.graph is not None else ():
            if n.id == name:
                n.meta["unsupported"] = True

    def _layer_info(self, name, module, act):
        info = self._info.get(name)
        if info is None:
            kind = classify(module) or "other"
            n_units = n_units_for(module, kind, list(act.shape))
            info = self._info[name] = (kind, select_units(n_units, self.max_units), saturating_for(module))
        return info

    def _stat_hook(self, name):
        def hook(module, args, kwargs, output):
            if not self.active or name in self._failed or name in self._pending:
                return
            try:
                act = next(_tensors(output), None)
                if act is None:
                    return
                kind, sampled, sat = self._layer_info(name, module, act)
                st, edges, ps = activation_stats(act, kind, sampled, self._edges.get(name), sat)
                self._edges[name] = edges
                if kind == "conv" and act.ndim == 4:
                    st.feature_maps = feature_maps(act, sampled)
                elif kind == "attention":
                    w = _attn_weights(module, output)
                    if w is not None:
                        st.attn = attention_summary(w)
                self._pending[name] = st
                self._per_sample[name] = ps
            except Exception:
                self._fail(name)
        return hook

    def _root_hook(self, module, args, output):
        if self.graph is not None:
            return
        try:
            if self._tracer.done():
                self.graph = self._tracer.build()
                self._tracer.detach()
                for name in self._failed:
                    self._mark_unsupported(name)
        except Exception:
            log.warning("neuralmap: building the layer graph failed", exc_info=True)

    def _grad_hook(self, names):
        def hook(grad):
            if not self.active:
                return None
            try:
                sq = grad.detach().float().pow(2).sum()
                with self._lock:
                    for n in names:
                        prev = self._grad_sq.get(n)
                        self._grad_sq[n] = sq if prev is None else prev + sq
            except Exception:
                for n in names:
                    self._fail(n)
            return None
        return hook

    # ---- collection ----------------------------------------------------------------------
    def _norm_row(self, name: str, grad_sq: dict, now: int):
        """Device tensor [w_sq, g_sq, d_sq] (NaN when missing) and the previous snapshot step.
        Refreshes the weight snapshot used for update_ratio (buffers reused in place)."""
        params = self._params.get(name)
        if not params:
            return None, None
        f32 = torch.float32
        w_sq = torch.stack([torch.linalg.vector_norm(p.detach(), dtype=f32) for p in params]).pow(2).sum()
        dev = w_sq.device
        nan = torch.full((), float("nan"), device=dev)
        snap = self._snap.get(name)
        d_sq = nan
        if snap is not None and any(q.shape != p.shape or q.device != p.device for p, q in zip(params, snap[1])):
            snap = None  # model moved/reshaped since the snapshot: start over
        if snap is not None:
            d_sq = torch.stack([torch.linalg.vector_norm(p.detach() - q, dtype=f32).to(dev)
                                for p, q in zip(params, snap[1])]).pow(2).sum()
            for p, q in zip(params, snap[1]):
                q.copy_(p.detach())
            self._snap[name] = (now, snap[1])
        elif sum(p.numel() for p in params) <= _SNAPSHOT_MAX_PARAMS:
            self._snap[name] = (now, [p.detach().clone() for p in params])
        g = grad_sq.get(name)
        row = torch.stack([w_sq, nan if g is None else g.to(dev), d_sq])
        return row, (snap[0] if snap is not None else None)

    @staticmethod
    def _to_cpu(tensors: dict[str, torch.Tensor], concat_dim: int) -> dict[str, torch.Tensor]:
        """Move many small tensors to CPU with one transfer (one sync) per device/shape group."""
        groups: dict[tuple, list[str]] = {}
        for name, t in tensors.items():
            key = (t.device, t.ndim, tuple(s for i, s in enumerate(t.shape) if i != concat_dim))
            groups.setdefault(key, []).append(name)
        out = {}
        for names in groups.values():
            parts = [tensors[n].float() for n in names]
            joined = torch.cat(parts, dim=concat_dim).cpu()
            sizes = [t.shape[concat_dim] for t in parts]
            out.update(zip(names, torch.split(joined, sizes, dim=concat_dim)))
        return out

    def collect(self, step: int | None = None) -> tuple[dict[str, LayerStats], dict[str, torch.Tensor]]:
        """Stats for layers seen this active step (grad/weight norms and update ratio filled) and
        per-sample (B, n_sampled) CPU tensors for top-k. Clears the pending buffers.

        ``step`` (the training step) normalises update_ratio by the steps since the previous
        weight snapshot; without it, collect() calls are counted instead."""
        pending, per_sample = self._pending, self._per_sample
        self._pending, self._per_sample = {}, {}
        with self._lock:
            grad_sq, self._grad_sq = self._grad_sq, {}
        self._collects += 1
        now = step if step is not None else self._collects
        ids = {n.id for n in self.graph.nodes} if self.graph is not None else None
        stats: dict[str, LayerStats] = {}
        rows: dict[str, torch.Tensor] = {}
        snap_steps: dict[str, int | None] = {}
        with torch.no_grad():
            for name, st in pending.items():
                if ids is not None and name not in ids:
                    continue
                try:
                    row, snap_steps[name] = self._norm_row(name, grad_sq, now)
                    if row is not None:
                        rows[name] = row[None]
                    stats[name] = st
                except Exception:
                    self._fail(name)
            try:
                values = {k: v[0].tolist() for k, v in self._to_cpu(rows, 0).items()}
                per = self._to_cpu({k: per_sample[k] for k in stats if k in per_sample}, 1)
            except Exception:
                log.warning("neuralmap: moving statistics to the host failed", exc_info=True)
                return {}, {}
        for name, (w_sq, g_sq, d_sq) in values.items():
            st = stats[name]
            st.weight_norm = math.sqrt(w_sq) if math.isfinite(w_sq) else None
            st.grad_norm = math.sqrt(g_sq) if math.isfinite(g_sq) else None
            prev = snap_steps.get(name)
            if prev is not None and math.isfinite(d_sq) and st.weight_norm:
                st.update_ratio = math.sqrt(d_sq) / (st.weight_norm * max(1, now - prev))
        return stats, per

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._tracer.detach()
        self._snap.clear()
        self._pending.clear()
        self._per_sample.clear()
        with self._lock:
            self._grad_sq.clear()
