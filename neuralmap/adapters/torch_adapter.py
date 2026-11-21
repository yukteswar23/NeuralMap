"""Torch adapter: graph tracing of an nn.Module and per-layer statistics hooks for training."""
from __future__ import annotations

import logging
import math
import threading

import torch
import torch.nn as nn

from neuralmap.adapters.torch_stats import (PendingStats, activation_stats, attention_tensors, hist_clipped,
                                           feature_maps_tensor, select_units, to_host)
from neuralmap.protocol import Edge, Graph, LayerNode, LayerStats, encode_u8_16x16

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


_SNAPSHOT_MAX_PARAMS = 50_000_000  # per layer
_SNAPSHOT_BYTES = 2 << 30  # total host memory for weight snapshots (both buffers)
_DIFF_CHUNK = 1 << 22
_SNAP_SAMPLE = 1 << 18  # per parameter: larger tensors are snapshotted on a fixed odd-stride subsample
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


class _Snapshot:
    """Host copies of a layer's weights for update_ratio: ``prev`` (taken at ``step``) and a
    ``spare`` buffer set that receives the current weights, then the two are swapped.
    ``ready`` is clear while an update job still owns the buffers."""
    __slots__ = ("step", "prev", "spare", "ready", "scale")

    def __init__(self):
        self.step: int | None = None
        self.prev: list[torch.Tensor] | None = None
        self.spare: list[torch.Tensor] | None = None
        self.ready = threading.Event()
        self.ready.set()
        self.scale: list[float] = []  # numel / sampled elements, per parameter


class UpdateJob:
    """Finishes update_ratio for one collect(): waits for the snapshot copies, computes
    ||W - W_prev|| on the host and fills ``LayerStats.update_ratio``. Safe to call off the
    training thread (torch CPU kernels release the GIL); idempotent."""

    def __init__(self, items, events):
        self._items = items  # (LayerStats, _Snapshot, step, had_backward)
        self._events = events
        self._done = False

    def __call__(self) -> None:
        if self._done:
            return
        self._done = True
        try:
            for ev in self._events:
                ev.synchronize()
        except Exception:
            log.warning("neuralmap: waiting for weight snapshots failed", exc_info=True)
        for st, snap, now, backward in self._items:
            try:
                d_sq, prev = _finish_snapshot(snap, now, backward)
                if d_sq is not None and prev is not None and st.weight_norm:
                    st.update_ratio = math.sqrt(d_sq) / (st.weight_norm * max(1, now - prev))
            except Exception:
                log.warning("neuralmap: update ratio failed", exc_info=True)
            finally:
                snap.ready.set()


def _finish_snapshot(snap: _Snapshot, now: int, want_diff: bool) -> tuple[float | None, int | None]:
    """(||W - W_prev||^2 computed on the host in chunks, previous snapshot step); swaps buffers."""
    d_sq, prev_step = None, snap.step
    cur, prev = snap.spare, snap.prev
    if want_diff and prev is not None and all(a.shape == b.shape for a, b in zip(cur, prev)):
        acc = 0.0
        with torch.no_grad():
            for a, b, scale in zip(cur, prev, snap.scale):
                a, b = a.reshape(-1), b.reshape(-1)
                for i in range(0, a.numel(), _DIFF_CHUNK):
                    d = a[i:i + _DIFF_CHUNK].float() - b[i:i + _DIFF_CHUNK].float()
                    acc += scale * float(torch.dot(d, d))
        d_sq = acc
    snap.prev, snap.spare, snap.step = cur, prev, now
    return d_sq, prev_step


def _snap_view(p: torch.Tensor) -> torch.Tensor:
    """Flat weights, or a fixed odd-stride subsample of at most _SNAP_SAMPLE elements (a view, so
    no full-size temporary; an odd stride avoids aligning with row lengths)."""
    flat = p.detach().reshape(-1)
    n = flat.numel()
    if n <= _SNAP_SAMPLE:
        return flat
    stride = -(-n // _SNAP_SAMPLE) | 1
    return flat[::stride]


def _grad_values(g: torch.Tensor) -> torch.Tensor:
    return g.coalesce().values() if g.is_sparse else g


class TorchAdapter:
    """Hooks a model for a whole training run.

    The first forward pass is traced into ``graph``. While ``active`` is True, forward hooks
    compute activation statistics (left on the device until collect()) and parameter hooks note
    that a backward pass happened; otherwise every hook returns on its first line.
    ``collect()`` reads gradients from ``p.grad`` (already accumulated, unscaled by GradScaler and
    all-reduced when called after the optimizer step), moves everything to the host in one
    transfer per device and drains the pending buffers.
    """

    def __init__(self, model, max_units: int = 128, snapshot_bytes: int = _SNAPSHOT_BYTES):
        self.model = model
        self.max_units = max_units
        self.graph: Graph | None = None
        self.graph_version = 0  # bumped whenever node meta changes after the graph was built
        self.active = True
        self._tracer = GraphTracer(model, max_units)
        self._tracer.attach()
        self.modules = self._tracer.modules
        self._handles: list = []
        self._lock = threading.Lock()  # grad hooks may run on autograd worker threads
        self._info: dict[str, tuple[str, list[int], str | None]] = {}  # kind, sampled, saturating
        self._edges: dict[str, list[float]] = {}  # histogram edges, fixed after first frame
        self._pending: dict[str, PendingStats] = {}
        self._per_sample: dict[str, torch.Tensor] = {}
        self._live_heat: dict[str, torch.Tensor] = {}
        self._last_live_heat: dict[str, str] = {}
        self._grad_sq: dict[str, torch.Tensor] = {}  # hook sums; a key = backward ran while active
        self._failed: set[str] = set()
        self._snap: dict[str, _Snapshot] = {}
        self._no_snap: set[str] = set()  # layers over the snapshot limits
        self._snapshot_bytes = snapshot_bytes
        self._snap_used = 0
        self._job: UpdateJob | None = None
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
            if n.id == name and not n.meta.get("unsupported"):
                n.meta["unsupported"] = True
                self.graph_version += 1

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
                pend, edges, ps = activation_stats(act, kind, sampled, self._edges.get(name), sat)
                self._edges[name] = edges
                if kind == "conv" and act.ndim == 4:
                    pend.feature_maps = feature_maps_tensor(act, sampled)
                    heat = act.detach().float().abs().mean(dim=1, keepdim=True)
                    self._live_heat[name] = torch.nn.functional.adaptive_avg_pool2d(heat, (16, 16))[0, 0]
                elif kind == "attention":
                    w = _attn_weights(module, output)
                    if w is not None:
                        pend.attn = attention_tensors(w)
                self._pending[name] = pend
                self._per_sample[name] = ps
            except Exception:
                self._fail(name)
        return hook

    def _root_hook(self, module, args, output):
        if self.graph is not None:
            return
        try:
            if self._tracer.done():
                graph = self._tracer.build()
                self._tracer.detach()
                for n in graph.nodes:
                    if n.id in self._failed:
                        n.meta["unsupported"] = True
                self.graph = graph
        except Exception:
            log.warning("neuralmap: building the layer graph failed", exc_info=True)

    def _grad_hook(self, names):
        def hook(grad):
            if not self.active:
                return None
            try:
                sq = _grad_values(grad.detach()).float().pow(2).sum()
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
    @staticmethod
    def _norm_row(params, hook_sq) -> torch.Tensor:
        """Device tensor [||W||^2, ||p.grad||^2, hook-summed ||g||^2]; -1 marks a missing value
        (a sum of squares is never negative), so NaN/inf always mean non-finite data."""
        f32 = torch.float32
        w_sq = torch.stack([torch.linalg.vector_norm(p.detach(), dtype=f32) for p in params]).pow(2).sum()
        dev = w_sq.device
        missing = torch.full((), -1.0, device=dev)
        grads = [_grad_values(p.grad.detach()) for p in params if p.grad is not None]
        g_sq = (torch.stack([torch.linalg.vector_norm(g, dtype=f32).to(dev) for g in grads]).pow(2).sum()
                if grads else missing)
        return torch.stack([w_sq, g_sq, missing if hook_sq is None else hook_sq.to(dev)])

    def _start_snapshot(self, name: str, params, events: list) -> _Snapshot | None:
        """Start a non-blocking copy of the layer's weights (subsampled when large) into a host
        buffer (pinned for CUDA; an event marks completion, so the training thread never waits
        for it). None when over the limits or while the previous update job owns the buffers."""
        snap = self._snap.get(name)
        if snap is None:
            if name in self._no_snap:
                return None
            numel = sum(p.numel() for p in params)
            nbytes = 2 * sum(_snap_view(p).numel() * p.element_size() for p in params)
            if numel > _SNAPSHOT_MAX_PARAMS or self._snap_used + nbytes > self._snapshot_bytes:
                self._no_snap.add(name)
                return None
            self._snap_used += nbytes
            snap = self._snap[name] = _Snapshot()
        if not snap.ready.is_set():  # previous update job still running: skip this step
            return None
        views = [_snap_view(p) for p in params]
        if snap.spare is None or any(b.shape != v.shape or b.dtype != v.dtype for b, v in zip(snap.spare, views)):
            snap.spare = [torch.empty(v.shape, dtype=v.dtype, pin_memory=v.is_cuda) for v in views]
            snap.scale = [p.numel() / max(1, v.numel()) for p, v in zip(params, views)]
        cuda_devs = set()
        for b, p in zip(snap.spare, views):
            # current stream, so later kernels (the optimizer step) are ordered after the read
            b.copy_(p, non_blocking=p.is_cuda)
            if p.is_cuda:
                cuda_devs.add(p.device)
        for dev in cuda_devs:  # the update job waits on these before reading the buffers
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            events.append(ev)
        snap.ready.clear()
        return snap

    def collect(self, step: int | None = None, defer_updates: bool = False
                ) -> tuple[dict[str, LayerStats], dict[str, torch.Tensor]]:
        """Stats for layers seen this active step (grad/weight norms and update ratio filled) and
        per-sample (B, n_sampled) CPU tensors for top-k. Clears the pending buffers.

        grad_norm and update_ratio are None for layers that saw no backward pass while active.
        ``step`` (the training step) normalises update_ratio by the steps since the previous
        weight snapshot; without it, collect() calls are counted instead. With
        ``defer_updates=True`` update_ratio is left for ``take_update_job()()`` to fill later."""
        pending, per_sample = self._pending, self._per_sample
        self._pending, self._per_sample = {}, {}
        live_heat, self._live_heat = self._live_heat, {}
        self._last_live_heat = {name: encode_u8_16x16(value.detach().cpu().numpy())
                                for name, value in live_heat.items()}
        with self._lock:
            grad_sq, self._grad_sq = self._grad_sq, {}
        self._collects += 1
        now = step if step is not None else self._collects
        ids = {n.id for n in self.graph.nodes} if self.graph is not None else None
        transfer: list[torch.Tensor] = []
        plan: dict[str, dict] = {}
        events: list = []
        with torch.no_grad():
            for name, pend in pending.items():
                if ids is not None and name not in ids:
                    continue
                try:
                    entry = {"pend": pend, "at": len(transfer)}
                    tensors = pend.tensors()
                    params = self._params.get(name) or []
                    row = self._norm_row(params, grad_sq.get(name)) if params else None
                    transfer.extend(tensors)
                    if row is not None:
                        entry["row"] = len(transfer)
                        transfer.append(row)
                    if name in per_sample:
                        entry["ps"] = len(transfer)
                        transfer.append(per_sample[name])
                    plan[name] = entry
                except Exception:
                    self._fail(name)
            try:
                host = to_host(transfer)
            except Exception:
                log.warning("neuralmap: moving statistics to the host failed", exc_info=True)
                return {}, {}
        stats: dict[str, LayerStats] = {}
        per: dict[str, torch.Tensor] = {}
        jobs = []
        for name, e in plan.items():
            try:
                pend, at = e["pend"], e["at"]
                st = pend.materialise(host[at:at + len(pend.tensors())])
                if not isinstance(st, LayerStats):
                    raise TypeError(f"statistics for {name!r} are {type(st).__name__}, not LayerStats")
                backward = name in grad_sq
                if "row" in e:
                    w_sq, g_sq, h_sq = host[e["row"]].tolist()
                    st.weight_norm = math.sqrt(w_sq) if math.isfinite(w_sq) else None
                    if backward:
                        # p.grad missing, or zeroed before collect(): fall back to the hook sum. A
                        # non-finite p.grad is kept: it is the blow-up, not a reason to look elsewhere.
                        if g_sq < 0 or (g_sq == 0 and (h_sq > 0 or math.isnan(h_sq))):
                            g_sq = h_sq
                        if math.isfinite(g_sq) and g_sq >= 0:
                            st.grad_norm = math.sqrt(g_sq)
                        elif not math.isfinite(g_sq):
                            st.grad_norm, st.nonfinite = None, True
                    snap = self._start_snapshot(name, self._params[name], events)
                    if snap is not None:
                        jobs.append((st, snap, now, backward))
                if hist_clipped(st.act_hist, st.hist_edges):
                    self._edges.pop(name, None)  # re-range from the next sampled batch
                stats[name] = st
                if "ps" in e:
                    per[name] = host[e["ps"]]
            except Exception:
                self._fail(name)
        job = UpdateJob(jobs, events)
        if defer_updates:
            self._job = job
        else:
            job()
        return stats, per

    def take_live_heat(self) -> dict[str, str]:
        heat, self._last_live_heat = self._last_live_heat, {}
        return heat

    def take_update_job(self) -> UpdateJob | None:
        """The deferred update_ratio job of the last collect(defer_updates=True)."""
        job, self._job = self._job, None
        return job

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._tracer.detach()
        self._snap.clear()
        self._snap_used = 0
        self._pending.clear()
        self._per_sample.clear()
        self._live_heat.clear()
        self._last_live_heat.clear()
        with self._lock:
            self._grad_sq.clear()
