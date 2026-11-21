"""Probe-conditioned neuron censuses for PyTorch models.

The census pass is deliberately isolated from the training pass: it runs under eval/no-grad,
restores every module's individual training flag, and never changes parameters, buffers, or grads.
"""
from __future__ import annotations

import hashlib
import json
import math
import base64
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..census.edges import edge_scores_conv, edge_scores_linear
from ..census.layout import run_layout
from ..census.schema import (CensusMeta, FLAG_CONSTANT, FLAG_GRAD_STALE, FLAG_NO_SUPPORT,
                             FLAG_SILENT, METRIC_COLS)
from ..census.support import Support, box_for, linear_after_flatten_support, module_support, propagate
from ..protocol import png_bytes

PAD = np.uint32(0xFFFFFFFF)


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _tensors(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from _tensors(child)


def _batch_tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [v for child in value for v in _batch_tensors(child)]
    raise TypeError("probe inputs must be tensors or nested tuples/lists of tensors")


def _probe_hash(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(f"{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


class ProbeSet:
    """A fixed set of inputs used to measure the model independently of training batches."""

    def __init__(self, tensors, kind="explicit", sample_ids=None, size=None):
        self.tensors = tuple(t.detach().cpu().contiguous() for t in _batch_tensors(tensors))
        if not self.tensors:
            raise ValueError("probe must contain at least one tensor")
        self.kind = kind
        self.size = min((int(t.shape[0]) if t.ndim else 1) for t in self.tensors)
        if size is not None:
            self.size = min(self.size, int(size))
            self.tensors = tuple(t[:self.size].contiguous() if t.ndim else t for t in self.tensors)
        self.sample_ids = list(sample_ids or [[0, i] for i in range(self.size)])
        self.hash = _probe_hash(self.tensors)

    @classmethod
    def from_inputs(cls, tensors: list, size=256) -> "ProbeSet":
        return cls(tensors, kind="explicit", size=size)

    @classmethod
    def from_probe(cls, source, size=256) -> "ProbeSet":
        if isinstance(source, torch.utils.data.DataLoader) or (
                hasattr(source, "__iter__") and not isinstance(source, (torch.Tensor, tuple, list))):
            gathered = None
            n = 0
            for batch in source:
                xs = batch[0] if isinstance(batch, (tuple, list)) else batch
                ts = _batch_tensors(xs)
                take = min(size - n, min(t.shape[0] for t in ts))
                if gathered is None:
                    gathered = [[] for _ in ts]
                for dst, t in zip(gathered, ts):
                    dst.append(t[:take])
                n += take
                if n >= size:
                    break
            if not gathered:
                raise ValueError("probe iterable is empty")
            tensors = [torch.cat(parts, dim=0) for parts in gathered]
            return cls(tensors, kind="explicit", size=size)
        return cls(source, kind="explicit", size=size)

    @classmethod
    def training(cls, size=256):
        obj = cls.__new__(cls)
        obj.tensors = ()
        obj.kind = "training"
        obj.size = 0
        obj._target_size = int(size)
        obj.sample_ids = []
        obj.hash = _probe_hash(())
        obj._parts = None
        return obj

    def add_training_batch(self, tensors, step: int):
        if self.kind != "training" or self.size >= self.target_size:
            return
        batch = _batch_tensors(tensors)
        count = min(self.target_size - self.size, min(int(t.shape[0]) for t in batch))
        if self._parts is None:
            self._parts = [[] for _ in batch]
        if len(batch) != len(self._parts):
            return
        for dst, t in zip(self._parts, batch):
            dst.append(t[:count].detach().cpu().contiguous())
        self.sample_ids.extend([[int(step), i] for i in range(count)])
        self.size += count
        if self.size:
            self.tensors = tuple(torch.cat(parts, dim=0) for parts in self._parts)
            self.hash = _probe_hash(self.tensors)

    @property
    def target_size(self):
        return getattr(self, "_target_size", self.size)

    def save(self, run_dir: Path, decode=None):
        root = Path(run_dir) / "probe"
        root.mkdir(parents=True, exist_ok=True)
        if self.tensors:
            torch.save(list(self.tensors), root / "tensors.pt")
        meta = {"kind": self.kind, "size": self.size, "hash": self.hash,
                "sample_ids": self.sample_ids}
        first = self.tensors[0] if self.tensors else None
        if first is not None and first.ndim == 4:
            images = first[:min(self.size, 256)].float().cpu().numpy()
            n, c, h, w = images.shape
            cols = max(1, math.ceil(math.sqrt(n)))
            rows = math.ceil(n / cols)
            sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
            for i, image in enumerate(images):
                rgb = image.transpose(1, 2, 0)
                if c == 1:
                    rgb = np.repeat(rgb, 3, axis=2)
                else:
                    rgb = rgb[..., :3]
                lo, hi = float(np.nanmin(rgb)), float(np.nanmax(rgb))
                rgb = np.zeros_like(rgb) if hi <= lo else (rgb - lo) / (hi - lo)
                y, x = divmod(i, cols)
                sheet[y*h:(y+1)*h, x*w:(x+1)*w] = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            (root / "sheet.png").write_bytes(png_bytes(sheet))
            meta.update(input_kind="image", sheet={"tile_h": h, "tile_w": w, "cols": cols,
                                                     "rows": rows, "count": n})
        elif first is not None and not first.is_floating_point():
            samples = first[:min(self.size, 256)].cpu().tolist()
            if decode is not None:
                samples = [decode(torch.as_tensor(item)) for item in samples]
            (root / "text.json").write_text(json.dumps({"samples": samples}), encoding="utf-8")
            meta["input_kind"] = "text"
        (root / "meta.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")


def _as_graph(graph):
    if hasattr(graph, "nodes"):
        return {"nodes": [vars(n) for n in graph.nodes],
                "edges": [vars(e) for e in graph.edges]}
    return graph


def _out_tensor(output):
    tensors = list(_tensors(output))
    return tensors[0] if tensors else None


def _unit_matrix(tensor, kind, batch):
    x = tensor.detach().float()
    if x.ndim == 0 or x.shape[0] != batch:
        return None, None
    if kind in ("conv", "pool") and x.ndim >= 3:
        # (B,C,spatial...) -> per-probe mean response and per-probe max for rankings.
        z = x.reshape(batch, x.shape[1], -1)
        return z.mean(-1).cpu().numpy(), z.amax(-1).cpu().numpy(), z.abs().mean((0, 2)).cpu().numpy()
    if x.ndim == 1:
        x = x[:, None]
    z = x.reshape(batch, -1, x.shape[-1])
    return z.mean(1).cpu().numpy(), z.amax(1).cpu().numpy(), z.abs().mean((0, 1)).cpu().numpy()


class CensusRunner:
    """Measure all traceable neurons on a probe set and produce storage-ready arrays."""

    def __init__(self, model, graph_fn, probe: ProbeSet, layout="landmark", seed=0, decode=None,
                 loss_fn=None, probe_targets=None):
        self.model, self.graph_fn, self.probe = model, graph_fn, probe
        self.layout, self.seed, self.decode = layout, seed, decode
        self.loss_fn, self.probe_targets = loss_fn, probe_targets

    def _forward_capture(self, inputs, zero=None, grad=False):
        from .torch_adapter import candidate_modules
        graph = _as_graph(self.graph_fn())
        modules = candidate_modules(self.model)
        captures = {}
        handles = []

        def replace(value, module, index):
            if isinstance(value, torch.Tensor):
                axis = 1 if value.ndim >= 4 else value.ndim - 1
                if index < 0 or index >= value.shape[axis]:
                    raise ValueError("neuron index is outside the layer output")
                copy = value.clone()
                copy.select(axis, index).zero_()
                return copy
            if isinstance(value, tuple):
                values = list(value)
                for i, item in enumerate(values):
                    if isinstance(item, torch.Tensor):
                        values[i] = replace(item, module, index)
                        break
                return type(value)(values)
            if isinstance(value, list):
                values = list(value)
                for i, item in enumerate(values):
                    if isinstance(item, torch.Tensor):
                        values[i] = replace(item, module, index)
                        break
                return values
            return value

        for node in graph["nodes"]:
            name = node["id"]
            module = modules.get(name)
            if module is None:
                continue
            def hook(mod, args, output, key=name, layer=module):
                value = _out_tensor(output)
                if key == (zero[0] if zero else None):
                    output = replace(output, mod, zero[1])
                    value = _out_tensor(output)
                captures[key] = value
                return output
            handles.append(module.register_forward_hook(hook))
        flags = {module: module.training for module in self.model.modules()}
        try:
            self.model.eval()
            with (torch.enable_grad() if grad else torch.no_grad()):
                output = self.model(*inputs)
        finally:
            for handle in handles:
                handle.remove()
            for module, training in flags.items():
                module.training = training
        return output, captures

    def ablate(self, neuron_id: str):
        graph = _as_graph(self.graph_fn())
        if not isinstance(neuron_id, str) or ":" not in neuron_id:
            raise ValueError("neuron must be layer_id:index")
        layer_id, raw_index = neuron_id.rsplit(":", 1)
        try:
            index = int(raw_index)
        except ValueError as exc:
            raise ValueError("neuron index must be an integer") from exc
        node = next((n for n in graph["nodes"] if n["id"] == layer_id), None)
        if node is None or index < 0 or index >= int(node.get("n_units", 0)):
            raise ValueError(f"unknown neuron {neuron_id!r}")
        device = next(self.model.parameters(), torch.empty(0)).device
        inputs = tuple(t.to(device) for t in self.probe.tensors)
        baseline_out, baseline = self._forward_capture(inputs)
        changed_out, changed = self._forward_capture(inputs, zero=(layer_id, index))
        downstream = set()
        children = {}
        for edge in graph.get("edges", []):
            children.setdefault(edge["src"], []).append(edge["dst"])
        todo = list(children.get(layer_id, []))
        while todo:
            name = todo.pop()
            if name in downstream:
                continue
            downstream.add(name)
            todo.extend(children.get(name, []))
        effects = []
        for child in graph["nodes"]:
            name = child["id"]
            if name not in downstream or baseline.get(name) is None or changed.get(name) is None:
                continue
            a, b = baseline[name].detach().float(), changed[name].detach().float()
            if a.shape != b.shape:
                continue
            if child.get("kind") == "conv" or (a.ndim >= 4 and a.shape[1] == child.get("n_units")):
                delta = (a - b).abs().mean(dim=(0, *range(2, a.ndim)))
            else:
                delta = (a - b).abs().reshape(a.shape[0], -1, a.shape[-1]).mean((0, 1))
            values = delta.cpu().numpy()
            rows = np.argsort(-values, kind="stable")[:20]
            effects.append({"layer": name, "neurons": [{"index": int(i), "mean_abs_delta": float(values[i])}
                                                          for i in rows]})
        delta_loss = None
        if self.loss_fn is not None and self.probe_targets is not None:
            targets = self.probe_targets.to(device) if isinstance(self.probe_targets, torch.Tensor) else self.probe_targets
            with torch.no_grad():
                before = self.loss_fn(baseline_out, targets)
                after = self.loss_fn(changed_out, targets)
            delta_loss = float((after - before).detach().float().mean().cpu())
        return {"neuron": neuron_id, "downstream": effects, "delta_loss": delta_loss,
                "provenance": {"probe_hash": self.probe.hash, "probe_kind": self.probe.kind}}

    def erf(self, neuron_id: str):
        graph = _as_graph(self.graph_fn())
        if not isinstance(neuron_id, str) or ":" not in neuron_id:
            raise ValueError("neuron must be layer_id:index")
        layer_id, raw_index = neuron_id.rsplit(":", 1)
        try:
            unit = int(raw_index)
        except ValueError as exc:
            raise ValueError("neuron index must be an integer") from exc
        node = next((n for n in graph["nodes"] if n["id"] == layer_id), None)
        if node is None or unit < 0 or unit >= int(node.get("n_units", 0)):
            raise ValueError(f"unknown neuron {neuron_id!r}")
        if not self.probe.tensors or self.probe.tensors[0].ndim != 4:
            raise ValueError("effective receptive field requires image probe inputs")
        device = next(self.model.parameters(), torch.empty(0)).device
        inputs = [t.to(device) for t in self.probe.tensors]
        x = inputs[0].detach().clone().requires_grad_(True)
        inputs[0] = x
        _, captures = self._forward_capture(tuple(inputs), grad=True)
        activation = captures.get(layer_id)
        if activation is None:
            raise ValueError(f"layer {layer_id!r} was not observed")
        if node.get("kind") == "conv" or activation.ndim >= 4:
            per_sample = activation[:, unit].reshape(len(x), -1).mean(dim=1)
        else:
            per_sample = activation[..., unit].reshape(len(x), -1).mean(dim=1)
        sample_ids = torch.argsort(per_sample.detach(), descending=True, stable=True)[:3]
        maps = []
        import torch.nn.functional as F
        for sample_id in sample_ids:
            grad_x = torch.autograd.grad(per_sample[int(sample_id)], x,
                                         retain_graph=True, allow_unused=False)[0][int(sample_id)]
            heat = grad_x.abs().mean(dim=0, keepdim=True)[None]
            heat = F.interpolate(heat, size=(32, 32), mode="bilinear", align_corners=False)[0, 0]
            heat = heat.detach().cpu().numpy()
            peak = float(np.max(heat, initial=0.0))
            norm = heat / peak if peak > 0 else np.zeros_like(heat)
            encoded = base64.b64encode(np.rint(np.clip(norm, 0, 1) * 255).astype(np.uint8).tobytes()).decode("ascii")
            maps.append({"sample": int(sample_id), "map_b64": encoded})
        return {"neuron": neuron_id, "maps": maps,
                "provenance": {"probe_hash": self.probe.hash, "probe_kind": self.probe.kind}}

    def run(self, step: int, prev: dict | None = None):
        from .torch_adapter import candidate_modules, classify
        t0 = time.perf_counter()
        graph = _as_graph(self.graph_fn())
        nodes = graph["nodes"]
        modules = candidate_modules(self.model)
        captures = {node["id"]: [] for node in nodes}
        handles = []
        for node in nodes:
            module = modules.get(node["id"])
            if module is not None:
                handles.append(module.register_forward_hook(
                    lambda mod, args, out, key=node["id"]: captures[key].append((_out_tensor(out), args))))
        flags_before = {m: m.training for m in self.model.modules()}
        buffers_before = {n: b.detach().clone() for n, b in self.model.named_buffers()}
        grads_before = {n: p.grad.detach().clone() if p.grad is not None else None
                        for n, p in self.model.named_parameters()}
        try:
            self.model.eval()
            with torch.no_grad():
                device = next(self.model.parameters(), torch.empty(0)).device
                probe_inputs = tuple(t.to(device) for t in self.probe.tensors)
                self.model(*probe_inputs)
        finally:
            for handle in handles:
                handle.remove()
            for module, training in flags_before.items():
                module.training = training
        forward_s = time.perf_counter() - t0
        # Guard the contract in debug/test use too; none of these snapshots are written back.
        if any(not torch.equal(b, dict(self.model.named_buffers())[n]) for n, b in buffers_before.items()):
            raise RuntimeError("census changed a model buffer")
        if any((grads_before[n] is None) != (p.grad is None) or
               (p.grad is not None and not torch.equal(grads_before[n], p.grad))
               for n, p in self.model.named_parameters()):
            raise RuntimeError("census changed a parameter gradient")

        input_tensor = self.probe.tensors[0]
        batch = int(input_tensor.shape[0])
        n_by = {}
        support_by = {}
        coverage = []
        modules_by = modules
        graph_for_support = graph
        in_shapes = {n["id"]: n.get("in_shape") for n in nodes}
        out_shapes = {n["id"]: n.get("out_shape") for n in nodes}
        for node in nodes:
            name, kind, mod = node["id"], node.get("kind", "other"), modules_by.get(node["id"])
            out, args = captures[name][-1] if captures[name] else (None, ())
            reason = None
            if mod is None or out is None:
                reason = "not observed in probe"
            elif type(mod).__name__ in {"GRU", "LSTM", "RNN", "RNNBase"}:
                reason = "recurrent module output is not supported"
            elif bool(getattr(mod, "transposed", False)):
                reason = "transposed convolution is not supported"
            elif out.ndim == 0 or out.shape[0] != batch:
                reason = "output has no matching batch axis"
            elif isinstance(mod, nn.Embedding) and args and isinstance(args[0], torch.Tensor) \
                    and args[0].ndim < input_tensor.ndim:
                reason = "embedding input has no matching batch axis"
            n_by[name] = 0 if reason else int(node.get("n_units", 0))
            coverage.append({"id": name, "censused": not bool(reason), "reason": reason})

        # Spatial support propagation follows only traced module-to-module tensors. A changed
        # shape between adjacent modules reveals a functional spatial transform we cannot model.
        raw_support = propagate(graph_for_support, modules_by, tuple(input_tensor.shape[-2:])
                                if input_tensor.ndim >= 4 else (1, 1))
        parents = {}
        for edge in graph.get("edges", []):
            parents.setdefault(edge["dst"], []).append(edge["src"])
        for node in nodes:
            name = node["id"]
            if n_by[name] == 0:
                support_by[name] = None
                continue
            sup = raw_support.get(name)
            mod = modules_by.get(name)
            parent_names = parents.get(name, [])
            parent_supports = [raw_support.get(p) for p in parent_names]
            parent_spatial = next((p for p in parent_names
                                   if out_shapes.get(p) and len(out_shapes[p]) == 4), None)
            parent_shape = out_shapes.get(parent_spatial) if parent_spatial else None
            if isinstance(mod, nn.Linear) and parent_shape is not None:
                chw = (parent_shape[1], parent_shape[2], parent_shape[3])
                sup = linear_after_flatten_support(mod.weight.detach().cpu().numpy(), chw)
                raw_support[name] = sup
            elif parent_supports and isinstance(parent_supports[0], np.ndarray) and mod is not None \
                    and type(mod).__name__ in {"ReLU", "GELU", "Tanh", "Sigmoid", "SiLU", "LeakyReLU", "Identity"}:
                sup = parent_supports[0]
                raw_support[name] = sup
            for parent in parents.get(name, []):
                a, b = out_shapes.get(parent), in_shapes.get(name)
                if a and b and len(a) >= 3 and len(b) >= 3 and tuple(a[-2:]) != tuple(b[-2:]):
                    sup = f"support unavailable: intervening functional operation changes spatial shape"
                    raw_support[name] = sup
            support_by[name] = sup

        offsets = {}
        total = 0
        layers = []
        weight_owners = {}
        for owner_name, owner_module in modules_by.items():
            w = getattr(owner_module, "weight", None)
            if w is not None:
                weight_owners.setdefault(id(w), []).append(owner_name)
        for ordinal, node in enumerate(nodes):
            name = node["id"]
            count = n_by[name]
            offsets[name] = total
            mod = modules_by.get(name)
            sup = support_by.get(name)
            entry = {"id": name, "n": count, "offset": total, "kind": node.get("kind", "other"),
                     "censused": count > 0, "reason": next((c["reason"] for c in coverage if c["id"] == name), None),
                     "box": None, "support_reason": None, "notes": []}
            if isinstance(sup, Support):
                entry["box"] = "support"
            elif isinstance(sup, np.ndarray):
                entry["box"] = "weights"
            elif isinstance(mod, nn.Embedding) and count:
                entry["box"] = "token"
            elif isinstance(sup, str):
                entry["support_reason"] = sup
            elif count:
                entry["support_reason"] = "support not available for vector inputs"
            if count and len(parents.get(name, [])) > 1:
                entry["notes"].append("support is the union of multiple input branches")
            if len(captures[name]) > 1:
                entry["notes"].append("module reused multiple times in the forward pass")
            w = getattr(mod, "weight", None)
            if w is not None and len(weight_owners.get(id(w), [])) > 1:
                entry["notes"].append("weight parameter is tied with " + ", ".join(
                    other for other in weight_owners[id(w)] if other != name))
            total += count
            layers.append(entry)

        rows = []
        response_parts = []
        metrics = np.full((total, 4), np.nan, dtype="<f2")
        flags = np.zeros((total, 1), dtype="u1")
        layer_arr = np.zeros((total, 1), dtype="<u2")
        index_arr = np.zeros((total, 1), dtype="<u4")
        top = np.zeros((total, 3), dtype="<u2")
        topv = np.zeros((total, 3), dtype="<f2")
        box_arr = np.zeros((total, 12), dtype="<u2")
        in_id = np.full((total, 3), PAD, dtype="<u4")
        in_s = np.zeros((total, 3), dtype="<f2")
        out_id = np.full((total, 3), PAD, dtype="<u4")
        out_s = np.zeros((total, 3), dtype="<f2")
        hws = tuple(input_tensor.shape[-2:]) if input_tensor.ndim >= 4 else (1, 1)
        for ordinal, node in enumerate(nodes):
            name, kind = node["id"], node.get("kind", "other")
            count, offset = n_by[name], offsets[name]
            if not count:
                continue
            mod = modules_by[name]
            tensor = captures[name][-1][0]
            sample, peak, mean_abs = _unit_matrix(tensor, kind, batch)
            if sample is None or sample.shape[1] < count:
                continue
            sample, peak = sample[:, :count], peak[:, :count]
            response_parts.append((node, sample))
            layer_arr[offset:offset+count, 0] = ordinal
            index_arr[offset:offset+count, 0] = np.arange(count, dtype=np.uint32)
            metrics[offset:offset+count, 0] = mean_abs[:count]
            metrics[offset:offset+count, 3] = 0
            silent = np.max(np.abs(sample), axis=0) <= 1e-12
            flags[offset:offset+count, 0] |= np.where(silent, FLAG_SILENT | FLAG_CONSTANT, 0).astype(np.uint8)
            row_grad = None
            weight = getattr(mod, "weight", None)
            if weight is not None and weight.grad is not None:
                grad = weight.grad.detach().float()
                if isinstance(mod, nn.Embedding):
                    # Embedding activations expose embedding dimensions as units, while
                    # weight rows are vocabulary entries. Aggregate over vocabulary.
                    row_grad = torch.linalg.vector_norm(grad, dim=0).cpu().numpy()
                else:
                    grad = grad.reshape(weight.shape[0], -1)
                    row_grad = torch.linalg.vector_norm(grad, dim=1).cpu().numpy()
                stale = bool(torch.count_nonzero(weight.grad).item() == 0)
                if stale:
                    flags[offset:offset+count, 0] |= FLAG_GRAD_STALE
            if row_grad is not None:
                ngrad = min(count, len(row_grad))
                metrics[offset:offset+ngrad, 1] = row_grad[:ngrad]
            sat = type(mod).__name__
            if sat == "Tanh":
                values = tensor.detach().float()
                unit_axis = 1 if kind == "conv" else values.ndim - 1
                dims = tuple(i for i in range(values.ndim) if i != unit_axis)
                sf = (values.abs() >= 0.95).float().mean(dim=dims).cpu().numpy()
                metrics[offset:offset+count, 2] = sf[:count]
            elif sat == "Sigmoid":
                values = tensor.detach().float()
                unit_axis = 1 if kind == "conv" else values.ndim - 1
                dims = tuple(i for i in range(values.ndim) if i != unit_axis)
                sf = ((values <= 0.05) | (values >= 0.95)).float().mean(dim=dims).cpu().numpy()
                metrics[offset:offset+count, 2] = sf[:count]
            for unit in range(count):
                order = np.lexsort((np.arange(batch), -peak[:, unit]))[:3]
                nshow = len(order)
                top[offset+unit, :nshow] = order.astype(np.uint16)
                topv[offset+unit, :nshow] = peak[order, unit].astype(np.float16)
            sup = support_by.get(name)
            if isinstance(sup, Support) and tensor.ndim >= 4:
                for unit in range(count):
                    for j, sample_id in enumerate(top[offset+unit]):
                        z = tensor[int(sample_id), unit].detach().float()
                        yy, xx = np.unravel_index(int(z.argmax().item()), tuple(z.shape))
                        box_arr[offset+unit, j*4:(j+1)*4] = box_for(sup, yy, xx, hws)
            elif isinstance(sup, np.ndarray):
                for unit in range(count):
                    b = sup[unit]
                    box_arr[offset+unit] = np.tile(b, 3)
            elif isinstance(mod, nn.Embedding) and tensor.ndim >= 3:
                for unit in range(count):
                    for j, sample_id in enumerate(top[offset+unit]):
                        seq = tensor[int(sample_id), ..., unit].detach().float().reshape(-1)
                        pos = int(seq.argmax().item())
                        box_arr[offset+unit, j*4:(j+1)*4] = (pos, 0, pos + 1, 1)
            else:
                flags[offset:offset+count, 0] |= FLAG_NO_SUPPORT

        # Weight edges are recorded only between directly connected supported module layers.
        for node in nodes:
            name, mod = node["id"], modules_by.get(node["id"])
            srcs = parents.get(name, [])
            if not isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)) or len(srcs) != 1:
                continue
            if isinstance(support_by.get(name), str) and "intervening functional" in support_by[name]:
                continue
            src = srcs[0]
            if src not in offsets or not n_by.get(src) or not n_by.get(name):
                continue
            pnode = next(n for n in nodes if n["id"] == src)
            if node.get("kind") != pnode.get("kind") and pnode.get("kind") not in ("activation", "pool"):
                continue
            w = mod.weight.detach().float().cpu().numpy()
            pmean = metrics[offsets[src]:offsets[src]+n_by[src], 0].astype(np.float32)
            if isinstance(mod, nn.Linear):
                ii, ins, oi, outs = edge_scores_linear(w, pmean)
            else:
                ii, ins, oi, outs = edge_scores_conv(w, pmean)
            dstoff, srcoff = offsets[name], offsets[src]
            width_in = min(ii.shape[0], n_by[name])
            for row in range(width_in):
                valid = ii[row] != PAD
                in_id[dstoff+row, :len(ii[row])] = np.where(valid, ii[row] + srcoff, PAD)
                in_s[dstoff+row] = ins[row]
            width_out = min(oi.shape[0], n_by[src])
            for row in range(width_out):
                valid = oi[row] != PAD
                out_id[srcoff+row] = np.where(valid, oi[row] + dstoff, PAD)
                out_s[srcoff+row] = outs[row]

        fingerprint = np.zeros((total, batch), dtype=np.float32)
        for node, sample in response_parts:
            off, count = offsets[node["id"]], n_by[node["id"]]
            fingerprint[off:off+count] = sample[:, :count].T
        ids = np.concatenate([np.full(n_by[n["id"]], i * (1 << 32), dtype=np.int64)
                              + np.arange(n_by[n["id"]], dtype=np.int64) for i, n in enumerate(nodes)])
        laid = run_layout(fingerprint, prev=prev, seed=self.seed, method=self.layout, ids=ids)
        timings = {"forward": round(forward_s, 5), "statistics": round(time.perf_counter() - t0 - forward_s, 5),
                   "layout": laid["timings"].get("layout", 0.0), "census_s": round(time.perf_counter()-t0, 5),
                   "overhead_pct": 0.0}
        probe_info = {"kind": self.probe.kind, "hash": self.probe.hash, "size": self.probe.size}
        meta = CensusMeta(step=step, n=total, layers=layers, clusters=laid["clusters"],
                          diagnostics=laid["diagnostics"], timings=timings,
                          provenance={"probe": probe_info, "coverage": coverage})
        arrays = {"pos": laid["pos"].astype("<f2"), "pos_raw": laid["pos_raw"].astype("<f2"),
                  "metrics": metrics, "flags": flags, "layer": layer_arr, "cluster": laid["cluster"].astype("<u2")[:, None],
                  "index": index_arr, "top": top, "topv": topv, "box": box_arr,
                  "in_id": in_id, "in_s": in_s, "out_id": out_id, "out_s": out_s,
                  "e8": laid["e8"].astype("<f2")}
        return meta, arrays, laid
