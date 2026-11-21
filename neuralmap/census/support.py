"""Receptive-field support propagation for traced neural networks."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class Support:
    """Per-axis receptive field size, sampling stride, and input-coordinate offset."""

    size: tuple[int, int]
    stride: tuple[int, int]
    offset: tuple[float, float]
    exact: bool


def _pair(value):
    if isinstance(value, tuple):
        return value
    return (value, value)


def module_support(module) -> Support | None:
    """Return the support transform for a spatial module, or None when unsupported."""
    import torch.nn as nn

    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.MaxPool1d, nn.MaxPool2d,
                           nn.AvgPool1d, nn.AvgPool2d)):
        k = _pair(module.kernel_size)
        s = _pair(module.stride if module.stride is not None else module.kernel_size)
        p = _pair(module.padding)
        d = _pair(getattr(module, "dilation", 1))
        if len(k) == 1:
            k, s, p, d = (v + v for v in (k, s, p, d))
        return Support(tuple((ki - 1) * di + 1 for ki, di in zip(k, d)), tuple(s),
                       tuple(-pi for pi in p), True)
    if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm, nn.Identity,
                           nn.modules.dropout._DropoutNd)) or type(module).__name__ in {
                               "ReLU", "GELU", "Tanh", "Sigmoid", "SiLU", "LeakyReLU",
                               "ELU", "Softmax", "Mish", "Softplus", "Hardswish"}:
        return Support((1, 1), (1, 1), (0.0, 0.0), True)
    return None


def _compose(prev: Support, op: Support) -> Support:
    size = tuple(prev.size[i] + (op.size[i] - 1) * prev.stride[i] for i in range(2))
    stride = tuple(prev.stride[i] * op.stride[i] for i in range(2))
    offset = tuple(prev.offset[i] + op.offset[i] * prev.stride[i] for i in range(2))
    return Support(size, stride, offset, prev.exact and op.exact)


def _union(parts: list[Support]) -> Support:
    """Bounding support of merged branches (residual add, channel concat).

    Exact only when every branch has the same stride; the box spans all branches' fields."""
    stride = tuple(min(p.stride[i] for p in parts) for i in range(2))
    lo = tuple(min(p.offset[i] for p in parts) for i in range(2))
    hi = tuple(max(p.offset[i] + p.size[i] for p in parts) for i in range(2))
    same = all(p.stride == parts[0].stride for p in parts)
    return Support(tuple(int(round(hi[i] - lo[i])) for i in range(2)), stride, lo,
                   same and all(p.exact for p in parts))


def propagate(graph: dict, modules: dict, input_hw: tuple[int, int]) -> dict[str, Support | str]:
    """Propagate support through a v1 graph dictionary; unsupported paths carry a reason."""
    result = {}
    incoming = {}
    for edge in graph.get("edges", []):
        incoming.setdefault(edge["dst"], []).append(edge["src"])
    base = Support((1, 1), (1, 1), (0.0, 0.0), True)
    for node in sorted(graph.get("nodes", []), key=lambda n: n.get("depth", 0)):
        name = node["id"]
        parents = [result.get(p, "support unavailable from upstream") for p in incoming.get(name, [])]
        bad = next((p for p in parents if isinstance(p, str)), None)
        if bad:
            result[name] = f"support not computed downstream of {bad}"
            continue
        mod = modules.get(name)
        op = module_support(mod) if mod is not None else None
        if op is None:
            result[name] = f"support not computed for layer {name} ({type(mod).__name__ if mod else node.get('kind', 'unknown')})"
            continue
        # several producers = branches merged (residual add / concat) before this layer: union of supports
        src = _union(parents) if len(parents) > 1 else (parents[0] if parents else base)
        result[name] = _compose(src, op)
    return result


def box_for(sup: Support, y: int, x: int, input_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return clipped half-open input bounds for a feature-map position."""
    y0 = math.floor(sup.offset[0] + y * sup.stride[0])
    x0 = math.floor(sup.offset[1] + x * sup.stride[1])
    y1, x1 = y0 + sup.size[0], x0 + sup.size[1]
    return max(0, y0), max(0, x0), min(input_hw[0], y1), min(input_hw[1], x1)


def linear_after_flatten_support(W: np.ndarray, chw: tuple[int, int, int], thresh: float = 0.01) -> np.ndarray:
    """Return thresholded nonzero-weight spatial bounding boxes per linear output."""
    c, h, w = chw
    result = np.zeros((W.shape[0], 4), dtype=np.int32)
    for i, row in enumerate(np.asarray(W)):
        active = np.flatnonzero(np.abs(row) >= np.max(np.abs(row), initial=0) * thresh)
        ys, xs = np.divmod(active % (h * w), w)
        if active.size:
            result[i] = (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1)
    return result
