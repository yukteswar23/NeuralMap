"""Cheap torch tensor statistics -> protocol LayerStats pieces.

Reductions run on the tensor's device and their small results stay there (PendingStats);
to_host() moves the results of many layers to the CPU in one transfer, so the forward pass
is never stalled by per-layer device synchronisation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from neuralmap.protocol import LayerStats, encode_u8_16x16


def select_units(n_units: int, k: int = 128) -> list[int]:
    if n_units <= k:
        return list(range(n_units))
    idx = np.linspace(0, n_units - 1, k).round().astype(int)
    return [int(i) for i in np.unique(idx)]


_INDEX_CACHE: dict = {}


def _index(idx: list[int], device) -> Tensor:
    """Cached long index tensor on ``device``: building one from a list is a blocking host->device
    copy, i.e. a hidden synchronisation on every call."""
    key = (tuple(idx), device)
    t = _INDEX_CACHE.get(key)
    if t is None:
        if len(_INDEX_CACHE) > 4096:
            _INDEX_CACHE.clear()
        t = _INDEX_CACHE[key] = torch.as_tensor(idx, dtype=torch.long, device=device)
    return t


def per_sample_units(act: Tensor, kind: str) -> Tensor:
    """-> (B, n_units) float32. Reduces in native dtype; upcasts only the small result."""
    with torch.no_grad():
        a = act.detach()
        if a.ndim == 0:
            return a.reshape(1, 1).float()
        if a.ndim == 1:
            return a.unsqueeze(0).float()
        if a.ndim == 2:
            return a.float()
        if kind == "conv" or a.ndim == 4:  # NCHW (conv, pool, norm, activation...): mean over space
            return a.flatten(2).mean(dim=2, dtype=torch.float32)
        a = a.reshape(a.shape[0], -1, a.shape[-1])
        return a.amax(dim=1).float()


def flat_values(act: Tensor, max_values: int = 65536) -> Tensor:
    with torch.no_grad():
        v = act.detach().reshape(-1)
        n = v.numel()
        if n > max_values:
            v = v[:: math.ceil(n / max_values)]
        return v.float()


def init_hist_edges(values: Tensor, bins: int = 32) -> list[float]:
    with torch.no_grad():
        v = values.detach().float().reshape(-1)
        if v.numel() == 0:
            r, nonneg = 1.0, False
        else:
            m = float(v.abs().max().cpu())
            r = 1.5 * m if (math.isfinite(m) and m > 0) else 1.0
            nonneg = bool((v >= 0).all().cpu())
        lo = 0.0 if nonneg else -r
        return [float(x) for x in np.linspace(lo, r, bins + 1)]


def hist_clipped(counts: list[int], edges: list[float], tol: float = 0.01) -> bool:
    """True when more than `tol` of the values were clamped into an end bin, i.e. the
    activations have outgrown the layer's fixed histogram range. A lower edge of exactly 0
    (non-negative layers such as ReLU) is a real bound, so its bin is not counted."""
    total = sum(counts)
    if not total:
        return False
    end = counts[-1] + (counts[0] if edges[0] < 0 else 0)
    return end > tol * total


def _hist_tensor(values: Tensor, edges: list[float]) -> Tensor:
    lo, hi = float(edges[0]), float(edges[-1])
    v = values.detach().float().reshape(-1).clamp(lo, hi)
    return torch.histc(v, bins=len(edges) - 1, min=lo, max=hi)


def histogram(values: Tensor, edges: list[float]) -> list[int]:
    with torch.no_grad():
        return [int(x) for x in _hist_tensor(values, edges).round().cpu().tolist()]


def to_host(tensors: list[Tensor]) -> list[Tensor]:
    """Move many small tensors to the CPU as float32 with one transfer (one sync) per device."""
    out: list = [None] * len(tensors)
    by_dev: dict = {}
    for i, t in enumerate(tensors):
        by_dev.setdefault(t.device, []).append(i)
    with torch.no_grad():
        for idx in by_dev.values():
            parts = [tensors[i].detach().reshape(-1).float() for i in idx]
            host = torch.cat(parts).cpu()
            for i, chunk in zip(idx, torch.split(host, [p.numel() for p in parts])):
                out[i] = chunk.view(tensors[i].shape)
    return out


@dataclass
class PendingStats:
    """Layer statistics still on the activation's device; materialise() builds the LayerStats.

    ``packed`` = [mean, std, sat, dead, nonfinite, hist (len(edges)-1), unit_act (n_sampled)]."""
    packed: Tensor
    edges: list[float]
    feature_maps: Tensor | None = None  # (k, 16, 16)
    attn: tuple[Tensor, Tensor] | None = None  # patterns (H, 16, 16), [entropy, diag, prev, first] (4, H)

    def tensors(self) -> list[Tensor]:
        ts = [self.packed]
        if self.feature_maps is not None:
            ts.append(self.feature_maps)
        if self.attn is not None:
            ts.extend(self.attn)
        return ts

    def materialise(self, host: list[Tensor] | None = None) -> LayerStats:
        """LayerStats from ``host`` = to_host(self.tensors()) (transferred here when omitted)."""
        host = to_host(self.tensors()) if host is None else host
        out = host[0].tolist()
        mean, std, sat_f, dead_f, nf_f = out[:5]
        nb = len(self.edges) - 1
        nonfinite = bool(nf_f)
        st = LayerStats(
            act_mean=None if nonfinite else float(mean),
            act_std=None if nonfinite else float(std),
            act_hist=[int(round(x)) for x in out[5:5 + nb]], hist_edges=list(self.edges),
            dead_frac=float(dead_f), sat_frac=float(sat_f), unit_act=[float(x) for x in out[5 + nb:]],
            nonfinite=nonfinite,
        )
        i = 1
        if self.feature_maps is not None:
            st.feature_maps = [encode_u8_16x16(x) for x in host[i].numpy()]
            i += 1
        if self.attn is not None:
            st.attn = _attn_dict(host[i], host[i + 1])
        return st


def activation_stats(act: Tensor, kind: str, sampled: list[int], edges: list[float] | None,
                     saturating: str | None = None) -> tuple[PendingStats, list[float], Tensor]:
    """-> (PendingStats on act's device, histogram edges, per-sample (B, len(sampled)) float32).
    Only the first call for a layer (edges=None) synchronises with the device."""
    with torch.no_grad():
        ps_all = per_sample_units(act, kind)
        ps = ps_all.index_select(1, _index(sampled, ps_all.device))  # (B, len(sampled))

        v = flat_values(act)
        finite = torch.isfinite(v)
        nf = ~torch.isfinite(act.detach()).all()  # whole tensor, native dtype, bool mask only
        v = torch.where(finite, v, torch.zeros_like(v))
        if edges is None:
            edges = init_hist_edges(v)
        hist_t = _hist_tensor(v, edges)

        if saturating == "tanh":
            sat = (v.abs() > 0.97).float().mean()
        elif saturating == "sigmoid":  # NaN->0 may count as saturated; nonfinite is flagged anyway
            sat = ((v < 0.015) | (v > 0.985)).float().mean()
        else:
            sat = v.new_zeros(())
        if ps.numel():
            dead = (ps.abs().amax(dim=0) < 1e-6).float().mean()
            unit = ps.abs().mean(dim=0)
        else:
            dead, unit = v.new_zeros(()), v.new_zeros(0)

        scal = torch.stack([v.mean(), v.std(unbiased=False), sat, dead, nf.float()])
        packed = torch.cat([scal, hist_t, unit])
        return PendingStats(packed, list(edges)), list(edges), ps


def feature_maps_tensor(act: Tensor, sampled: list[int], max_maps: int = 8) -> Tensor | None:
    """(k, 16, 16) float32 maps of the first sample's sampled channels, on act's device."""
    with torch.no_grad():
        a = act.detach()
        chans = [c for c in sampled if 0 <= c < a.shape[1]][:max_maps]
        if not chans:
            return None
        m = a[0].index_select(0, _index(chans, a.device)).float()
        m = torch.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
        return F.adaptive_avg_pool2d(m, (16, 16))


def feature_maps(act: Tensor, sampled: list[int], max_maps: int = 8) -> list[str]:
    m = feature_maps_tensor(act, sampled, max_maps)
    return [] if m is None else [encode_u8_16x16(x) for x in m.cpu().numpy()]


def attention_tensors(weights: Tensor) -> tuple[Tensor, Tensor]:
    """-> (patterns (H, 16, 16), [entropy, diag, prev, first] (4, H)) on the weights' device."""
    with torch.no_grad():
        w = weights.detach().float()
        if w.ndim == 3:
            w = w.unsqueeze(1)
        p = w.mean(dim=0)  # (H, T, S)
        H, T, S = p.shape
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean(-1)
        ent = ent / math.log(S) if S > 1 else torch.zeros_like(ent)
        n = min(T, S)
        diag = torch.diagonal(p, dim1=-2, dim2=-1)[:, :n].mean(-1)
        if T > 1 and S > 1:
            prev = torch.diagonal(p, offset=-1, dim1=-2, dim2=-1).mean(-1)
        else:
            prev = torch.zeros(H, device=p.device)
        first = p[:, :, 0].mean(-1)
        return F.adaptive_avg_pool2d(p, (16, 16)), torch.stack([ent, diag, prev, first])


def _attn_dict(pats: Tensor, small: Tensor) -> dict:
    small = small.tolist()
    return {
        "patterns": [encode_u8_16x16(x) for x in pats.numpy()],
        "entropy": [float(x) for x in small[0]],
        "diag": [float(x) for x in small[1]],
        "prev": [float(x) for x in small[2]],
        "first": [float(x) for x in small[3]],
    }


def attention_summary(weights: Tensor) -> dict:
    pats, small = attention_tensors(weights)
    return _attn_dict(pats.cpu(), small.cpu())
