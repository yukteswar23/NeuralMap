"""Cheap torch tensor statistics -> protocol LayerStats pieces.

Reductions run on the tensor's device; only small results are moved to CPU.
"""
from __future__ import annotations

import math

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
        if kind == "conv":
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


def _hist_tensor(values: Tensor, edges: list[float]) -> Tensor:
    lo, hi = float(edges[0]), float(edges[-1])
    v = values.detach().float().reshape(-1).clamp(lo, hi)
    return torch.histc(v, bins=len(edges) - 1, min=lo, max=hi)


def histogram(values: Tensor, edges: list[float]) -> list[int]:
    with torch.no_grad():
        return [int(x) for x in _hist_tensor(values, edges).round().cpu().tolist()]


def activation_stats(act: Tensor, kind: str, sampled: list[int], edges: list[float] | None,
                     saturating: str | None = None) -> tuple[LayerStats, list[float], Tensor]:
    with torch.no_grad():
        ps_all = per_sample_units(act, kind)
        idx = torch.as_tensor(sampled, dtype=torch.long, device=ps_all.device)
        ps = ps_all.index_select(1, idx)  # (B, len(sampled))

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
        out = torch.cat([scal, hist_t, unit]).cpu().tolist()
        mean, std, sat_f, dead_f, nf_f = out[:5]
        nb = len(edges) - 1
        hist = [int(round(x)) for x in out[5:5 + nb]]
        unit_l = [float(x) for x in out[5 + nb:]]
        nonfinite = bool(nf_f)

        st = LayerStats(
            act_mean=None if nonfinite else float(mean),
            act_std=None if nonfinite else float(std),
            act_hist=hist, hist_edges=list(edges),
            dead_frac=float(dead_f), sat_frac=float(sat_f), unit_act=unit_l,
            nonfinite=nonfinite,
        )
        return st, list(edges), ps


def feature_maps(act: Tensor, sampled: list[int], max_maps: int = 8) -> list[str]:
    with torch.no_grad():
        a = act.detach()
        chans = [c for c in sampled if 0 <= c < a.shape[1]][:max_maps]
        if not chans:
            return []
        m = a[0].index_select(0, torch.as_tensor(chans, dtype=torch.long, device=a.device)).float()
        m = torch.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
        m = F.adaptive_avg_pool2d(m, (16, 16)).cpu().numpy()
        return [encode_u8_16x16(x) for x in m]


def attention_summary(weights: Tensor) -> dict:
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
        pats = F.adaptive_avg_pool2d(p, (16, 16)).cpu().numpy()
        small = torch.stack([ent, diag, prev, first]).cpu().tolist()
        return {
            "patterns": [encode_u8_16x16(x) for x in pats],
            "entropy": [float(x) for x in small[0]],
            "diag": [float(x) for x in small[1]],
            "prev": [float(x) for x in small[2]],
            "first": [float(x) for x in small[3]],
        }
