"""Magnitude-based, probe-conditioned edge scores for Linear and convolution weights."""
from __future__ import annotations

import numpy as np


def _top(scores: np.ndarray, signs: np.ndarray, k: int):
    """Top-k columns of each row by magnitude (vectorised), signed; padded with 0xFFFFFFFF / 0."""
    rows, width = scores.shape
    ids = np.full((rows, k), 0xFFFFFFFF, dtype=np.uint32)
    vals = np.zeros((rows, k), dtype=np.float16)
    count = min(k, width)
    if count == 0:
        return ids, vals
    part = np.argpartition(-scores, count - 1, axis=1)[:, :count] if width > count else         np.broadcast_to(np.arange(width), (rows, width)).copy()
    picked = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-picked, axis=1, kind="stable")
    cols = np.take_along_axis(part, order, axis=1)
    ids[:, :count] = cols.astype(np.uint32)
    vals[:, :count] = (np.take_along_axis(scores, cols, axis=1)
                       * np.take_along_axis(signs, cols, axis=1)).astype(np.float16)
    return ids, vals


def _scores(magnitude: np.ndarray, signed_weight: np.ndarray, k: int):
    incoming_id, incoming_s = _top(magnitude, np.sign(signed_weight), k)
    outgoing_id, outgoing_s = _top(magnitude.T, np.sign(signed_weight.T), k)
    return incoming_id, incoming_s, outgoing_id, outgoing_s


def edge_scores_linear(W: np.ndarray, prod_mean_abs: np.ndarray, k: int = 3):
    """Return top-k incoming and outgoing signed edge scores for a Linear matrix."""
    weights = np.asarray(W)
    return _scores(np.abs(weights) * np.asarray(prod_mean_abs)[None, :], weights, k)


def edge_scores_conv(W: np.ndarray, prod_mean_abs: np.ndarray, k: int = 3):
    """Return top-k conv edges scored by kernel L1 norm and producer mean activity."""
    weights = np.asarray(W)
    magnitude = np.abs(weights).sum(axis=tuple(range(2, weights.ndim)))
    signed = weights.sum(axis=tuple(range(2, weights.ndim)))
    return _scores(magnitude * np.asarray(prod_mean_abs)[None, :], signed, k)
