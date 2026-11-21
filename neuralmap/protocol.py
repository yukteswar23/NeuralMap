"""Framework-neutral data protocol: the single contract between recorder, server, UI and reports."""
from __future__ import annotations

import base64
import dataclasses
import math
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

KINDS = ("linear", "conv", "attention", "embedding", "norm", "activation", "pool", "other")
ALERT_KINDS = ("dead", "saturated", "vanishing_grad", "exploding_grad", "stalled", "loss_spike",
               "nonfinite_loss")


@dataclass
class LayerNode:
    id: str
    kind: str
    label: str
    in_shape: list[int] | None
    out_shape: list[int] | None
    params: int
    n_units: int
    sampled_units: list[int]
    depth: int
    meta: dict = field(default_factory=dict)


@dataclass
class Edge:
    src: str
    dst: str
    kind: str = "data"  # "data" | "skip"


@dataclass
class Graph:
    model_name: str
    framework: str
    param_count: int
    nodes: list[LayerNode]
    edges: list[Edge]


@dataclass
class LayerStats:
    act_mean: float | None
    act_std: float | None
    act_hist: list[int]
    hist_edges: list[float]  # len 32 / 33
    dead_frac: float
    sat_frac: float
    unit_act: list[float]  # mean |act| per sampled unit
    grad_norm: float | None = None
    weight_norm: float | None = None
    update_ratio: float | None = None
    nonfinite: bool = False  # NaN/inf in the activations or the parameter gradients
    feature_maps: list[str] | None = None  # base64 16x16 uint8, <=8
    attn: dict | None = None  # {"patterns","entropy","diag","prev","first"}


@dataclass
class Alert:
    step: int
    layer: str | None
    kind: str
    message: str
    evidence: dict


@dataclass
class Frame:
    step: int
    t: float
    loss: float | None
    layers: dict[str, LayerStats]
    alerts: list[Alert] = field(default_factory=list)
    # image inputs on sampled frames: {"png_b64": sample 0, longest side 64 px,
    #                                  "heat": {conv layer id: base64 16x16 u8 of mean |a| over channels}}
    live_image: dict | None = None


def clean(x):
    """Recursively make JSON-safe: non-finite -> None, numpy -> python, tuples -> lists."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def to_dict(obj) -> dict:
    return clean(dataclasses.asdict(obj))


def frame_to_dict(frame: Frame) -> dict:
    """Same result as to_dict(frame), several times faster (no recursive dataclass deep copy)."""
    return clean({"step": frame.step, "t": frame.t, "loss": frame.loss,
                  "layers": {k: vars(s) for k, s in frame.layers.items()},
                  "alerts": [vars(a) for a in frame.alerts], "live_image": frame.live_image})


def _build(cls, d: dict, **overrides):
    names = {f.name for f in dataclasses.fields(cls)}
    kw = {k: v for k, v in d.items() if k in names}
    kw.update(overrides)
    return cls(**kw)


def graph_from_dict(d: dict) -> Graph:
    return _build(Graph, d,
                  nodes=[_build(LayerNode, n) for n in d["nodes"]],
                  edges=[_build(Edge, e) for e in d["edges"]])


def frame_from_dict(d: dict) -> Frame:
    return _build(Frame, d,
                  layers={k: _build(LayerStats, v) for k, v in d["layers"].items()},
                  alerts=[_build(Alert, a) for a in d.get("alerts", [])])


def encode_u8_16x16(arr) -> str:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (16, 16):
        raise ValueError(f"expected (16,16) array, got {a.shape}")
    lo, hi = a.min(), a.max()
    scaled = np.zeros_like(a) if hi <= lo else (a - lo) / (hi - lo) * 255.0
    return base64.b64encode(np.rint(scaled).astype(np.uint8).tobytes()).decode("ascii")


def decode_u8_16x16(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.uint8).reshape(16, 16).copy()


_PNG_SIGNATURE = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])


def png_bytes(img) -> bytes:
    """Minimal PNG encoder (numpy + zlib): uint8 (H, W) grayscale or (H, W, 3) RGB."""
    a = np.ascontiguousarray(img, dtype=np.uint8)
    if a.ndim == 2:
        color = 0
    elif a.ndim == 3 and a.shape[2] == 3:
        color = 2
    else:
        raise ValueError(f"expected (H, W) or (H, W, 3) uint8, got {a.shape}")
    h, w = a.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1)], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (_PNG_SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
