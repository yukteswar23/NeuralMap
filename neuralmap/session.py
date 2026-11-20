"""Session: `neuralmap.watch(model)` hooks a model during the user's own training loop,
analyses sampled steps, records the run and streams it live to the atlas server.

Nothing here may crash or noticeably slow training: sampling happens every `every` steps,
all disk/network I/O runs on a background worker thread, and failures are logged, not raised.
"""
from __future__ import annotations

import copy
import logging
import queue
import secrets
import socket
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from .adapters.torch_adapter import TorchAdapter
from .analysis import Analyzer, TopK
from .protocol import Frame, Graph, clean, encode_u8_16x16, to_dict
from .recorder import Recorder, default_run_dir
from .server import _LOOPBACK, AtlasServer, MemorySource

log = logging.getLogger("neuralmap")
_SNAPSHOT_EVERY = 10  # emitted frames between top-k / roles snapshots
_MAX_TOKENS = 64


def sample_reprs(inputs, rows: list[int], decode=None) -> dict:
    """JSON-safe representations of inputs[b] for b in rows (one host transfer for the batch):
    decode(x) as str, integer tokens as a list of ints (<= 64), float samples with >= 2 dims as a
    16x16 thumbnail {"image": base64} (mean over channels). Rows without a representation are omitted."""
    if not rows:
        return {}
    if decode is not None:
        return {b: str(decode(inputs[b])) for b in rows}
    with torch.no_grad():
        x = inputs.detach()[torch.as_tensor(rows, dtype=torch.long, device=inputs.device)]
        if not (x.is_floating_point() or x.is_complex()):
            toks = x.reshape(len(rows), -1)[:, :_MAX_TOKENS].cpu().tolist()
            return {b: [int(v) for v in t] for b, t in zip(rows, toks)}
        if x.is_floating_point() and x.ndim >= 3:
            img = x.float().reshape(len(rows), -1, *x.shape[-2:]).mean(1, keepdim=True)
            img = torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
            img = F.adaptive_avg_pool2d(img, (16, 16))[:, 0].cpu().numpy()
            return {b: {"image": encode_u8_16x16(m)} for b, m in zip(rows, img)}
    return {}


def _frame_dict(frame: Frame) -> dict:
    """Same result as protocol.to_dict(frame), ~4x faster (no deep dataclass copy)."""
    return clean({"step": frame.step, "t": frame.t, "loss": frame.loss,
                  "layers": {k: vars(s) for k, s in frame.layers.items()},
                  "alerts": [vars(a) for a in frame.alerts]})


class Session:
    def __init__(self, model, every: int = 10, name: str | None = None, run_dir=None, serve: bool = True,
                 host: str = "127.0.0.1", port: int = 7070, token: str | None = None,
                 open_browser: bool = False, max_units: int = 128, topk: int = 8, decode=None):
        self.model = model
        self.every = max(1, int(every))
        self.decode = decode
        self.step_count = 0
        self.url: str | None = None
        self.adapter = TorchAdapter(model, max_units=max_units)
        self.adapter.active = True  # step 0 is always sampled
        self.run_dir = Path(run_dir) if run_dir is not None else default_run_dir(name or type(model).__name__)
        self.recorder = Recorder(self.run_dir)
        self.meta = {"name": name or type(model).__name__, "model": type(model).__name__,
                     "every": self.every, "started": datetime.now().isoformat(timespec="seconds"),
                     "framework": "torch", "host": socket.gethostname()}
        self.recorder.write_meta(self.meta)
        self.analyzer: Analyzer | None = None
        self.topk = TopK(topk)
        self._emitted = 0
        self._closed = False
        self._warned: set[str] = set()
        self.source: MemorySource | None = None
        self.server: AtlasServer | None = None
        self._queue: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._run, daemon=True, name="neuralmap-session")
        self._worker.start()
        if serve:
            self._serve(host, port, token, open_browser)

    # ---- setup -----------------------------------------------------------------------------
    def _serve(self, host, port, token, open_browser) -> None:
        if token is None and host not in _LOOPBACK:
            token = secrets.token_urlsafe(16)
        try:
            self.source = MemorySource(self.meta)
            self.server = AtlasServer(self.source, host=host, port=port, token=token)
            self.url = self.server.start()
        except Exception:
            log.warning("neuralmap: could not start the atlas server; recording only", exc_info=True)
            self.source = self.server = self.url = None
            return
        print(self.server.access_hint(), flush=True)
        if open_browser:
            try:
                webbrowser.open(self.url)
            except Exception:
                pass

    @property
    def graph(self) -> Graph | None:
        return self.adapter.graph

    def _warn_once(self, what: str) -> None:
        if what not in self._warned:
            self._warned.add(what)
            log.warning("neuralmap: %s failed (training continues)", what, exc_info=True)

    # ---- training-loop API -----------------------------------------------------------------
    def step(self, loss=None, inputs=None) -> None:
        if self._closed:
            return
        try:
            if self.adapter.active:
                self._sample(loss, inputs)
        except Exception:
            self._warn_once("sampling step")
        finally:
            self.step_count += 1
            self.adapter.active = self.step_count % self.every == 0

    def _sample(self, loss, inputs) -> None:
        stats, per_sample = self.adapter.collect(step=self.step_count)
        g = self.adapter.graph
        if g is not None and self.analyzer is None:
            self.analyzer = Analyzer(g)
            self._queue.put(("graph", copy.deepcopy(g)))
        if isinstance(loss, torch.Tensor):
            loss = loss.detach().item()
        frame = Frame(self.step_count, time.time(), float(loss) if loss is not None else None, stats)
        if self.analyzer is not None:
            self.analyzer.update(frame)
        try:
            self._offer_topk(per_sample, inputs)
        except Exception:
            self._warn_once("top-k")
        self._queue.put(("frame", frame))
        self._emitted += 1
        if self._emitted % _SNAPSHOT_EVERY == 0:
            self._queue_snapshot()

    def _offer_topk(self, per_sample, inputs) -> None:
        g = self.adapter.graph
        if g is None or not isinstance(inputs, torch.Tensor) or inputs.ndim == 0:
            return
        if self.decode is None and inputs.is_floating_point() and inputs.ndim < 3:
            return  # per-sample float vectors have no representation
        sampled = {n.id: n.sampled_units for n in g.nodes}
        offers = []
        for layer, ps in per_sample.items():
            units = sampled.get(layer)
            if units is None or ps.ndim != 2 or ps.shape[0] != inputs.shape[0] or ps.shape[1] != len(units):
                continue
            vals, idx = ps.max(dim=0)
            offers.extend((layer, u, v, b) for u, v, b in zip(units, vals.tolist(), idx.tolist()))
        reprs = sample_reprs(inputs, sorted({o[3] for o in offers}), self.decode)
        for layer, unit, value, b in offers:
            if b in reprs:
                self.topk.offer(layer, unit, value, self.step_count, reprs[b])

    def _queue_snapshot(self) -> None:
        roles = self.analyzer.roles() if self.analyzer is not None else {}
        self._queue.put(("roles", (self.topk.to_dict(), roles)))

    # ---- background I/O --------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            kind, payload = item
            try:
                self._handle(kind, payload)
            except Exception:
                self._warn_once(f"writing {kind}")

    def _handle(self, kind: str, payload) -> None:
        src, srv = self.source, self.server
        if kind == "graph":
            self.recorder.write_graph(payload)
            if src is not None:
                d = to_dict(payload)
                src.set_graph(d)
                srv.publish("graph", d)
        elif kind == "frame":
            d = _frame_dict(payload)
            self.recorder.write_frame(d)
            if src is not None:
                src.add_frame(d)
                srv.publish("frame", d)
        elif kind == "roles":
            topk, roles = payload
            self.recorder.write_topk(topk)
            self.recorder.write_roles(roles)
            if src is not None:
                src.set_topk(topk)
                src.set_roles(roles)
                srv.publish("roles", {"roles": roles, "topk": topk})

    # ---- shutdown ----------------------------------------------------------------------------
    def close(self, keep_serving: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._queue_snapshot()
        except Exception:
            self._warn_once("final top-k/roles")
        self._queue.put(None)
        self._worker.join()
        self.adapter.close()
        self.recorder.close()
        if self.server is not None and not keep_serving:
            self.server.stop()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def watch(model, **kwargs) -> Session:
    """Start watching `model`; call `session.step(loss=..., inputs=...)` after each training step."""
    return Session(model, **kwargs)
