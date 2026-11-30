"""Session: `neuralmap.watch(model)` hooks a model during the user's own training loop,
analyses sampled steps, records the run and streams it live to the atlas server.

Nothing here may crash or noticeably slow training: sampling happens every `every` steps,
all disk/network I/O runs on a background worker thread, and failures are logged, not raised.

Call `session.step(...)` after `optimizer.step()`: gradient norms are read from `p.grad`, which by
then is accumulated over micro-batches, unscaled by GradScaler and all-reduced.

Attention patterns need the attention weights. `nn.MultiheadAttention` returns them only when
called with `need_weights=True` (its default); `nn.TransformerEncoderLayer` / `DecoderLayer` call it
with `need_weights=False`, so those layers get activation and gradient statistics but no patterns.
Custom modules can expose weights as output[1] or as a `last_attn` / `attn_weights` attribute.
"""
from __future__ import annotations

import atexit
import base64
import copy
import functools
import logging
import math
import queue
import secrets
import socket
import threading
import time
import weakref
import webbrowser
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from .adapters.torch_adapter import TorchAdapter
from .adapters.torch_census import CensusRunner, ProbeSet
from .analysis import Analyzer, TopK
from .census.schema import CensusReader, CensusWriter
from .protocol import Frame, Graph, encode_u8_16x16, frame_to_dict, png_bytes, to_dict
from .recorder import Recorder, default_run_dir
from .server import _LOOPBACK, AtlasServer, MemorySource

log = logging.getLogger("neuralmap")
_SNAPSHOT_EVERY = 10  # emitted frames between top-k / roles snapshots
_MAX_TOKENS = 64
_QUEUE_MAX = 1000
_JOIN_TIMEOUT = 10.0

_ACTIVE_AUTO_SESSIONS: list[weakref.ref[Session]] = []
_AUTO_PATCH_LOCK = threading.Lock()
_PATCHED_TORCH = False
_OPTIMIZER_HOOK = None


def _register_auto_session(session: Session) -> None:
    global _PATCHED_TORCH
    with _AUTO_PATCH_LOCK:
        _ACTIVE_AUTO_SESSIONS[:] = [r for r in _ACTIVE_AUTO_SESSIONS if r() is not None]
        _ACTIVE_AUTO_SESSIONS.append(weakref.ref(session))
        if not _PATCHED_TORCH:
            _patch_torch_autostep()
            _PATCHED_TORCH = True


def _patch_torch_autostep() -> None:
    global _OPTIMIZER_HOOK
    try:
        import torch
        import torch.optim as optim
    except ImportError:
        return

    # Patch torch.Tensor.backward to auto-record loss
    orig_backward = torch.Tensor.backward

    def _patched_backward(self, *args, **kwargs):
        try:
            if self.numel() == 1:
                loss_val = float(self.detach().item())
                for sref in list(_ACTIVE_AUTO_SESSIONS):
                    s = sref()
                    if s is not None and not s._closed and s.auto_step:
                        s._auto_loss = loss_val
        except Exception:
            pass
        return orig_backward(self, *args, **kwargs)

    torch.Tensor.backward = _patched_backward

    # Prefer PyTorch's public global post-step hook.  Besides being less invasive than replacing
    # every optimizer's ``step`` method, this also covers optimizer classes imported later.
    def _notify_opt_step(opt):
        try:
            opt_pids = {id(p) for g in getattr(opt, "param_groups", []) for p in g.get("params", [])}
            for sref in list(_ACTIVE_AUTO_SESSIONS):
                s = sref()
                if s is not None and not s._closed and s.auto_step:
                    try:
                        mod_pids = {id(p) for p in s.model.parameters()}
                        if opt_pids & mod_pids and not s._auto_recorded:
                            s.step(loss=s._auto_loss, inputs=s._auto_inputs, _automatic=True)
                    except Exception:
                        pass
        except Exception:
            pass

    register_post_hook = getattr(optim, "register_optimizer_step_post_hook", None)
    if callable(register_post_hook):
        _OPTIMIZER_HOOK = register_post_hook(lambda opt, args, kwargs: _notify_opt_step(opt))
        return

    # PyTorch < 2.0 fallback.
    def _wrap_step(cls):
        if cls.__dict__.get("_nm_wrapped", False):
            return
        orig = getattr(cls, "step", None)
        if orig is None or not callable(orig):
            return
        def _patched_step(self, *args, **kwargs):
            res = orig(self, *args, **kwargs)
            _notify_opt_step(self)
            return res
        cls.step = _patched_step
        cls._nm_wrapped = True

    for c in [optim.Optimizer] + optim.Optimizer.__subclasses__():
        _wrap_step(c)

    orig_init = optim.Optimizer.__init__
    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _wrap_step(type(self))
    optim.Optimizer.__init__ = _patched_init


def _unwrap_primary_input(inputs):
    """Extract primary tensor from tuples, lists, or Hugging Face dicts."""
    if inputs is None:
        return None
    if isinstance(inputs, (tuple, list)) and len(inputs) > 0:
        return _unwrap_primary_input(inputs[0])
    if isinstance(inputs, dict):
        for k in ("pixel_values", "images", "input_ids", "inputs", "x", "audio", "features"):
            if k in inputs:
                return _unwrap_primary_input(inputs[k])
        return _unwrap_primary_input(next(iter(inputs.values()))) if inputs else None
    return inputs


def _input_kind(inputs, tensor: torch.Tensor | None = None) -> str:
    """Best-effort modality label. Explicit dictionary keys beat shape heuristics."""
    if isinstance(inputs, dict):
        keys = {str(k).lower() for k in inputs}
        if keys & {"input_values", "audio", "waveform", "speech"}:
            return "audio"
        if keys & {"pixel_values", "images", "image", "video", "frames"}:
            return "vision"
        if "input_ids" in keys:
            return "text"
        if keys & {"features", "tabular", "continuous_values"}:
            return "tabular"
    x = tensor if tensor is not None else _unwrap_primary_input(inputs)
    if not isinstance(x, torch.Tensor):
        return "unknown"
    if not (x.is_floating_point() or x.is_complex()):
        return "text"
    if x.ndim >= 4:
        return "vision"
    if x.ndim == 3 and (x.shape[-2] > 4 or x.shape[-1] > 4):
        return "vision"
    # A long single channel vector is usually a waveform. Ambiguous vectors remain tabular;
    # callers using dictionaries can disambiguate with an ``audio`` / ``input_values`` key.
    if x.ndim == 2 and x.shape[-1] >= 256:
        return "audio"
    return "tabular"


def _input_modalities(inputs) -> list[str]:
    if isinstance(inputs, (tuple, list)):
        out = []
        for part in inputs:
            for kind in _input_modalities(part):
                if kind not in out:
                    out.append(kind)
        return out
    if not isinstance(inputs, dict):
        kind = _input_kind(inputs)
        return [] if kind == "unknown" else [kind]
    keys = {str(k).lower() for k in inputs}
    out = []
    if "input_ids" in keys:
        out.append("text")
    if keys & {"pixel_values", "images", "image", "video", "frames"}:
        out.append("vision")
    if keys & {"input_values", "audio", "waveform", "speech"}:
        out.append("audio")
    if keys & {"features", "tabular", "continuous_values"}:
        out.append("tabular")
    return out or [_input_kind(inputs)]


def _add_multimodal_parts(reprs: dict, original, rows: list[int]) -> dict:
    """Attach a bounded secondary text stream to a primary vision/audio representation."""
    if not isinstance(original, dict) or not isinstance(original.get("input_ids"), torch.Tensor):
        return reprs
    ids = original["input_ids"]
    selected = ids.detach()[torch.as_tensor(rows, dtype=torch.long, device=ids.device)]
    tokens = selected.reshape(len(rows), -1)[:, :_MAX_TOKENS].cpu().tolist()
    for b, values in zip(rows, tokens):
        if isinstance(reprs.get(b), dict):
            reprs[b]["kind"] = "multimodal"
            reprs[b]["tokens"] = [int(v) for v in values]
    return reprs


def _vector_image(x: torch.Tensor) -> str:
    """Encode a feature vector as a compact 16x16 bar/intensity map."""
    v = torch.nan_to_num(x.float().reshape(1, 1, 1, -1), nan=0.0, posinf=0.0, neginf=0.0)
    m = F.adaptive_avg_pool2d(v, (16, 16))[0, 0].cpu().numpy()
    return encode_u8_16x16(m)


def _audio_repr(x: torch.Tensor) -> dict:
    """A bounded waveform plus log-magnitude spectrogram, both computed only on sampled rows."""
    wave = torch.nan_to_num(x.float().flatten(), nan=0.0, posinf=0.0, neginf=0.0)
    shown = F.adaptive_avg_pool1d(wave.reshape(1, 1, -1), min(128, wave.numel()))[0, 0]
    n_fft = min(256, max(16, 2 ** int(math.floor(math.log2(max(16, wave.numel()))))))
    if wave.numel() < n_fft:
        wave = F.pad(wave, (0, n_fft - wave.numel()))
    spec = torch.stft(wave, n_fft=n_fft, hop_length=max(4, n_fft // 4),
                      window=torch.hann_window(n_fft, device=wave.device), return_complex=True)
    spec = torch.log1p(spec.abs()).reshape(1, 1, *spec.shape)
    tile = F.adaptive_avg_pool2d(spec, (16, 16))[0, 0].cpu().numpy()
    return {"kind": "audio", "image": encode_u8_16x16(tile),
            "waveform": [round(float(v), 5) for v in shown.cpu()]}


def sample_reprs(inputs, rows: list[int], decode=None) -> dict:
    """JSON-safe representations of inputs[b] for b in rows (one host transfer for the batch):
    decode(x) as str, integer tokens as a list of ints (<= 64), float samples with >= 2 dims as a
    16x16 thumbnail {"image": base64} (mean over channels). Supports vision, audio, tabular, and text.
    Rows without a representation are omitted."""
    if not rows:
        return {}
    original = inputs
    inputs = _unwrap_primary_input(inputs)
    if not isinstance(inputs, torch.Tensor):
        return {}
    if decode is not None:
        return {b: str(decode(inputs[b])) for b in rows}
    with torch.no_grad():
        x = inputs.detach()[torch.as_tensor(rows, dtype=torch.long, device=inputs.device)]
        if not (x.is_floating_point() or x.is_complex()):
            toks = x.reshape(len(rows), -1)[:, :_MAX_TOKENS].cpu().tolist()
            return {b: [int(v) for v in t] for b, t in zip(rows, toks)}
        if x.is_floating_point():
            kind = _input_kind(original, inputs)
            if kind == "vision" and x.ndim >= 3:
                img = x.float().reshape(len(rows), -1, *x.shape[-2:]).mean(1, keepdim=True)
                img = torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
                img = F.adaptive_avg_pool2d(img, (16, 16))[:, 0].cpu().numpy()
                return _add_multimodal_parts(
                    {b: {"kind": "vision", "image": encode_u8_16x16(m)} for b, m in zip(rows, img)},
                    original, rows)
            if x.ndim == 2:
                if kind == "audio":
                    return _add_multimodal_parts({b: _audio_repr(v) for b, v in zip(rows, x)}, original, rows)
                return _add_multimodal_parts(
                    {b: {"kind": "tabular", "image": _vector_image(v),
                         "values": [round(float(z), 5) for z in v.flatten()[:_MAX_TOKENS].cpu()]}
                     for b, v in zip(rows, x)}, original, rows)
    return {}


def _close_at_exit(ref) -> None:
    session = ref()
    if session is not None:
        session.close()


class Session:
    def __init__(self, model, every: int = 10, name: str | None = None, run_dir=None, serve: bool = True,
                 host: str = "127.0.0.1", port: int = 7070, token: str | None = None,
                 open_browser: bool = False, max_units: int = 128, topk: int = 8, decode=None,
                 census_every: int = 25, probe=None, probe_size: int = 256, layout: str = "landmark",
                 loss_fn=None, probe_targets=None, auto_step: bool = True):
        self.model = model
        self.every = max(1, int(every))
        self.decode = decode
        self.loss_fn, self.probe_targets = loss_fn, probe_targets
        self.auto_step = bool(auto_step)
        self._auto_inputs = None
        self._auto_loss = None
        self._last_auto_step = -1
        self._auto_recorded = False
        self._fwd_hook = None
        self.step_count = 0
        self.url: str | None = None
        self.adapter = TorchAdapter(model, max_units=max_units)
        self.adapter.active = True  # step 0 is always sampled
        self.run_dir = Path(run_dir) if run_dir is not None else default_run_dir(name or type(model).__name__)
        self.recorder = Recorder(self.run_dir)
        self.meta = {"name": name or type(model).__name__, "model": type(model).__name__,
                     "every": self.every, "started": datetime.now().isoformat(timespec="seconds"),
                     "framework": "torch", "host": socket.gethostname()}
        self.census_every = max(0, int(census_every))
        self.census_layout = layout
        self.census_writer = CensusWriter(self.run_dir) if self.census_every else None
        self.census_reader = CensusReader(self.run_dir) if self.census_every else None
        self.probe_set = (ProbeSet.from_probe(probe, size=probe_size) if probe is not None else
                          ProbeSet.training(probe_size) if self.census_every else None)
        self._probe_saved = False
        self._prev_census = None
        self._last_census_step = None
        self._census_count = 0
        self._census_started = time.perf_counter()
        if self.census_every:
            self.meta["census"] = {"count": 0, "overhead_pct": 0.0}
        self.recorder.write_meta(self.meta)
        self.analyzer: Analyzer | None = None
        self.topk = TopK(topk)
        self._emitted = 0
        self._graph_version = -1
        self._closed = False
        self._warned: set[str] = set()
        self.source: MemorySource | None = None
        self.server: AtlasServer | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=_QUEUE_MAX)
        self._action_queue: queue.Queue = queue.Queue(maxsize=16)
        self._worker = threading.Thread(target=self._run, daemon=True, name="neuralmap-session")
        self._worker.start()
        # flush frames/top-k/roles if the script exits (or crashes) without close()
        self._atexit = functools.partial(_close_at_exit, weakref.ref(self))
        atexit.register(self._atexit)

        if self.auto_step:
            try:
                def _capture_forward(module, args, kwargs=None):
                    self._auto_recorded = False
                    if kwargs:
                        self._auto_inputs = kwargs
                    elif args:
                        self._auto_inputs = args[0] if len(args) == 1 else args
                if hasattr(self.model, "register_forward_pre_hook"):
                    try:
                        self._fwd_hook = self.model.register_forward_pre_hook(_capture_forward, with_kwargs=True)
                    except TypeError:  # older PyTorch without with_kwargs
                        self._fwd_hook = self.model.register_forward_pre_hook(
                            lambda module, args: _capture_forward(module, args))
                _register_auto_session(self)
            except Exception:
                pass

        if serve:
            self._serve(host, port, token, open_browser)

    # ---- setup -----------------------------------------------------------------------------
    def _serve(self, host, port, token, open_browser) -> None:
        if token is None and host not in _LOOPBACK:
            token = secrets.token_urlsafe(16)
        try:
            self.source = MemorySource(self.meta)
            self.source.run_dir = self.run_dir
            self.server = AtlasServer(self.source, host=host, port=port, token=token)
            self.server.census_run_dir = self.run_dir
            self.server.request_action = self._request_live_action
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

    def _warn_once(self, what: str, exc_info: bool = True) -> None:
        if what not in self._warned:
            self._warned.add(what)
            log.warning("neuralmap: %s (training continues)", what, exc_info=exc_info)

    def _put(self, item) -> None:
        """Enqueue for the worker; when it falls behind, drop the oldest item (warn once)."""
        while True:
            try:
                self._queue.put_nowait(item)
                return
            except queue.Full:
                self._warn_once("background writer is falling behind; dropping oldest updates",
                                exc_info=False)
                try:
                    dropped = self._queue.get_nowait()
                except queue.Empty:
                    continue
                if dropped is not None and dropped[0] == "frame" and dropped[1][1] is not None:
                    dropped[1][1]()  # release the snapshot buffers the dropped frame's job owns

    # ---- training-loop API -----------------------------------------------------------------
    def step(self, loss=None, inputs=None, *, _automatic: bool = False) -> None:
        if self._closed:
            return
        if not _automatic and self.auto_step and self._auto_recorded:
            # A legacy explicit nm.step() call is a clear signal that this session is manually
            # driven. Keep its first already-recorded step, then avoid future optimizer callbacks.
            self.auto_step = False
            return
        self._last_auto_step = self.step_count
        try:
            if self.adapter.active:
                self._sample(loss, inputs)
            self._drain_live_actions()
            if self.census_every and self.probe_set is not None:
                if self.probe_set.kind == "training" and inputs is not None:
                    self.probe_set.add_training_batch(inputs, self.step_count)
                if self.probe_set.size >= self.probe_set.target_size and self.adapter.graph is not None \
                        and (self.step_count + 1) % self.census_every == 0:
                    self._run_census(self.step_count)
        except Exception:
            self._warn_once("sampling step failed")
        finally:
            self.step_count += 1
            self.adapter.active = self.step_count % self.every == 0
            if _automatic:
                self._auto_recorded = True

    def _sample(self, loss, inputs) -> None:
        stats, per_sample = self.adapter.collect(step=self.step_count, defer_updates=True)
        job = self.adapter.take_update_job()
        try:
            frame = self._build_frame(loss, inputs, stats, per_sample)
        except BaseException:
            if job is not None:
                job()  # never strand the job: it re-arms the weight snapshots for later steps
            raise
        self._put(("frame", (frame, job)))  # worker: update ratios -> alerts -> write
        self._emitted += 1
        if self._emitted % _SNAPSHOT_EVERY == 0:
            self._queue_snapshot()

    def _build_frame(self, loss, inputs, stats, per_sample) -> Frame:
        g = self.adapter.graph
        if g is not None and self.analyzer is None:
            self.analyzer = Analyzer(g)
        if g is not None and self.adapter.graph_version != self._graph_version:
            self._graph_version = self.adapter.graph_version  # first emission, or new unsupported layers
            self._put(("graph", copy.deepcopy(g)))
        if isinstance(loss, torch.Tensor):
            loss = loss.detach().item()
        frame = Frame(self.step_count, time.time(), float(loss) if loss is not None else None, stats)
        frame.live_image = self._live_image(inputs, stats)
        try:
            self._offer_topk(per_sample, inputs)
        except Exception:
            self._warn_once("top-k failed")
        return frame

    def _live_image(self, inputs, stats):
        heat = self.adapter.take_live_heat()
        original = inputs
        inputs = _unwrap_primary_input(inputs)
        if not isinstance(inputs, torch.Tensor):
            return None
        try:
            sample = inputs[0].detach()
            if not (sample.is_floating_point() or sample.is_complex()):
                text_repr = str(self.decode(sample)) if self.decode is not None else str(sample[:32].cpu().tolist())
                return {"text": text_repr, "modality": "text", "heat": heat}

            sample = sample.float().cpu()
            primary_modality = _input_kind(original, inputs)
            modalities = _input_modalities(original)
            modality = "multimodal" if len(modalities) > 1 else primary_modality
            extras = {}
            if isinstance(original, dict) and isinstance(original.get("input_ids"), torch.Tensor):
                token_row = original["input_ids"][0].detach().reshape(-1)[:_MAX_TOKENS].cpu().tolist()
                extras["tokens"] = [int(v) for v in token_row]
            if primary_modality == "audio" and sample.ndim == 1:
                wave = torch.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0)
                shown = F.adaptive_avg_pool1d(wave.reshape(1, 1, -1), min(128, wave.numel()))[0, 0]
                extras["waveform"] = [round(float(v), 5) for v in shown]
                n_fft = min(256, max(16, 2 ** int(math.floor(math.log2(max(16, wave.numel()))))))
                if wave.numel() < n_fft:
                    wave = F.pad(wave, (0, n_fft - wave.numel()))
                spec = torch.stft(wave, n_fft=n_fft, hop_length=max(4, n_fft // 4),
                                  window=torch.hann_window(n_fft), return_complex=True)
                image = torch.log1p(spec.abs()).unsqueeze(0)
            elif primary_modality == "tabular" and sample.ndim == 1:
                extras["values"] = [round(float(v), 5) for v in sample.flatten()[:_MAX_TOKENS]]
                n = sample.numel()
                dim = max(8, int(math.ceil(math.sqrt(n))))
                image = F.pad(sample, (0, dim * dim - n)).reshape(1, dim, dim)
            elif sample.ndim >= 3:
                image = sample if sample.ndim == 3 else sample[0]
            elif sample.ndim == 2:
                image = sample.unsqueeze(0)
            elif sample.ndim == 1:
                n = sample.numel()
                dim = max(8, int(math.ceil(math.sqrt(n))))
                padded = F.pad(sample, (0, dim * dim - n))
                image = padded.reshape(1, dim, dim)
            else:
                image = sample.reshape(1, 16, 16)

            _, h, w = image.shape
            scale = 64 / max(h, w, 1)
            size = (max(1, round(h * scale)), max(1, round(w * scale)))
            image = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
            lo, hi = image.min().item(), image.max().item()
            image = torch.zeros_like(image) if hi <= lo else (image - lo) / (hi - lo)
            pixels = image.clamp(0, 1).mul(255).byte().numpy().transpose(1, 2, 0)
            if pixels.shape[2] == 1:
                pixels = pixels[:, :, 0]
            else:
                pixels = pixels[:, :, :3]
            return {"png_b64": base64.b64encode(png_bytes(pixels)).decode("ascii"),
                    "heat": heat, "modality": modality, "modalities": modalities, **extras}
        except Exception:
            self._warn_once("live input sampling failed")
            return None

    def _save_probe(self):
        if self.probe_set is not None and self.probe_set.size and not self._probe_saved:
            self.probe_set.save(self.run_dir, decode=self.decode)
            if self.source is not None:
                self.source.run_dir = self.run_dir
            if self.server is not None:
                self.server.census_run_dir = self.run_dir
            self._probe_saved = True

    def _run_census(self, step):
        if self.probe_set is None or self.probe_set.size <= 0 or self.adapter.graph is None:
            return
        self._save_probe()
        runner = CensusRunner(self.model, lambda: self.adapter.graph, self.probe_set,
                              layout=self.census_layout, decode=self.decode)
        meta, arrays, state = runner.run(step, self._prev_census)
        elapsed = float(meta.timings.get("census_s", 0.0))
        interval = max(1e-9, time.perf_counter() - self._census_started)
        meta.timings["overhead_pct"] = round(100.0 * elapsed / interval, 4)
        meta.provenance["probe"] = {"kind": self.probe_set.kind, "hash": self.probe_set.hash,
                                    "size": self.probe_set.size}
        k = self.census_writer.write(meta, arrays)
        self._prev_census = state
        self._last_census_step = int(step)
        self._census_count += 1
        self._census_started = time.perf_counter()
        self.meta["census"] = {"count": self._census_count, "overhead_pct": meta.timings["overhead_pct"]}
        self.recorder.write_meta(self.meta)
        if self.server is not None:
            self.server.census_run_dir = self.run_dir
            self.server.publish("census", {"k": k, "step": int(step)})

    def _request_live_action(self, action, neuron_id):
        if self.probe_set is None or self.probe_set.size <= 0:
            raise RuntimeError("a probe is required for live ablation or ERF")
        request = {"action": action, "neuron": neuron_id, "event": threading.Event(), "cancelled": False}
        try:
            self._action_queue.put_nowait(request)
        except queue.Full as exc:
            raise RuntimeError("live action queue is full") from exc
        if not request["event"].wait(10.0):
            request["cancelled"] = True
            raise TimeoutError("timed out waiting for the next nm.step")
        result = request.get("result", {})
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def _drain_live_actions(self):
        if self.probe_set is None or self.probe_set.size <= 0 or self.adapter.graph is None:
            return
        while True:
            try:
                request = self._action_queue.get_nowait()
            except queue.Empty:
                return
            if request["cancelled"]:
                request["event"].set()
                continue
            active = self.adapter.active
            self.adapter.active = False
            try:
                runner = CensusRunner(self.model, lambda: self.adapter.graph, self.probe_set,
                                      layout=self.census_layout, decode=self.decode,
                                      loss_fn=self.loss_fn, probe_targets=self.probe_targets)
                fn = runner.ablate if request["action"] == "ablate" else runner.erf
                request["result"] = fn(request["neuron"])
            except Exception as exc:
                request["result"] = {"error": str(exc)}
            finally:
                self.adapter.active = active
                request["event"].set()

    def _offer_topk(self, per_sample, inputs) -> None:
        g = self.adapter.graph
        tensor = _unwrap_primary_input(inputs)
        if g is None or not isinstance(tensor, torch.Tensor) or tensor.ndim == 0:
            return
        sampled = {n.id: n.sampled_units for n in g.nodes}
        offers = []
        for layer, ps in per_sample.items():
            units = sampled.get(layer)
            if units is None or ps.ndim != 2 or ps.shape[0] != tensor.shape[0] or ps.shape[1] != len(units):
                continue
            vals, idx = ps.max(dim=0)
            offers.extend((layer, u, v, b) for u, v, b in zip(units, vals.tolist(), idx.tolist()))
        reprs = sample_reprs(inputs, sorted({o[3] for o in offers}), self.decode)
        for layer, unit, value, b in offers:
            if b in reprs:
                self.topk.offer(layer, unit, value, self.step_count, reprs[b])

    def _queue_snapshot(self) -> None:
        self._put(("roles", self.topk.to_dict()))  # roles are computed by the worker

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
                self._warn_once(f"writing {kind} failed")

    def _handle(self, kind: str, payload) -> None:
        src, srv = self.source, self.server
        if kind == "graph":
            self.recorder.write_graph(payload)
            if src is not None:
                d = to_dict(payload)
                src.set_graph(d)
                srv.publish("graph", d)
        elif kind == "frame":
            frame, job = payload
            if job is not None:
                job()  # host-side ||W - W_prev||: fills update_ratio
            if self.analyzer is not None:
                self.analyzer.update(frame)
            d = frame_to_dict(frame)
            self.recorder.write_frame(d)
            if src is not None:
                src.add_frame(d)
                srv.publish("frame", d)
        elif kind == "roles":
            topk = payload
            roles = self.analyzer.roles() if self.analyzer is not None else {}
            self.recorder.write_topk(topk)
            self.recorder.write_roles(roles)
            if src is not None:
                src.set_topk(topk)
                src.set_roles(roles)
                srv.publish("roles", {"roles": roles, "topk": topk})

    # ---- shutdown ----------------------------------------------------------------------------
    def close(self, keep_serving: bool = False) -> None:
        """Flush and stop. Idempotent; never raises (each teardown step is guarded)."""
        if self._closed:
            return
        if self.census_every and self.probe_set is not None and self.probe_set.size:
            try:
                self._save_probe()
                final_step = max(0, self.step_count - 1)
                if self._last_census_step != final_step and self.adapter.graph is not None:
                    self._run_census(final_step)
            except Exception:
                self._warn_once("final census failed")
        self._closed = True
        def _cleanup_auto():
            if self._fwd_hook is not None:
                try:
                    self._fwd_hook.remove()
                except Exception:
                    pass
                self._fwd_hook = None
        steps = [("unregistering exit hook", lambda: atexit.unregister(self._atexit)),
                 ("cleaning auto hooks", _cleanup_auto),
                 ("final top-k/roles", self._queue_snapshot),
                 ("stopping background writer", self._stop_worker),
                 ("removing hooks", self.adapter.close),
                 ("closing recorder", self.recorder.close)]
        if self.source is not None:
            steps.append(("marking the run finished", self.source.finish))
            if self.server is not None:  # open pages switch from LIVE to FINISHED without a reload
                steps.append(("announcing the end of training", lambda: self.server.publish("end", {})))
        if self.server is not None and not keep_serving:
            steps.append(("stopping atlas server", self.server.stop))
        for what, fn in steps:
            try:
                fn()
            except Exception:
                self._warn_once(f"{what} failed")

    def _stop_worker(self) -> None:
        self._put(None)
        self._worker.join(timeout=_JOIN_TIMEOUT)
        if self._worker.is_alive():
            self._warn_once(f"background writer did not finish within {_JOIN_TIMEOUT:.0f} s", exc_info=False)

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def watch(model, **kwargs) -> Session:
    """Start watching `model`; call `session.step(loss=..., inputs=...)` after each optimizer step."""
    return Session(model, **kwargs)
