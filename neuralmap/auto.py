"""NeuralMap Auto: zero-code and 1-line automatic model tracking.

Usage:
    # Option 1: 1-line import in any PyTorch training script:
    import neuralmap.auto

    # Option 2: CLI launcher without editing code:
    neuralmap run train.py [args...]

Auto-detects the neural network model and optimizer, automatically attaches
NeuralMap hooks, captures forward inputs and backward losses, and streams live
training progress to the atlas browser dashboard.
"""
from __future__ import annotations

import logging
import sys
import threading
import weakref
from typing import Any

log = logging.getLogger("neuralmap")

_AUTO_ENABLED = False
_LOCK = threading.Lock()
_WATCHED_MODELS: weakref.WeakSet[Any] = weakref.WeakSet()
_AUTO_SESSIONS: list[Any] = []
_ORIG_MODULE_INIT = None
_PATCHED_MODULE_INIT = None
_ORIG_OPT_INIT = None
_PATCHED_OPT_INIT = None
_AUTO_CONFIG: dict[str, Any] = {
    "open_browser": True,
    "port": 7070,
    "host": "127.0.0.1",
    "every": 10,
    "keep_serving": True,
}


def enable_auto_tracking(**kwargs) -> None:
    """Enable automatic detection of models and optimizers."""
    global _AUTO_ENABLED
    with _LOCK:
        _AUTO_CONFIG.update(kwargs)
        if _AUTO_ENABLED:
            return
        _AUTO_ENABLED = True
        _patch_torch()


def _patch_torch() -> None:
    global _ORIG_MODULE_INIT, _PATCHED_MODULE_INIT, _ORIG_OPT_INIT, _PATCHED_OPT_INIT
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
    except ImportError:
        return

    # Track candidate models
    orig_module_init = nn.Module.__init__

    def _patched_module_init(self, *args, **kwargs):
        orig_module_init(self, *args, **kwargs)
        # Register top-level modules
        try:
            _register_candidate(self)
        except Exception:
            pass

    nn.Module.__init__ = _patched_module_init
    _ORIG_MODULE_INIT, _PATCHED_MODULE_INIT = orig_module_init, _patched_module_init

    # Intercept optimizer creation
    orig_opt_init = optim.Optimizer.__init__

    def _patched_opt_init(self, params, defaults):
        orig_opt_init(self, params, defaults)
        try:
            _on_optimizer_created(self)
        except Exception:
            pass

    optim.Optimizer.__init__ = _patched_opt_init
    _ORIG_OPT_INIT, _PATCHED_OPT_INIT = orig_opt_init, _patched_opt_init


_CANDIDATE_MODULES: list[weakref.ref[Any]] = []


def _register_candidate(mod) -> None:
    # Only keep track of modules with parameters that might be the main model
    _CANDIDATE_MODULES.append(weakref.ref(mod))


def _on_optimizer_created(opt) -> None:
    """When an optimizer is initialized, find which module owns its parameters and watch it."""
    import neuralmap

    opt_param_ids = set()
    for group in getattr(opt, "param_groups", []):
        for p in group.get("params", []):
            opt_param_ids.add(id(p))

    if not opt_param_ids:
        return

    # Find the largest candidate module whose parameters match the optimizer
    best_mod = None
    best_count = 0

    _CANDIDATE_MODULES[:] = [r for r in _CANDIDATE_MODULES if r() is not None]
    for mref in _CANDIDATE_MODULES:
        mod = mref()
        if mod is None:
            continue
        try:
            params = list(mod.parameters())
            if not params:
                continue
            matching = sum(1 for p in params if id(p) in opt_param_ids)
            if matching > best_count:
                best_count = matching
                best_mod = mod
        except Exception:
            continue

    if best_mod is not None and best_mod not in _WATCHED_MODELS:
        _WATCHED_MODELS.add(best_mod)
        try:
            cfg = dict(_AUTO_CONFIG)
            print(f"[NeuralMap] Auto-detected model '{type(best_mod).__name__}' ({best_count} parameters). Starting live atlas...", flush=True)
            session = neuralmap.watch(
                best_mod,
                every=cfg.get("every", 10),
                open_browser=cfg.get("open_browser", True),
                port=cfg.get("port", 7070),
                host=cfg.get("host", "127.0.0.1"),
                auto_step=True,
            )
            _AUTO_SESSIONS.append(session)
        except Exception as exc:
            log.warning("NeuralMap auto-watch failed: %s", exc)


def close_auto_sessions() -> None:
    """Flush and stop sessions created by the zero-code launcher."""
    while _AUTO_SESSIONS:
        session = _AUTO_SESSIONS.pop()
        try:
            session.close()
        except Exception as exc:
            log.warning("NeuralMap auto-close failed: %s", exc)


def disable_auto_tracking() -> None:
    """Undo launcher-only construction hooks after an in-process run completes."""
    global _AUTO_ENABLED
    close_auto_sessions()
    try:
        import torch.nn as nn
        import torch.optim as optim
        if _PATCHED_MODULE_INIT is not None and nn.Module.__init__ is _PATCHED_MODULE_INIT:
            nn.Module.__init__ = _ORIG_MODULE_INIT
        if _PATCHED_OPT_INIT is not None and optim.Optimizer.__init__ is _PATCHED_OPT_INIT:
            optim.Optimizer.__init__ = _ORIG_OPT_INIT
    finally:
        _CANDIDATE_MODULES.clear()
        _WATCHED_MODELS.clear()
        _AUTO_ENABLED = False


# Auto-enable on import
enable_auto_tracking()
