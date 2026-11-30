"""NeuralMap: a live 3D brain atlas of neural networks while they train."""

__version__ = "0.1.0"


def __getattr__(name):
    # Lazy so that `import neuralmap` works without torch installed.
    if name in ("watch", "Session"):
        from . import session
        return getattr(session, name)
    if name == "auto":
        from . import auto
        return auto
    raise AttributeError(f"module 'neuralmap' has no attribute {name!r}")
