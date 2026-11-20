"""`neuralmap` command line: serve / report / demo / synth / runs."""
from __future__ import annotations

import argparse
import secrets
import sys
import time
import webbrowser
from pathlib import Path

from .recorder import RunReader
from .server import _LOOPBACK, AtlasServer

DEFAULT_ROOT = Path(".neuralmap/runs")


def _list_runs(root: Path) -> list[Path]:
    """Run directories under root, newest first (names start with a timestamp)."""
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)


def _cmd_serve(a) -> int:
    runs = [] if a.run_dir else _list_runs(DEFAULT_ROOT)
    run_dir = Path(a.run_dir) if a.run_dir else (runs[0] if runs else None)
    if run_dir is None or not run_dir.is_dir():
        print(f"No run found ({run_dir or DEFAULT_ROOT}). Try `neuralmap demo chargpt`.", file=sys.stderr)
        return 1
    token = a.token
    if token is None and a.host not in _LOOPBACK:
        token = secrets.token_urlsafe(16)
    server = AtlasServer(RunReader(run_dir), host=a.host, port=a.port, token=token)
    url = server.start()
    print(f"Serving {run_dir}")
    print(server.access_hint(), flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def _cmd_report(a) -> int:
    from .report import generate_report
    for p in generate_report(Path(a.run_dir), Path(a.out) if a.out else None):
        print(p)
    return 0


def _cmd_demo(a) -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("Demos need PyTorch: pip install neuralmap[torch]", file=sys.stderr)
        return 1
    if a.name == "chargpt":
        from .demos import chargpt as demo
    else:
        from .demos import mnist as demo
    kwargs = {} if a.steps is None else {"steps": a.steps}
    demo.run(every=a.every, device=a.device, serve=not a.no_serve, port=a.port,
             open_browser=a.open, keep_serving=a.keep_serving, **kwargs)
    return 0


def _cmd_synth(a) -> int:
    from .synth import synth_run
    kwargs = {} if a.steps is None else {"steps": a.steps}
    print(synth_run(Path(a.out_dir), **kwargs))
    return 0


def _cmd_runs(a) -> int:
    for p in _list_runs(Path(a.root)):
        print(f"{p.name}  {len(RunReader(p).get_frames())} steps")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="neuralmap", description="A live 3D brain atlas of neural networks.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="serve a recorded run in the atlas")
    p.add_argument("run_dir", nargs="?")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7070)
    p.add_argument("--token")
    p.add_argument("--open", action="store_true")
    p.set_defaults(fn=_cmd_serve)

    p = sub.add_parser("report", help="render figures and atlas.md for a run")
    p.add_argument("run_dir")
    p.add_argument("--out")
    p.set_defaults(fn=_cmd_report)

    p = sub.add_parser("demo", help="train a demo model with the atlas attached")
    p.add_argument("name", choices=["chargpt", "mnist"])
    p.add_argument("--steps", type=int)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--port", type=int, default=7070)
    p.add_argument("--no-serve", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--open", action="store_true")
    p.add_argument("--keep-serving", action="store_true")
    p.set_defaults(fn=_cmd_demo)

    p = sub.add_parser("synth", help="write a synthetic run (no torch needed)")
    p.add_argument("out_dir")
    p.add_argument("--steps", type=int)
    p.set_defaults(fn=_cmd_synth)

    p = sub.add_parser("runs", help="list recorded runs, newest first")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.set_defaults(fn=_cmd_runs)

    a = ap.parse_args(argv)
    return a.fn(a)
