"""`neuralmap` command line: serve / report / demo / synth / runs."""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
import webbrowser
from pathlib import Path

from .recorder import RunReader
from .server import _LOOPBACK, AtlasServer

DEFAULT_ROOT = Path(".neuralmap/runs")


def _is_run(p: Path) -> bool:
    return p.is_dir() and any((p / f).is_file() for f in ("meta.json", "graph.json", "frames.ndjson"))


def _list_runs(root: Path) -> list[Path]:
    """Run directories under root, newest first (names start with a timestamp)."""
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if _is_run(p)), key=lambda p: p.name, reverse=True)


def _check_run(run_dir: Path) -> bool:
    if _is_run(run_dir):
        return True
    what = "does not exist" if not run_dir.exists() else "is not a NeuralMap run (no meta.json/graph.json/frames.ndjson)"
    print(f"{run_dir} {what}.", file=sys.stderr)
    return False


def _count_frames(run_dir: Path) -> int:
    """Number of recorded steps, counted from newlines without parsing the frames."""
    try:
        with open(run_dir / "frames.ndjson", "rb") as fh:
            return sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b""))
    except FileNotFoundError:
        return 0


def _cmd_serve(a) -> int:
    if a.run_dir:
        run_dir = Path(a.run_dir)
        if not _check_run(run_dir):
            return 1
    else:
        runs = _list_runs(Path(a.root))
        if not runs:
            print(f"No runs under {a.root}. Record one with `neuralmap demo chargpt` "
                  f"or `neuralmap.watch(model)`.", file=sys.stderr)
            return 1
        run_dir = runs[0]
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
    if not _check_run(Path(a.run_dir)):
        return 1
    for p in generate_report(Path(a.run_dir), Path(a.out) if a.out else None):
        print(p)
    return 0


def _cmd_demo(a) -> int:
    try:
        import torch
    except ImportError:
        print("Demos need PyTorch: pip install neuralmap[torch]", file=sys.stderr)
        return 1
    if a.device == "cuda" and not torch.cuda.is_available():
        print("--device cuda requested but CUDA is not available; use --device cpu.", file=sys.stderr)
        return 1
    if a.name == "chargpt":
        from .demos import chargpt as demo
    elif a.name == "mnist":
        from .demos import mnist as demo
    else:
        from .demos import cifar as demo
    kwargs = {} if a.steps is None else {"steps": a.steps}
    demo.run(every=a.every, device=a.device, serve=not a.no_serve, port=a.port,
             open_browser=a.open, keep_serving=a.keep_serving, **kwargs)
    return 0


def _cmd_synth(a) -> int:
    from .synth import synth_run
    kwargs = {} if a.steps is None else {"steps": a.steps}
    if a.neurons is not None:
        kwargs["neurons"] = a.neurons
    print(synth_run(Path(a.out_dir), every=a.every, **kwargs))
    return 0


def _cmd_runs(a) -> int:
    root = Path(a.root)
    if root.is_dir():
        for p in sorted(root.iterdir()):
            if p.is_dir() and not _is_run(p):
                print(f"skipping {p.name}: not a NeuralMap run", file=sys.stderr)
    runs = _list_runs(root)
    if not runs:
        print(f"no runs found under {root}")
    for p in runs:
        print(f"{p.name}  {_count_frames(p)} frames")
    return 0


def _cmd_run(a) -> int:
    import runpy
    from pathlib import Path

    script_path = Path(a.script).resolve()
    if not script_path.is_file():
        print(f"Error: script '{a.script}' not found.", file=sys.stderr)
        return 1

    from .auto import disable_auto_tracking, enable_auto_tracking
    enable_auto_tracking(
        open_browser=not a.no_browser,
        port=a.port,
        host=a.host,
        every=a.every,
    )

    old_argv = sys.argv
    script_args = list(a.script_args or [])
    if script_args[:1] == ["--"]:
        script_args.pop(0)
    sys.argv = [str(script_path)] + script_args
    sys.path.insert(0, str(script_path.parent))
    try:
        runpy.run_path(str(script_path), run_name="__main__")
        return 0
    except KeyboardInterrupt:
        print("\n[NeuralMap] Training stopped. Run recorded and preserved.", flush=True)
        return 0
    except Exception as exc:
        print(f"[NeuralMap] Error executing {a.script}: {exc}", file=sys.stderr)
        return 1
    finally:
        sys.argv = old_argv
        if sys.path and sys.path[0] == str(script_path.parent):
            sys.path.pop(0)
        disable_auto_tracking()



def _cmd_query(a) -> int:
    from .agent.tools import TOOLS
    if a.list_tools:
        for name, spec in TOOLS.items():
            print(f"{name}\t{spec['doc']}")
        return 0
    if a.run_dir:
        run_dir = Path(a.run_dir)
        if not _check_run(run_dir):
            return 1
    else:
        runs = _list_runs(Path(a.root))
        if not runs:
            print(f"No runs under {a.root}.", file=sys.stderr)
            return 1
        run_dir = runs[0]
    spec = TOOLS.get(a.tool)
    if spec is None:
        print(json.dumps({"error": f"unknown tool {a.tool!r}"}))
        return 2
    kwargs = {}
    try:
        for item in a.arg:
            key, value = item.split("=", 1)
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            kwargs[key] = value
        result = spec["function"](run_dir, **kwargs)
        print(json.dumps(result, allow_nan=False))
        return 2 if "error" in result else 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 2


def _cmd_ask(a) -> int:
    if a.run_dir:
        run_dir = Path(a.run_dir)
        if not _check_run(run_dir):
            return 1
    else:
        runs = _list_runs(Path(a.root))
        if not runs:
            print(json.dumps({"error": f"No runs under {a.root}."}))
            return 1
        run_dir = runs[0]
    try:
        from .agent.ask import ask
        print(json.dumps(ask(a.question, run_dir, model=a.model, effort=a.effort), allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="neuralmap", description="A live 3D brain atlas of neural networks.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="serve a recorded run in the atlas")
    p.add_argument("run_dir", nargs="?")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7070)
    p.add_argument("--token")
    p.add_argument("--root", default=str(DEFAULT_ROOT), help="where to look for the newest run")
    p.add_argument("--open", action="store_true")
    p.set_defaults(fn=_cmd_serve)

    p = sub.add_parser("report", help="render figures and atlas.md for a run")
    p.add_argument("run_dir")
    p.add_argument("--out")
    p.set_defaults(fn=_cmd_report)

    p = sub.add_parser("demo", help="train a demo model with the atlas attached")
    p.add_argument("name", choices=["chargpt", "mnist", "cifar"])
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
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--neurons", type=int, help="also write a synthetic neuron census of about N neurons")
    p.set_defaults(fn=_cmd_synth)

    p = sub.add_parser("query", help="query a recorded run")
    p.add_argument("tool", nargs="?")
    p.add_argument("--run", dest="run_dir")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--arg", action="append", default=[])
    p.add_argument("--list", dest="list_tools", action="store_true")
    p.set_defaults(fn=_cmd_query)

    p = sub.add_parser("ask", help="ask an evidence-grounded question about a recorded run")
    p.add_argument("question")
    p.add_argument("--run", dest="run_dir")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    p.set_defaults(fn=_cmd_ask)

    p = sub.add_parser("runs", help="list recorded runs, newest first")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.set_defaults(fn=_cmd_runs)

    p = sub.add_parser("run", help="zero-code launcher: run any PyTorch training script with live NeuralMap atlas")
    p.add_argument("script", help="path to Python training script")
    p.add_argument("--every", type=int, default=10, help="sample every N steps (default 10)")
    p.add_argument("--port", type=int, default=7070, help="HTTP server port")
    p.add_argument("--host", default="127.0.0.1", help="HTTP server host")
    p.add_argument("--no-browser", action="store_true", help="do not open browser automatically")
    p.add_argument("script_args", nargs=argparse.REMAINDER, help="arguments passed to the training script")
    p.set_defaults(fn=_cmd_run)

    a = ap.parse_args(argv)
    return a.fn(a)
