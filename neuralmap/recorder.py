"""Run persistence: Recorder writes a run directory, RunReader reads it incrementally."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from .protocol import Frame, Graph, to_dict

log = logging.getLogger("neuralmap")
_RETRIES = 10
_RETRY_SLEEP = 0.02


def default_run_dir(name: str, root: Path | str = ".neuralmap/runs") -> Path:
    root = Path(root)
    base = f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    root.mkdir(parents=True, exist_ok=True)
    path, n = root / base, 1
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            n += 1
            path = root / f"{base}-{n}"


def _replace(src: Path, dst: Path) -> None:
    for i in range(_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # Windows: target open in another thread
            if i == _RETRIES - 1:
                raise
            time.sleep(_RETRY_SLEEP)


class Recorder:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._frames = open(self.run_dir / "frames.ndjson", "ab")
        self._lock = threading.Lock()

    def _write_json(self, name: str, obj: dict) -> None:
        data = json.dumps(obj, allow_nan=False).encode("utf-8")
        with self._lock:
            tmp = self.run_dir / (name + ".tmp")
            try:
                tmp.write_bytes(data)
                _replace(tmp, self.run_dir / name)
            finally:
                tmp.unlink(missing_ok=True)

    def write_meta(self, meta: dict) -> None:
        self._write_json("meta.json", meta)

    def write_graph(self, graph: Graph) -> None:
        self._write_json("graph.json", to_dict(graph))

    def write_frame(self, frame: Frame | dict) -> None:
        d = frame if isinstance(frame, dict) else to_dict(frame)
        line = json.dumps(d, allow_nan=False).encode("utf-8") + b"\n"
        with self._lock:
            self._frames.write(line)
            self._frames.flush()

    def write_topk(self, topk: dict) -> None:
        self._write_json("topk.json", topk)

    def write_roles(self, roles: dict) -> None:
        self._write_json("roles.json", roles)

    def close(self) -> None:
        with self._lock:
            if not self._frames.closed:
                self._frames.close()


class RunReader:
    live = False

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self._lock = threading.Lock()
        self._frames: list[dict] = []
        self._offset = 0

    def _load(self, name: str, default):
        p = self.run_dir / name
        for _ in range(_RETRIES):
            try:
                return json.loads(p.read_bytes().decode("utf-8"))
            except FileNotFoundError:
                return default
            except (PermissionError, json.JSONDecodeError):
                time.sleep(_RETRY_SLEEP)
        log.warning("could not read %s after %d attempts", p, _RETRIES)
        return default

    def get_meta(self) -> dict:
        return self._load("meta.json", {})

    def get_graph(self) -> dict | None:
        return self._load("graph.json", None)

    def get_topk(self) -> dict:
        return self._load("topk.json", {})

    def get_roles(self) -> dict:
        return self._load("roles.json", {})

    def get_frames(self, start: int = 0) -> list[dict]:
        start = max(start, 0)
        with self._lock:
            try:
                with open(self.run_dir / "frames.ndjson", "rb") as fh:
                    size = fh.seek(0, os.SEEK_END)
                    if size < self._offset:  # truncated/rewritten: start over
                        self._frames, self._offset = [], 0
                    fh.seek(self._offset)
                    chunk = fh.read()
            except FileNotFoundError:
                return self._frames[start:]
            end = chunk.rfind(b"\n") + 1  # drop trailing partial line
            new = []
            for line in chunk[:end].splitlines():
                if not line.strip():
                    continue
                try:
                    new.append(json.loads(line))
                except ValueError:
                    log.warning("skipping malformed line in %s", self.run_dir / "frames.ndjson")
            self._frames.extend(new)
            self._offset += end
            return self._frames[start:]
