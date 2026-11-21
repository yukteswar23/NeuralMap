"""Census storage: little-endian binary arrays plus JSON, one directory per census.

Layout of a run directory::

    census/index.json          {"format": 1, "provenance": {...}, "censuses": [entry, ...]}
    census/<k>/meta.json       CensusMeta fields plus k and the present array names
    census/<k>/<name>.bin      raw little-endian array, row-major (N, cols)

A census is written into ``census/.tmp-<k>`` and renamed into place before
index.json is replaced, so a crash leaves index.json pointing only at complete
censuses; leftover tmp directories are ignored by readers and swept by writers.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FORMAT = 1

# name -> (numpy dtype string, columns). Byte layout is spec section 4.
ARRAYS: dict[str, tuple[str, int]] = {
    "pos": ("<f2", 3),
    "pos_raw": ("<f2", 3),
    "metrics": ("<f2", 4),
    "flags": ("u1", 1),
    "layer": ("<u2", 1),
    "cluster": ("<u2", 1),
    "index": ("<u4", 1),
    "top": ("<u2", 3),
    "topv": ("<f2", 3),
    "box": ("<u2", 12),
    "in_id": ("<u4", 3),
    "in_s": ("<f2", 3),
    "out_id": ("<u4", 3),
    "out_s": ("<f2", 3),
    "e8": ("<f2", 8),
}
OPTIONAL = frozenset({"box", "e8", "in_id", "in_s", "out_id", "out_s"})

FLAG_SILENT, FLAG_CONSTANT, FLAG_GRAD_STALE, FLAG_NO_SUPPORT = 1, 2, 4, 8
METRIC_COLS = ("mean_abs", "grad", "sat", "residual")

_TMP = ".tmp-"
_RETRIES = 10


@dataclass
class CensusMeta:
    step: int
    n: int
    layers: list[dict]  # [{id, n, offset, kind, censused, reason}]
    clusters: list[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)


def byte_size(n: int, has_box: bool = True) -> int:
    """Bytes of the binary arrays of one census of n neurons (all optional arrays present)."""
    per = sum(np.dtype(dt).itemsize * cols for name, (dt, cols) in ARRAYS.items()
              if has_box or name != "box")
    return n * per


def _rename_dir(src: Path, dst: Path) -> None:
    os.replace(src, dst)


def _replace_file(src: Path, dst: Path) -> None:
    for i in range(_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # Windows: target open in another thread
            if i == _RETRIES - 1:
                raise
            time.sleep(0.02)


def _read_index(root: Path) -> dict:
    path = root / "index.json"
    if not path.is_file():
        return {"format": FORMAT, "provenance": {}, "censuses": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _validate(meta: CensusMeta, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    unknown = set(arrays) - set(ARRAYS)
    if unknown:
        raise ValueError(f"unknown census arrays: {sorted(unknown)}")
    missing = set(ARRAYS) - OPTIONAL - set(arrays)
    if missing:
        raise ValueError(f"missing required census arrays: {sorted(missing)}")
    out = {}
    for name, a in arrays.items():
        dt, cols = ARRAYS[name]
        a = np.asarray(a)
        if a.dtype != np.dtype(dt):
            raise ValueError(f"{name}: dtype {a.dtype.str}, expected {dt}")
        if cols == 1 and a.ndim == 1:
            a = a.reshape(-1, 1)
        if a.shape != (meta.n, cols):
            raise ValueError(f"{name}: shape {a.shape}, expected {(meta.n, cols)}")
        out[name] = np.ascontiguousarray(a)
    return out


def _thin(entries: list[dict], cap: int) -> list[dict]:
    """Drop interior censuses until len <= cap, always keeping the first and last.

    Each drop removes the interior census closest (by step) to its predecessor,
    the later one on ties, which keeps the survivors roughly evenly spaced.
    """
    entries = list(entries)
    while len(entries) > max(cap, 2):
        gaps = [(entries[i]["step"] - entries[i - 1]["step"], -i) for i in range(1, len(entries) - 1)]
        _, neg_i = min(gaps)
        del entries[-neg_i]
    return entries


class CensusWriter:
    def __init__(self, run_dir: Path, cap: int = 20):
        self.root = Path(run_dir) / "census"
        self.cap = cap

    def _sweep(self, keep: set[str]) -> None:
        """Remove tmp leftovers and census dirs not listed in the index."""
        for p in self.root.iterdir():
            if p.is_dir() and p.name not in keep:
                shutil.rmtree(p, ignore_errors=True)  # open memmaps on Windows: retried next write

    def write(self, meta: CensusMeta, arrays: dict[str, np.ndarray]) -> int:
        arrays = _validate(meta, arrays)
        self.root.mkdir(parents=True, exist_ok=True)
        index = _read_index(self.root)
        entries = index["censuses"]
        self._sweep({str(e["k"]) for e in entries})
        k = max((e["k"] for e in entries), default=-1) + 1

        tmp = self.root / f"{_TMP}{k}"
        tmp.mkdir()
        names = [n for n in ARRAYS if n in arrays]
        for name in names:
            (tmp / f"{name}.bin").write_bytes(arrays[name].tobytes())
        info = asdict(meta) | {"k": k, "arrays": names}
        (tmp / "meta.json").write_text(json.dumps(info, allow_nan=False), encoding="utf-8")
        _rename_dir(tmp, self.root / str(k))

        entries.append({"step": meta.step, "k": k, "n": meta.n, "path": f"census/{k}",
                        "arrays": names, "diagnostics": meta.diagnostics, "timings": meta.timings})
        kept = _thin(entries, self.cap)
        index.update(format=FORMAT, provenance=meta.provenance, censuses=kept)
        tmp_index = self.root / "index.json.tmp"
        tmp_index.write_text(json.dumps(index, allow_nan=False), encoding="utf-8")
        _replace_file(tmp_index, self.root / "index.json")
        self._sweep({str(e["k"]) for e in kept})
        return k


class CensusReader:
    def __init__(self, run_dir: Path):
        self.root = Path(run_dir) / "census"

    def _entry(self, k: int) -> dict:
        for e in self.index():
            if e["k"] == k:
                return e
        raise KeyError(f"no census {k}")

    def index(self) -> list[dict]:
        return _read_index(self.root)["censuses"]

    def meta(self, k: int) -> dict:
        self._entry(k)
        return json.loads((self.root / str(k) / "meta.json").read_text(encoding="utf-8"))

    def _path(self, k: int, name: str) -> tuple[Path, dict]:
        e = self._entry(k)
        if name not in e["arrays"]:
            raise KeyError(f"census {k} has no array {name!r}")
        return self.root / str(k) / f"{name}.bin", e

    def array(self, k: int, name: str) -> np.ndarray:
        path, e = self._path(k, name)
        dt, cols = ARRAYS[name]
        return np.memmap(path, dtype=np.dtype(dt), mode="r", shape=(e["n"], cols))

    def raw_bytes(self, k: int, name: str) -> bytes:
        path, _ = self._path(k, name)
        return path.read_bytes()
