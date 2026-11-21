import json

import numpy as np
import pytest

from neuralmap.census import (
    ARRAYS, FLAG_CONSTANT, FLAG_GRAD_STALE, FLAG_NO_SUPPORT, FLAG_SILENT,
    CensusMeta, CensusReader, CensusWriter,
)
from neuralmap.census import schema
from neuralmap.census.schema import METRIC_COLS, byte_size

N = 1000

EXPECTED = {
    "pos": ("<f2", 3), "pos_raw": ("<f2", 3), "metrics": ("<f2", 4), "flags": ("u1", 1),
    "layer": ("<u2", 1), "cluster": ("<u2", 1), "index": ("<u4", 1), "top": ("<u2", 3),
    "topv": ("<f2", 3), "box": ("<u2", 12), "in_id": ("<u4", 3), "in_s": ("<f2", 3),
    "out_id": ("<u4", 3), "out_s": ("<f2", 3), "e8": ("<f2", 8),
}


def make_arrays(n=N, seed=0, skip=()):
    rng = np.random.default_rng(seed)
    out = {}
    for name, (dt, cols) in ARRAYS.items():
        if name in skip:
            continue
        dtype = np.dtype(dt)
        if dtype.kind == "f":
            a = rng.standard_normal((n, cols)).astype(dtype)
        else:
            a = rng.integers(0, np.iinfo(dtype).max, size=(n, cols), dtype=dtype)
        out[name] = a
    return out


def make_meta(step, n=N):
    return CensusMeta(step=step, n=n,
                      layers=[{"id": "fc", "n": n, "offset": 0, "kind": "Linear",
                               "censused": True, "reason": None}],
                      clusters=[{"id": 0, "size": n}], diagnostics={"trust": 0.9},
                      timings={"forward": 0.1}, provenance={"seed": 0})


def test_arrays_contract():
    assert ARRAYS == EXPECTED
    assert (FLAG_SILENT, FLAG_CONSTANT, FLAG_GRAD_STALE, FLAG_NO_SUPPORT) == (1, 2, 4, 8)
    assert METRIC_COLS == ("mean_abs", "grad", "sat", "residual")


def test_round_trip_all_arrays(tmp_path):
    arrays = make_arrays()
    k = CensusWriter(tmp_path).write(make_meta(100), arrays)
    assert k == 0
    r = CensusReader(tmp_path)
    for name, (dt, cols) in ARRAYS.items():
        f = tmp_path / "census" / str(k) / f"{name}.bin"
        assert f.is_file() and f.stat().st_size == N * cols * np.dtype(dt).itemsize
        a = r.array(k, name)
        assert a.dtype == np.dtype(dt) and a.shape == (N, cols)
        np.testing.assert_array_equal(a, arrays[name])
        assert r.raw_bytes(k, name) == arrays[name].tobytes()
    [entry] = r.index()
    assert entry["step"] == 100 and entry["k"] == 0 and entry["n"] == N
    assert entry["path"] == "census/0"
    assert entry["diagnostics"] == {"trust": 0.9} and entry["timings"] == {"forward": 0.1}
    assert sorted(entry["arrays"]) == sorted(ARRAYS)
    m = r.meta(0)
    assert m["step"] == 100 and m["layers"][0]["id"] == "fc" and m["provenance"] == {"seed": 0}


def test_one_column_arrays_accept_1d(tmp_path):
    arrays = make_arrays()
    arrays["flags"] = arrays["flags"].ravel()
    k = CensusWriter(tmp_path).write(make_meta(1), arrays)
    assert CensusReader(tmp_path).array(k, "flags").shape == (N, 1)


def test_optional_arrays_absent(tmp_path):
    opt = ("box", "e8", "in_id", "in_s", "out_id", "out_s")
    k = CensusWriter(tmp_path).write(make_meta(1), make_arrays(skip=opt))
    r = CensusReader(tmp_path)
    assert set(r.index()[0]["arrays"]) == set(ARRAYS) - set(opt)
    for name in opt:
        assert not (tmp_path / "census" / str(k) / f"{name}.bin").exists()
        with pytest.raises(KeyError):
            r.array(k, name)
        with pytest.raises(KeyError):
            r.raw_bytes(k, name)


@pytest.mark.parametrize("mutate", [
    lambda a: a.__setitem__("pos", a["pos"].astype(np.float32)),       # wrong dtype
    lambda a: a.__setitem__("index", a["index"].astype(">u4")),         # big-endian
    lambda a: a.__setitem__("metrics", a["metrics"][:, :3]),            # wrong cols
    lambda a: a.__setitem__("layer", a["layer"][:-1]),                  # wrong n
    lambda a: a.__setitem__("bogus", a["pos"]),                         # unknown name
    lambda a: a.pop("pos"),                                             # required missing
])
def test_invalid_arrays_raise(tmp_path, mutate):
    arrays = make_arrays()
    mutate(arrays)
    with pytest.raises(ValueError):
        CensusWriter(tmp_path).write(make_meta(1), arrays)
    assert CensusReader(tmp_path).index() == []


def test_byte_budget():
    assert byte_size(100_000) <= 11.7e6
    assert byte_size(100_000) == 100_000 * 117
    assert byte_size(100_000, has_box=False) == 100_000 * (117 - 24)


def test_cap_thinning_even(tmp_path):
    w = CensusWriter(tmp_path, cap=3)
    arrays = make_arrays(n=10)
    for s in range(7):
        w.write(make_meta(s * 10, n=10), arrays)
    r = CensusReader(tmp_path)
    assert [e["step"] for e in r.index()] == [0, 30, 60]
    kept = sorted(int(p.name) for p in (tmp_path / "census").iterdir() if p.is_dir())
    assert kept == [e["k"] for e in r.index()] == [0, 3, 6]


def test_cap_thinning_stays_spread(tmp_path):
    w = CensusWriter(tmp_path, cap=5)
    arrays = make_arrays(n=4)
    for s in range(40):
        w.write(make_meta(s, n=4), arrays)
    steps = [e["step"] for e in CensusReader(tmp_path).index()]
    assert len(steps) == 5 and steps[0] == 0 and steps[-1] == 39
    gaps = np.diff(steps)
    assert gaps.max() <= 2 * 39 / 4


def test_writer_resumes_numbering(tmp_path):
    CensusWriter(tmp_path).write(make_meta(1, n=5), make_arrays(n=5))
    k = CensusWriter(tmp_path).write(make_meta(2, n=5), make_arrays(n=5))
    assert k == 1
    assert [e["k"] for e in CensusReader(tmp_path).index()] == [0, 1]


def test_crash_between_write_and_rename(tmp_path, monkeypatch):
    w = CensusWriter(tmp_path)
    w.write(make_meta(1, n=8), make_arrays(n=8))

    def boom(src, dst):
        raise OSError("simulated crash")

    monkeypatch.setattr(schema, "_rename_dir", boom)
    with pytest.raises(OSError):
        w.write(make_meta(2, n=8), make_arrays(n=8))
    monkeypatch.undo()

    leftovers = [p.name for p in (tmp_path / "census").iterdir() if p.name.startswith(".tmp")]
    assert leftovers  # the half-written census is still on disk
    json.loads((tmp_path / "census" / "index.json").read_text(encoding="utf-8"))
    r = CensusReader(tmp_path)
    assert [e["step"] for e in r.index()] == [1]
    with pytest.raises(KeyError):
        r.meta(1)

    k = CensusWriter(tmp_path).write(make_meta(3, n=8), make_arrays(n=8))
    assert [e["step"] for e in CensusReader(tmp_path).index()] == [1, 3]
    assert (tmp_path / "census" / str(k) / "pos.bin").is_file()
    assert not [p for p in (tmp_path / "census").iterdir() if p.name.startswith(".tmp")]


def test_reader_without_census(tmp_path):
    r = CensusReader(tmp_path)
    assert r.index() == []
    with pytest.raises(KeyError):
        r.meta(0)
