"""Layout engine: rsvd, landmark stress layout, trimmed Procrustes, clusters, diagnostics."""
import os
import time

import numpy as np
import pytest

from neuralmap.census.layout import (
    kmeans, landmark_layout, match_clusters, neuron_key, procrustes_align, rsvd, run_layout,
    silhouette_by_cluster, trustworthiness, zscore_rows,
)


def _pairwise(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64)
    return np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2)


def _ari(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of two labelings (Hubert and Arabie)."""
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)

    def pairs(x):
        return float((x * (x - 1) / 2).sum())

    index = pairs(table)
    rows, cols, total = pairs(table.sum(1)), pairs(table.sum(0)), pairs(np.array([len(a)]))
    expected = rows * cols / total
    return (index - expected) / (0.5 * (rows + cols) - expected)


def _blobs(n_per=2000, dims=32, seed=4):
    """Three well-separated Gaussian blobs in `dims`-d, each elongated along 2 random axes."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(3, dims))
    centers *= 12.0 / np.linalg.norm(centers, axis=1, keepdims=True)
    truth = np.repeat(np.arange(3), n_per)
    E = centers[truth] + 0.05 * rng.normal(size=(3 * n_per, dims))
    for c in range(3):
        axes = np.linalg.qr(rng.normal(size=(dims, 2)))[0].T
        E[truth == c] += rng.normal(size=(n_per, 2)) @ axes
    return E.astype(np.float32), truth


def test_zscore_rows_flags_constant_rows():
    F = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0], [0.0, 0.0, 0.0]])
    Z, constant = zscore_rows(F)
    assert Z.dtype == np.float32
    assert constant.tolist() == [False, True, True]
    np.testing.assert_allclose(Z[0], [-1.2247449, 0.0, 1.2247449], rtol=1e-6)
    assert not Z[1:].any()


def test_rsvd_reconstructs_rank5_matrix():
    rng = np.random.default_rng(4)
    x = (rng.normal(size=(300, 5)) @ rng.normal(size=(5, 48))).astype(np.float32)
    E = rsvd(x, k=5, seed=3)
    assert E.shape == (300, 5) and E.dtype == np.float32
    recon = E @ np.linalg.lstsq(E, x, rcond=None)[0]
    assert np.linalg.norm(x - recon) / np.linalg.norm(x) < 1e-3
    # E = U·Σ: its singular values are those of x
    np.testing.assert_allclose(np.linalg.svd(E, compute_uv=False),
                               np.linalg.svd(x, compute_uv=False)[:5], rtol=1e-3)


def test_rsvd_embedding_preserves_projected_distances():
    rng = np.random.default_rng(7)
    spectrum = 0.6 ** np.arange(40)
    Z = (rng.normal(size=(400, 40)) * spectrum) @ np.linalg.qr(rng.normal(size=(40, 40)))[0]
    E = rsvd(Z, k=8, seed=1)
    vt = np.linalg.svd(Z, full_matrices=False)[2]
    projected = Z @ vt[:8].T
    d_e, d_p = _pairwise(E), _pairwise(projected)
    assert np.abs(d_e - d_p).max() / d_p.max() < 1e-3


def test_rsvd_pads_to_k_columns_when_fingerprint_is_narrow():
    rng = np.random.default_rng(0)
    E = rsvd(rng.normal(size=(50, 6)), k=32)
    assert E.shape == (50, 32)
    assert not E[:, 6:].any()


def test_trustworthiness_bounds():
    rng = np.random.default_rng(2)
    E = rng.normal(size=(800, 3))
    assert trustworthiness(E, E, k=10) == pytest.approx(1.0)
    assert trustworthiness(E, rng.normal(size=(800, 3)), k=10) < 0.7


def test_landmark_layout_keeps_blobs_separable():
    E, truth = _blobs()
    X = landmark_layout(E, seed=3)
    assert X.shape == (6000, 3) and X.dtype == np.float32 and np.isfinite(X).all()
    assert trustworthiness(E, X, k=10) >= 0.9
    labels, _ = kmeans(X, 3, seed=0)
    assert _ari(truth, labels) >= 0.95


def test_procrustes_recovers_similarity_with_outliers():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 3))
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q[:, 0] *= -1  # include a reflection
    Y = 2.7 * X @ q + np.array([2.0, -3.0, 1.0])
    Y[-30:] += rng.normal(0, 30, (30, 3))
    got, diag = procrustes_align(X, Y, np.ones(300, bool))
    assert np.sqrt(np.mean(np.sum((got[:270] - Y[:270]) ** 2, axis=1))) < 1e-3
    assert diag["rms"] < 1e-3
    assert diag["excluded_frac"] == pytest.approx(0.10)
    assert diag["residual"][270:].min() > 1.0


def test_procrustes_aligns_on_shared_pairs_and_transforms_the_rest():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 3))
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    t = np.array([1.0, 0.5, -2.0])
    # previous census: 150 of the current neurons in shuffled order, plus 40 that no longer exist
    cur_rows = rng.permutation(200)[:150]
    Y_prev = np.vstack([0.5 * X[cur_rows] @ q + t, rng.normal(size=(40, 3))])
    pairs = np.column_stack([cur_rows, np.arange(150)])
    got, diag = procrustes_align(X, Y_prev, pairs)
    np.testing.assert_allclose(got, 0.5 * X @ q + t, atol=1e-4)  # non-shared rows transformed too
    shared = np.zeros(200, bool)
    shared[cur_rows] = True
    assert np.isnan(diag["residual"][~shared]).all()
    assert np.isfinite(diag["residual"][shared]).all()


def test_match_clusters_keeps_ids_under_permutation():
    prev = np.array([10, 10, 11, 11, 12, 12])
    now = np.array([2, 2, 0, 0, 1, 1])
    ids, stability = match_clusters(prev, now, [10, 11, 12])
    assert ids.tolist() == [10, 10, 11, 11, 12, 12]
    assert stability == {10: 1.0, 11: 1.0, 12: 1.0}


def test_match_clusters_new_cluster_gets_fresh_id():
    prev = np.array([3, 3, 3, 5, 5, -1, -1])   # -1: neuron absent from the previous census
    now = np.array([0, 0, 0, 1, 1, 2, 2])
    ids, stability = match_clusters(prev, now, [3, 5])
    assert ids.tolist() == [3, 3, 3, 5, 5, 6, 6]
    assert stability[6] == 0.0


def test_silhouette_by_cluster_range_and_separation():
    E, truth = _blobs(n_per=600)
    sil = silhouette_by_cluster(E, truth, sample=2000, seed=0)
    assert set(sil) == {0, 1, 2}
    assert all(0.5 < v <= 1.0 for v in sil.values())
    rng = np.random.default_rng(0)
    noise = silhouette_by_cluster(E, rng.integers(0, 3, len(E)), sample=2000, seed=0)
    assert all(-1.0 <= v < 0.1 for v in noise.values())


def _fingerprints(n=600, p=40, seed=9):
    """Six noisy response groups (k-means uses k = 6 at this N, so clusters are well defined)."""
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, 6, n)
    return (rng.normal(size=(6, p))[groups] + 0.3 * rng.normal(size=(n, p))).astype(np.float32)


def test_run_layout_deterministic():
    F = _fingerprints()
    a, b = run_layout(F, None, seed=12), run_layout(F, None, seed=12)
    for name in ("pos", "pos_raw", "cluster", "e8"):
        assert np.array_equal(a[name], b[name]), name
    assert a["e8"].dtype == np.float16 and a["e8"].shape == (600, 8)
    assert a["ids"].tolist() == list(range(600))
    assert 6 <= len(a["clusters"]) <= 32
    for c in a["clusters"]:
        assert -1.0 <= c["silhouette"] <= 1.0
        assert c["stability"] is None  # first census: undefined
    assert 0.0 <= a["diagnostics"]["trustworthiness"] <= 1.0


def test_run_layout_places_constant_rows_on_outer_shell():
    F = _fingerprints()
    F[:12] = 1.0
    out = run_layout(F, None, seed=0)
    assert out["constant"][:12].all() and not out["constant"][12:].any()
    pos = out["pos"]
    center = pos[12:].mean(0)
    radii = np.linalg.norm(pos - center, axis=1)
    np.testing.assert_allclose(radii[:12], 1.1 * radii[12:].max(), rtol=1e-4)
    directions = (pos[:12] - center) / radii[:12, None]
    gram = directions @ directions.T
    assert gram[~np.eye(12, dtype=bool)].max() < 0.95  # spread over the sphere, not a ring
    assert np.ptp(directions[:, 2]) > 1.0


def test_run_layout_aligns_on_shared_ids_with_different_n():
    F = _fingerprints(n=700)
    keys = neuron_key(np.repeat([0, 1], 350), np.tile(np.arange(350), 2))
    prev = run_layout(F[:600], None, seed=0, ids=keys[:600])
    # next census: 100 neurons dropped, 100 new ones, rows reordered
    order = np.random.default_rng(1).permutation(np.arange(100, 700))
    cur = run_layout(F[order], prev, seed=1, ids=keys[order])
    assert cur["ids"].tolist() == keys[order].tolist()
    shared = order < 600
    assert cur["diagnostics"]["n_shared"] == int(shared.sum())
    assert np.isnan(cur["residual"][~shared]).all()
    prev_pos = prev["pos"][order[shared]]
    scale = np.sqrt(np.mean(np.sum((prev_pos - prev_pos.mean(0)) ** 2, axis=1)))
    assert cur["diagnostics"]["alignment_rms"] < 0.2 * scale
    # persistent cluster ids: most shared neurons keep the id they had
    assert np.mean(cur["cluster"][shared] == prev["cluster"][order[shared]]) > 0.8
    assert all(c["stability"] is None or 0.0 <= c["stability"] <= 1.0 for c in cur["clusters"])


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("NM_SLOW") != "1", reason="set NM_SLOW=1")
def test_run_layout_100k_under_60s():
    rng = np.random.default_rng(1)
    F = (rng.normal(size=(64, 64))[rng.integers(0, 64, 100_000)]
         + rng.normal(size=(100_000, 64))).astype(np.float32)
    t0 = time.perf_counter()
    out = run_layout(F, None, seed=1)
    elapsed = time.perf_counter() - t0
    print(f"\n100K x 64 run_layout: {elapsed:.1f} s, trustworthiness "
          f"{out['diagnostics']['trustworthiness']:.3f}, timings {out['timings']}")
    assert out["pos"].shape == (100_000, 3)
    assert elapsed < 60
