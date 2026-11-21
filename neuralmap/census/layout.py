"""Census layout engine (numpy only): fingerprints -> 3-D neuron coordinates and clusters.

Pipeline (spec section 4):

1. ``zscore_rows``: z-score each fingerprint row; constant rows are flagged.
2. ``rsvd``: seeded randomized SVD -> 32-d embedding E32 = U·Σ (distances preserved on the
   top-32 subspace).
3. ``landmark_layout``: seeded landmarks, stress majorisation (SMACOF / Guttman transform) of
   the landmarks in 3-D with extra weight on each landmark's k nearest neighbours, every other
   neuron placed at the distance-weighted mean of its nearest landmarks plus small seeded jitter.
4. ``procrustes_align``: trimmed similarity Procrustes onto the previous census, fitted on the
   neurons present in both (matched by canonical id) and applied to every neuron.
5. ``kmeans`` + ``match_clusters``: provisional clusters on E32 with ids kept across censuses
   by Hungarian assignment on member overlap; ``silhouette_by_cluster`` per cluster.
6. ``trustworthiness`` of the 3-D layout relative to E32.

Everything is seeded and deterministic for a fixed seed. Peak memory at N = 100 000 and
4 096 landmarks is a few (m, m) float32 buffers (64 MB each) plus the (N, P) fingerprints.
"""
from __future__ import annotations

import time

import numpy as np

N_EMBED = 32          # E32 width
N_E8 = 8              # stored co-firing embedding width
SHELL_FACTOR = 1.1    # constant rows sit on a sphere 1.1 x the max radius of the others
_CHUNK = 2048         # rows per block when scanning (N, m) distance blocks
_EPS = 1e-12


def neuron_key(layer, index) -> np.ndarray:
    """Canonical int64 key of neuron `index` in layer number `layer`: layer * 2**32 + index."""
    return np.asarray(layer, np.int64) * (1 << 32) + np.asarray(index, np.int64)


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances (len(a), len(b)) by the Gram trick, clipped at 0."""
    d = a @ b.T
    d *= -2
    d += np.einsum("ij,ij->i", a, a)[:, None]
    d += np.einsum("ij,ij->i", b, b)[None, :]
    np.maximum(d, 0, out=d)
    return d


# --------------------------------------------------------------------------- embedding

def zscore_rows(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z-score each row of F. Returns (Z float32, constant mask); constant rows of Z are 0."""
    F = np.asarray(F, np.float32)
    mean = F.mean(axis=1, keepdims=True, dtype=np.float64)
    std = F.std(axis=1, keepdims=True, dtype=np.float64)
    constant = std[:, 0] <= 1e-6 * np.maximum(1.0, np.abs(mean[:, 0]))
    safe = np.where(constant[:, None], 1.0, std)
    Z = ((F - mean) / safe).astype(np.float32)
    Z[constant] = 0
    return Z, constant


def rsvd(Z, k=32, seed=0, oversample=10, iters=2) -> np.ndarray:
    """Seeded randomized SVD embedding E = U_k·Σ_k = Z·V_k, shape (N, k) float32.

    Pairwise distances of E equal those of Z projected onto its top-k right singular subspace.
    If Z has fewer than k columns (or rows) the missing columns are zero.
    """
    Z = np.asarray(Z, np.float32)
    n, p = Z.shape
    rank = min(k, n, p)
    width = min(n, p, rank + oversample)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((p, width)).astype(np.float32)

    Q = np.linalg.qr((Z @ omega).astype(np.float64))[0]
    for _ in range(iters):  # subspace (power) iterations, re-orthonormalised each half-step
        W = np.linalg.qr((Z.T @ Q.astype(np.float32)).astype(np.float64))[0]
        Q = np.linalg.qr((Z @ W.astype(np.float32)).astype(np.float64))[0]
    B = (Q.T.astype(np.float32) @ Z).astype(np.float64)          # (width, p)
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    E = np.zeros((n, k), np.float32)
    E[:, :rank] = Q @ (u[:, :rank] * s[:rank])
    return E


# --------------------------------------------------------------------------- 3-D layout

def smacof(D: np.ndarray, X: np.ndarray, max_iter: int = 300, tol: float = 1e-5) -> tuple[np.ndarray, int]:
    """Unweighted stress majorisation (SMACOF) of X (m, dims) towards target distances D (m, m).

    Each sweep is the Guttman transform X <- B(X)·X / m with b_ij = -d_ij / c_ij (i != j) and
    b_ii = sum_j d_ij / c_ij. Current distances c come from the Gram trick as one rank-(dims+2)
    product [x, |x|^2, 1]·[-2x, 1, |x|^2]^T written into a single reused (m, m) float32 buffer,
    so no (m, m, dims) temporaries exist. Raw stress sum_ij (d_ij - c_ij)^2 is obtained without
    another pass, from sum d^2 (once), sum c^2 = 2m·sum|x|^2 (centred X) and
    sum d·c = 2·tr(X^T B X). Stops when stress falls by less than `tol` (relative) in one sweep.
    Returns (X, sweeps run).
    """
    m, dims = X.shape
    X = np.asarray(X, np.float64)
    X = X - X.mean(axis=0)
    d_sq = sum(float(np.einsum("ij,ij->", D[s:s + _CHUNK], D[s:s + _CHUNK], dtype=np.float64))
               for s in range(0, m, _CHUNK))
    C = np.empty_like(D)
    left = np.empty((m, dims + 2), np.float32)
    right = np.empty((m, dims + 2), np.float32)
    prev_stress = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        sq = np.einsum("ij,ij->i", X, X)
        left[:, :dims], left[:, dims], left[:, dims + 1] = X, sq, 1
        right[:, :dims], right[:, dims], right[:, dims + 1] = -2 * X, 1, sq
        np.matmul(left, right.T, out=C)                      # squared current distances
        np.maximum(C, _EPS, out=C)
        np.sqrt(C, out=C)
        np.divide(D, C, out=C)                               # ratio r_ij = d_ij / c_ij
        np.fill_diagonal(C, 0)
        left[:, dims] = 1
        r = (C @ left[:, :dims + 1]).astype(np.float64)      # [sum_j r_ij x_j, sum_j r_ij]
        bx = r[:, dims:] * X - r[:, :dims]                   # B(X)·X

        stress = d_sq + 2 * m * sq.sum() - 4 * float(np.sum(X * bx))
        if prev_stress - stress <= tol * max(stress, _EPS):
            break
        prev_stress = stress
        X = bx / m
        X -= X.mean(axis=0)
    return X.astype(np.float32), it


def landmark_layout(E, n_landmarks=4096, k=15, place_k=8, seed=0, dims=3,
                    max_iter=300, tol=1e-5) -> np.ndarray:
    """3-D coordinates (N, dims) float32 for embedding rows E (N, d).

    Landmarks: `n_landmarks` rows chosen with a seeded RNG (all rows if N is smaller). Their exact
    distances in E are laid out by SMACOF, initialised with classical MDS (= PCA of the
    landmarks, since the distances are Euclidean). Other rows go to the inverse-distance-weighted
    mean of their `place_k` nearest landmarks plus seeded Gaussian jitter with standard deviation
    2 % of the median 3-D distance between each landmark and its `k` exact nearest landmarks in E
    (the local scale of the layout). Weighting the stress towards the kNN pairs was
    measured to lower trustworthiness (0.90 -> 0.83 at weight 20 on a 64-group mixture), so the
    stress is unweighted.
    """
    E = np.asarray(E, np.float32)
    n = len(E)
    rng = np.random.default_rng(seed)
    m = min(n, n_landmarks)
    idx = np.sort(rng.choice(n, m, replace=False)) if m < n else np.arange(n)
    L = E[idx]
    if m <= dims:
        out = np.zeros((n, dims), np.float32)
        out[:, :min(dims, E.shape[1])] = E[:, :dims]
        return out

    D = _sq_dists(L, L)
    np.sqrt(D, out=D)
    np.fill_diagonal(D, np.inf)
    kk = min(k, m - 1)
    nn = np.argpartition(D, kk - 1, axis=1)[:, :kk]
    np.fill_diagonal(D, 0)

    centred = (L - L.mean(axis=0)).astype(np.float64)
    vt = np.linalg.svd(centred, full_matrices=False)[2]
    X0 = centred @ vt[:dims].T
    if X0.shape[1] < dims:
        X0 = np.pad(X0, ((0, 0), (0, dims - X0.shape[1])))
    X, _ = smacof(D, X0, max_iter, tol)
    del D

    out = np.empty((n, dims), np.float32)
    out[idx] = X
    rest = np.setdiff1d(np.arange(n), idx, assume_unique=True)
    if len(rest):
        spacing = float(np.median(np.linalg.norm(X[:, None, :] - X[nn], axis=2)))
        pk = min(place_k, m)
        for s in range(0, len(rest), _CHUNK):
            rows = rest[s:s + _CHUNK]
            d2 = _sq_dists(E[rows], L)
            near = np.argpartition(d2, pk - 1, axis=1)[:, :pk]
            w = 1.0 / np.maximum(np.sqrt(np.take_along_axis(d2, near, axis=1)), 1e-6)
            w /= w.sum(axis=1, keepdims=True)
            out[rows] = np.einsum("rk,rkd->rd", w, X[near])
        out[rest] += rng.normal(0.0, 0.02 * spacing, (len(rest), dims)).astype(np.float32)
    return out


def fibonacci_sphere(n: int) -> np.ndarray:
    """n near-uniform unit vectors (n, 3) on the sphere (golden-angle spiral)."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / max(n, 1)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = i * np.pi * (3.0 - np.sqrt(5.0))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _place_shell(pos: np.ndarray, constant: np.ndarray) -> None:
    """Put constant rows on a Fibonacci sphere of radius 1.1 x the max radius of the others."""
    if not constant.any():
        return
    others = pos[~constant]
    center = others.mean(axis=0) if len(others) else np.zeros(3, pos.dtype)
    radius = np.linalg.norm(others - center, axis=1).max() if len(others) else 0.0
    radius = SHELL_FACTOR * radius if radius > 0 else 1.0
    pos[constant] = center + radius * fibonacci_sphere(int(constant.sum()))


# --------------------------------------------------------------------------- alignment

def _as_pairs(shared, n: int) -> np.ndarray:
    """(S, 2) int pairs (row in X, row in Y_prev) from a bool mask (same rows) or a pair array."""
    shared = np.asarray(shared)
    if shared.dtype == bool:
        rows = np.flatnonzero(shared[:n])
        return np.column_stack([rows, rows])
    return shared.reshape(-1, 2).astype(np.int64)


def _fit_similarity(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares s, R (orthogonal, reflection allowed), t with a·s·R + t ≈ b."""
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    a0, b0 = a - ac, b - bc
    u, sv, vt = np.linalg.svd(a0.T @ b0)
    R = u @ vt
    var = float((a0 * a0).sum())
    scale = float(sv.sum()) / var if var > _EPS else 1.0
    return scale, R, bc - scale * ac @ R


def procrustes_align(X, Y_prev, shared: np.ndarray, trim=0.10, iters=3) -> tuple[np.ndarray, dict]:
    """Trimmed similarity Procrustes of X onto Y_prev, fitted on shared rows, applied to all of X.

    shared: bool mask over rows of X (row i of X matches row i of Y_prev) or (S, 2) index pairs
    (row in X, row in Y_prev). The fit is repeated `iters` times, each time excluding the
    `trim` fraction of pairs with the largest residual. Returns aligned X (float32) and
    {"rms" (over kept pairs, None if < 4 pairs), "excluded_frac", "n_shared",
     "residual": per-row float32, NaN for rows of X without a counterpart}.
    """
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y_prev, np.float64)
    pairs = _as_pairs(shared, len(X))
    residual = np.full(len(X), np.nan, np.float32)
    if len(pairs) < 4:
        return X.astype(np.float32), {"rms": None, "excluded_frac": 0.0,
                                      "n_shared": int(len(pairs)), "residual": residual}
    a, b = X[pairs[:, 0]], Y[pairs[:, 1]]
    keep = np.ones(len(pairs), bool)
    cut = int(np.floor(trim * len(pairs)))
    for it in range(iters + 1):
        scale, R, t = _fit_similarity(a[keep], b[keep])
        resid = np.linalg.norm(a @ R * scale + t - b, axis=1)
        if it == iters or cut == 0:
            break
        keep = np.ones(len(pairs), bool)
        keep[np.argsort(resid, kind="stable")[len(pairs) - cut:]] = False
    residual[pairs[:, 0]] = resid
    aligned = (X @ R * scale + t).astype(np.float32)
    return aligned, {"rms": float(np.sqrt(np.mean(resid[keep] ** 2))),
                     "excluded_frac": float(1.0 - keep.mean()),
                     "n_shared": int(len(pairs)), "residual": residual}


# --------------------------------------------------------------------------- clusters

def kmeans(E, k, seed=0, iters=25) -> tuple[np.ndarray, np.ndarray]:
    """Seeded k-means++ / Lloyd. Returns (labels int32 (N,), centroids float32 (k, d))."""
    E = np.asarray(E, np.float32)
    n = len(E)
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)
    C = np.empty((k, E.shape[1]), np.float32)
    C[0] = E[rng.integers(n)]
    closest = _sq_dists(E, C[:1])[:, 0].astype(np.float64)
    for j in range(1, k):
        total = closest.sum()
        pick = rng.choice(n, p=closest / total) if total > 0 else rng.integers(n)
        C[j] = E[pick]
        np.minimum(closest, _sq_dists(E, C[j:j + 1])[:, 0], out=closest)

    labels = np.full(n, -1, np.int32)
    for _ in range(iters):
        new = np.empty(n, np.int32)
        dist = np.empty(n, np.float32)
        for s in range(0, n, _CHUNK * 4):
            d2 = _sq_dists(E[s:s + _CHUNK * 4], C)
            new[s:s + _CHUNK * 4] = d2.argmin(axis=1)
            dist[s:s + _CHUNK * 4] = d2.min(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros((k, E.shape[1]), np.float64)
        np.add.at(sums, labels, E)
        for j in range(k):
            if counts[j]:
                C[j] = sums[j] / counts[j]
            else:  # empty cluster: reseed at the point farthest from its centroid
                far = int(dist.argmax())
                C[j] = E[far]
                dist[far] = 0
    return labels, C


def _hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment for an (n, m) cost matrix with n <= m (potentials method)."""
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    match = np.zeros(m + 1, int)  # match[j] = row (1-based) assigned to column j
    way = np.zeros(m + 1, int)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0 = match[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(cand.argmin()) + 1
            delta = cand[j1 - 1]
            u[match[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    return [(int(match[j]) - 1, j - 1) for j in range(1, m + 1) if match[j]]


def match_clusters(prev_labels, labels, prev_ids) -> tuple[np.ndarray, dict]:
    """Give current clusters persistent ids by Hungarian assignment on member overlap.

    prev_labels: (N,) persistent cluster id each current neuron had in the previous census,
                 -1 for neurons absent from it.
    labels:      (N,) current k-means labels.
    prev_ids:    persistent ids already issued; unmatched current clusters get fresh ids above them.
    Overlap is the Jaccard index over neurons present in both censuses. Returns
    (persistent ids (N,) int64, {persistent id: Jaccard with its match, 0.0 for new clusters}).
    """
    prev_labels = np.asarray(prev_labels, np.int64)
    labels = np.asarray(labels, np.int64)
    olds = np.unique(prev_labels[prev_labels >= 0])
    news = np.unique(labels)
    shared = prev_labels >= 0
    jac = np.zeros((len(olds), len(news)))
    if len(olds):
        o = np.searchsorted(olds, prev_labels[shared])
        c = np.searchsorted(news, labels[shared])
        inter = np.zeros_like(jac)
        np.add.at(inter, (o, c), 1)
        union = inter.sum(1)[:, None] + inter.sum(0)[None, :] - inter
        jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    if len(olds) <= len(news):
        pairs = _hungarian(-jac)
    else:
        pairs = [(i, j) for j, i in _hungarian(-jac.T)]
    persistent, stability = {}, {}
    for i, j in pairs:
        if jac[i, j] > 0:
            persistent[j] = int(olds[i])
            stability[int(olds[i])] = float(jac[i, j])
    issued = [int(x) for x in prev_ids] + [int(x) for x in olds]
    fresh = max(issued, default=-1) + 1
    for j in range(len(news)):
        if j not in persistent:
            persistent[j] = fresh
            stability[fresh] = 0.0
            fresh += 1
    lookup = np.array([persistent[j] for j in range(len(news))], np.int64)
    return lookup[np.searchsorted(news, labels)], stability


def silhouette_by_cluster(E, labels, sample=2000, seed=0) -> dict[int, float]:
    """Mean silhouette of each cluster's members, on a seeded stratified sample of ~`sample` rows.

    Every cluster contributes max(20, its proportional share) members (all if smaller), so small
    clusters are scored too. Members of singleton sampled clusters score 0 (standard convention).
    """
    E = np.asarray(E, np.float64)
    labels = np.asarray(labels)
    ids = np.unique(labels)
    if len(ids) < 2:
        return {int(c): 0.0 for c in ids}
    rng = np.random.default_rng(seed)
    picks = []
    for c in ids:
        members = np.flatnonzero(labels == c)
        quota = min(len(members), max(20, int(round(sample * len(members) / len(labels)))))
        picks.append(np.sort(rng.choice(members, quota, replace=False)))
    rows = np.concatenate(picks)
    lab = np.searchsorted(ids, labels[rows])
    dist = np.sqrt(_sq_dists(E[rows], E[rows]))
    onehot = np.zeros((len(rows), len(ids)))
    onehot[np.arange(len(rows)), lab] = 1
    counts = onehot.sum(axis=0)
    sums = dist @ onehot                                   # (s, K) summed distance to each cluster
    own = counts[lab]
    a = np.divide(sums[np.arange(len(rows)), lab], own - 1, out=np.zeros(len(rows)), where=own > 1)
    mean_to = sums / counts[None, :]
    mean_to[np.arange(len(rows)), lab] = np.inf
    b = mean_to.min(axis=1)
    s = np.divide(b - a, np.maximum(a, b), out=np.zeros(len(rows)), where=np.maximum(a, b) > 0)
    s[own <= 1] = 0.0
    return {int(c): float(s[lab == i].mean()) for i, c in enumerate(ids)}


# --------------------------------------------------------------------------- diagnostics

def trustworthiness(E, X, k=10, sample=2000, seed=0) -> float:
    """Trustworthiness (Venna and Kaski) of X relative to E on a seeded sample of rows.

    T = 1 - 2 / (n k (2n - 3k - 1)) · Σ_i Σ_{j in N_k^X(i) \\ N_k^E(i)} (r_E(i, j) - k),
    with r_E the 1-based neighbour rank in E and n the sample size.
    """
    E = np.asarray(E, np.float64)
    X = np.asarray(X, np.float64)
    n = len(E)
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n, sample, replace=False)) if n > sample else np.arange(n)
    n = len(rows)
    k = min(k, (n - 2) // 3) if n < 3 * k + 2 else k
    if k < 1:
        return 1.0
    d_e = _sq_dists(E[rows], E[rows])
    d_x = _sq_dists(X[rows], X[rows])
    np.fill_diagonal(d_e, np.inf)
    np.fill_diagonal(d_x, np.inf)
    rank = np.empty((n, n), np.int64)
    rank[np.arange(n)[:, None], np.argsort(d_e, axis=1, kind="stable")] = np.arange(1, n + 1)
    near_x = np.argpartition(d_x, k - 1, axis=1)[:, :k]
    penalty = np.maximum(0, np.take_along_axis(rank, near_x, axis=1) - k).sum()
    return float(1.0 - 2.0 * penalty / (n * k * (2 * n - 3 * k - 1)))


# --------------------------------------------------------------------------- driver

def _n_clusters(n: int) -> int:
    return max(1, min(n, int(np.clip(round(np.sqrt(n) / 8), 6, 32))))


def _shared_rows(ids: np.ndarray, prev_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(current rows, previous rows) of neurons whose canonical id appears in both censuses."""
    order = np.argsort(prev_ids, kind="stable")
    sorted_prev = prev_ids[order]
    at = np.clip(np.searchsorted(sorted_prev, ids), 0, max(len(prev_ids) - 1, 0))
    found = (sorted_prev[at] == ids) if len(prev_ids) else np.zeros(len(ids), bool)
    return np.flatnonzero(found), order[at[found]]


def run_layout(F, prev: dict | None, seed=0, method="landmark", ids=None) -> dict:
    """Lay out one census from fingerprints F (N, P).

    prev: the previous census's result (or any dict with "pos" (M, 3), "cluster" (M,), "ids"
    (M,) canonical int64 keys, optionally "constant"); None for the first census.
    ids: canonical keys of the current rows (default arange(N)); alignment and cluster matching
    use only neurons whose key appears in both censuses.

    Returns {"pos" aligned (N, 3) float32, "pos_raw" (N, 3) float32, "cluster" (N,) int64
    persistent ids, "e8" (N, 8) float16, "constant" (N,) bool, "ids" (N,) int64,
    "residual" (N,) float32 (0 for the first census, NaN for neurons without a counterpart),
    "diagnostics" {trustworthiness, alignment_rms, excluded_frac, n_shared, n_constant, method},
    "timings" {seconds per stage}, "clusters" [{id, size, stability, silhouette}]}.
    """
    timings = {}
    t0 = time.perf_counter()
    F = np.asarray(F, np.float32)
    n = len(F)
    ids = np.arange(n, dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
    if ids.shape != (n,) or len(np.unique(ids)) != n:
        raise ValueError("ids must be N unique canonical neuron keys")
    if method not in ("landmark", "umap"):
        raise ValueError('method must be "landmark" or "umap"')

    Z, constant = zscore_rows(F)
    E = rsvd(Z, N_EMBED, seed)
    del Z
    live = ~constant
    timings["embed"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    raw = np.zeros((n, 3), np.float32)
    if live.sum() > 3:
        if method == "umap":
            try:
                import umap
            except ImportError as exc:
                raise ValueError('method="umap" requires umap-learn') from exc
            reducer = umap.UMAP(n_components=3, random_state=seed)
            raw[live] = reducer.fit_transform(E[live]).astype(np.float32)
        else:
            raw[live] = landmark_layout(E[live], seed=seed)
    _place_shell(raw, constant)
    timings["layout"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if prev is not None:
        prev_n = len(prev["pos"])
        prev_ids = np.asarray(prev.get("ids", np.arange(prev_n)), np.int64)
        cur_rows, prev_rows = _shared_rows(ids, prev_ids)
        prev_const = np.asarray(prev.get("constant", np.zeros(prev_n, bool)), bool)
        fit = live[cur_rows] & ~prev_const[prev_rows]
        pos, align = procrustes_align(raw, prev["pos"],
                                      np.column_stack([cur_rows[fit], prev_rows[fit]]))
        residual = align["residual"]
    else:
        cur_rows = prev_rows = np.zeros(0, np.int64)
        pos = raw.copy()
        align = {"rms": 0.0, "excluded_frac": 0.0, "n_shared": 0}
        residual = np.zeros(n, np.float32)
    timings["align"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    labels, _ = kmeans(E, _n_clusters(n), seed=seed)
    if prev is not None and "cluster" in prev:
        prev_cluster = np.asarray(prev["cluster"], np.int64)
        carried = np.full(n, -1, np.int64)
        carried[cur_rows] = prev_cluster[prev_rows]
        cluster, stability = match_clusters(carried, labels, np.unique(prev_cluster))
    else:
        cluster, stability = labels.astype(np.int64), None
    silhouette = silhouette_by_cluster(E, cluster, sample=2000, seed=seed)
    sizes = dict(zip(*np.unique(cluster, return_counts=True)))
    clusters = [{"id": int(c), "size": int(sizes[c]),
                 "stability": None if stability is None else stability[int(c)],
                 "silhouette": silhouette[int(c)]} for c in sorted(sizes)]
    timings["clusters"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    trust = trustworthiness(E[live], raw[live], k=10, sample=2000, seed=seed) if live.sum() > 4 else None
    timings["trustworthiness"] = time.perf_counter() - t0

    return {
        "pos": pos, "pos_raw": raw, "cluster": cluster,
        "e8": E[:, :N_E8].astype(np.float16), "constant": constant, "ids": ids,
        "residual": residual,
        "diagnostics": {"trustworthiness": trust, "alignment_rms": align["rms"],
                        "excluded_frac": align["excluded_frac"], "n_shared": align["n_shared"],
                        "n_constant": int(constant.sum()), "method": method},
        "timings": {key: round(val, 4) for key, val in timings.items()},
        "clusters": clusters,
    }
