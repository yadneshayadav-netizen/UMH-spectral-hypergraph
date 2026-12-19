"""Additional baselines and pairwise counterparts used in the extended experiments."""
import numpy as np
import scipy.sparse as sps
from skimage import segmentation
from umh import Hypergraph, unified_operator, single_operator
from representations import pairwise, adjacency_pairs

C_TUNED = np.array([0.25, 0.0, 0.75, 0.0])  # weights selected on BSDS500 val (1/4 grid), order COL TEX MS BD
REPS = ['COL', 'TEX', 'MS', 'BD']


def umh_weighted(R, c):
    vol = [r.degree().sum() for r in R]
    idx = [i for i in range(len(R)) if c[i] > 0]
    return unified_operator([R[i] for i in idx], alphas=[c[i] / vol[i] for i in idx])[0]


# ---------------------------------------------------------------- pairwise counterparts
def knn_graph(F, k, allowed, dist='euclid', name=''):
    """Pairwise counterpart of the local kNN hypergraph: edges v-u for u in N_k(v)."""
    n = len(F); D = pairwise(F, dist)
    D = np.where(allowed, D, np.inf); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    W = {}
    dd = [D[i, j] for i in range(n) for j in nn[i] if np.isfinite(D[i, j])]
    sigma = np.mean(dd) + 1e-12
    for i in range(n):
        for j in nn[i]:
            if np.isfinite(D[i, j]):
                key = (min(i, j), max(i, j)); W[key] = max(W.get(key, 0), np.exp(-D[i, j] / sigma))
    return Hypergraph(n, [np.array(k_) for k_ in W], list(W.values()), name)


def region_graph(ms, sp, name='MS-g'):
    """Pairwise counterpart of the multi-scale hypergraph: adjacent base nodes, weighted by the
    total weight of coarse regions that contain both (local co-membership)."""
    n = sp.max() + 1
    a, b = adjacency_pairs(sp)
    keys = np.unique(np.minimum(a, b) * n + np.maximum(a, b)); u, v = keys // n, keys % n
    H = ms.H.tocsr()
    S = (H @ sps.diags(ms.w) @ H.T).tocsr()
    w = np.asarray(S[u, v]).ravel() / 5.0 + 1e-3
    return Hypergraph(n, [np.array([x, y]) for x, y in zip(u, v)], w, name)


# ---------------------------------------------------------------- SAS-style bipartite graph
def sas_operator(img, sp, mean_lab_fn, alpha=1e-3):
    """Superpixel-level re-implementation of the bipartite construction of Li et al. (CVPR 2012):
    X = base nodes U coarse regions, Y = coarse regions; base-region edges of weight alpha,
    region-region edges between adjacent regions of the same over-segmentation with colour affinity.
    Returns the normalised operator on all n+m nodes (base nodes first)."""
    from skimage import color
    lab = color.rgb2lab(img)
    n = sp.max() + 1
    segs = [segmentation.slic(img, n_segments=s, compactness=20, start_label=0, channel_axis=-1) for s in (40, 100, 200)]
    segs += [segmentation.felzenszwalb(img, scale=s, sigma=0.8, min_size=50) for s in (200, 500)]
    rows, cols, vals = [], [], []
    off = n
    for S in segs:
        m = S.max() + 1
        cnt = np.bincount(S.ravel(), minlength=m).astype(float) + 1e-9
        ml = np.stack([np.bincount(S.ravel(), lab[..., c].ravel(), m) / cnt for c in range(3)], 1)
        C = np.zeros((n, m)); np.add.at(C, (sp.ravel(), S.ravel()), 1)
        assign = C.argmax(1)
        rows += list(range(n)); cols += list(off + assign); vals += [alpha] * n
        a, b = adjacency_pairs(S)
        keys = np.unique(np.minimum(a, b) * m + np.maximum(a, b)); u, v = keys // m, keys % m
        d2 = ((ml[u] - ml[v]) ** 2).sum(1); w = np.exp(-d2 / (d2.mean() + 1e-12))
        rows += list(off + u); cols += list(off + v); vals += list(w)
        off += m
    N = off
    A = sps.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr(); A = A + A.T
    d = np.asarray(A.sum(1)).ravel() + 1e-12
    Dm = sps.diags(1 / np.sqrt(d))
    T = (Dm @ A @ Dm).toarray()
    return 0.5 * (np.eye(N) + T)  # same eigenvectors as normalised adjacency, spectrum in [0,1]


# ---------------------------------------------------------------- co-regularised spectral clustering
def topk(M, K):
    vals, vecs = np.linalg.eigh(M)
    return vecs[:, np.argsort(vals)[::-1][:K]]


def coreg_embedding(Ts, K, lam=0.05, iters=5):
    """Centroid-based co-regularised spectral clustering (Kumar et al., NIPS 2011)."""
    Us = [topk(T, K) for T in Ts]
    for _ in range(iters):
        Ustar = topk(sum(lam * U @ U.T for U in Us), K)
        P = Ustar @ Ustar.T
        Us = [topk(T + lam * P, K) for T in Ts]
    return topk(sum(lam * U @ U.T for U in Us), K)
