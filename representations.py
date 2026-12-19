"""Build the base nodes and the four image representations as hypergraphs."""
import numpy as np
from skimage import color, segmentation, feature, filters
from umh import Hypergraph


def base_superpixels(img, n_segments=600):
    return segmentation.slic(img, n_segments=n_segments, compactness=20, start_label=0, channel_axis=-1)


def node_features(img, lab, sp):
    n = sp.max() + 1
    cnt = np.bincount(sp.ravel(), minlength=n).astype(float)
    mean_lab = np.stack([np.bincount(sp.ravel(), lab[..., c].ravel(), n) / cnt for c in range(3)], 1)
    gray = (color.rgb2gray(img) * 255).astype(np.uint8)
    lbp = feature.local_binary_pattern(gray, 8, 1, method='uniform').astype(int)  # 10 codes
    # texture: LBP histogram + local-variance of L, per superpixel
    tex = np.zeros((n, 10))
    np.add.at(tex, (sp.ravel(), lbp.ravel()), 1)
    tex /= cnt[:, None]
    ys, xs = np.mgrid[:sp.shape[0], :sp.shape[1]]
    pos = np.stack([np.bincount(sp.ravel(), ys.ravel(), n) / cnt, np.bincount(sp.ravel(), xs.ravel(), n) / cnt], 1)
    return mean_lab, tex, pos, cnt


def adjacency_pairs(sp):
    a = np.concatenate([sp[:, :-1].ravel(), sp[:-1, :].ravel()])
    b = np.concatenate([sp[:, 1:].ravel(), sp[1:, :].ravel()])
    m = a != b
    return a[m], b[m]


def pairwise(F, dist):
    if dist == 'chi2':
        D = np.zeros((len(F), len(F)))
        for c in range(F.shape[1]):
            num = (F[:, None, c] - F[None, :, c]) ** 2
            D += num / (F[:, None, c] + F[None, :, c] + 1e-10)
        return 0.5 * D
    sq = (F ** 2).sum(1)
    return np.maximum(sq[:, None] + sq[None, :] - 2 * F @ F.T, 0)


def knn_hypergraph(F, k, dist='euclid', name="", allowed=None):
    """One hyperedge per node: the node and its k nearest neighbours in feature space.
    If `allowed` (bool n x n) is given, neighbours are restricted to it (spatially local kNN)."""
    n = len(F)
    D = pairwise(F, dist)
    if allowed is not None:
        D = np.where(allowed, D, np.inf)
    np.fill_diagonal(D, -1)  # node itself first
    nn = np.argsort(D, axis=1)[:, :k + 1]
    nn = [row[np.isfinite(D[i, row])] for i, row in enumerate(nn)]
    np.fill_diagonal(D, 0)
    md = np.array([D[i, nn[i][1:]].mean() if len(nn[i]) > 1 else 0.0 for i in range(n)])
    sigma = np.mean(md) + 1e-12
    w = np.exp(-md / sigma)
    return Hypergraph(n, nn, w, name)


def local_mask(sp, hops=2):
    import scipy.sparse as sps
    n = sp.max() + 1
    a, b = adjacency_pairs(sp)
    A = sps.csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    A = ((A + A.T) > 0).astype(float) + sps.eye(n)
    R = A.copy()
    for _ in range(hops - 1):
        R = R @ A
    return (R > 0).toarray()


def multiscale_hypergraph(img, sp, mean_lab, name="MS"):
    """Hyperedges = coarse regions from several over-segmentations (structural representation)."""
    n = sp.max() + 1
    segs = [segmentation.slic(img, n_segments=s, compactness=20, start_label=0, channel_axis=-1) for s in (40, 100, 200)]
    segs += [segmentation.felzenszwalb(img, scale=s, sigma=0.8, min_size=50) for s in (200, 500)]
    edges, coh = [], []
    for S in segs:
        m = S.max() + 1
        C = np.zeros((n, m))
        np.add.at(C, (sp.ravel(), S.ravel()), 1)
        assign = C.argmax(1)
        for j in range(m):
            e = np.where(assign == j)[0]
            if len(e) >= 2:
                edges.append(e)
                coh.append(((mean_lab[e] - mean_lab[e].mean(0)) ** 2).sum(1).mean())
    coh = np.array(coh)
    w = np.exp(-coh / (coh.mean() + 1e-12))
    return Hypergraph(n, edges, w, name)


def boundary_graph(lab, sp, name="BD"):
    """Region-adjacency graph; edge weight from colour-gradient strength along the shared boundary."""
    n = sp.max() + 1
    g = np.sqrt(sum(filters.sobel(filters.gaussian(lab[..., c], 1.0)) ** 2 for c in range(3)))
    gh = np.maximum(g[:, :-1], g[:, 1:]).ravel(); gv = np.maximum(g[:-1, :], g[1:, :]).ravel()
    a = np.concatenate([sp[:, :-1].ravel(), sp[:-1, :].ravel()])
    b = np.concatenate([sp[:, 1:].ravel(), sp[1:, :].ravel()])
    gg = np.concatenate([gh, gv])
    m = a != b
    lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
    key = lo * n + hi
    uk, inv = np.unique(key, return_inverse=True)
    s = np.bincount(inv, gg[m]) / np.bincount(inv)
    w = np.exp(-s / (s.mean() + 1e-12))
    edges = [np.array([k // n, k % n]) for k in uk]
    return Hypergraph(n, edges, w, name)


def color_rag(mean_lab, sp, name="RAG"):
    """Classic Ncut baseline graph: RAG with colour-similarity weights."""
    n = sp.max() + 1
    a, b = adjacency_pairs(sp)
    key = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
    u, v = key // n, key % n
    d2 = ((mean_lab[u] - mean_lab[v]) ** 2).sum(1)
    w = np.exp(-d2 / (d2.mean() + 1e-12))
    return Hypergraph(n, [np.array([x, y]) for x, y in zip(u, v)], w, name)


def deep_node_features(fmap, sp):
    """Average a stride-s deep feature map over each base superpixel (nearest upsampling)."""
    H, W = sp.shape; h, w, C = fmap.shape
    yi = np.minimum((np.arange(H) * h / H).astype(int), h - 1); xi = np.minimum((np.arange(W) * w / W).astype(int), w - 1)
    up = fmap.astype(np.float32)[yi][:, xi]
    n = sp.max() + 1; cnt = np.bincount(sp.ravel(), minlength=n).astype(float)
    return np.stack([np.bincount(sp.ravel(), up[..., c].ravel(), n) / cnt for c in range(C)], 1)


def build_all(img, n_segments=600, k=8, hops=3, deep=None):
    if img.ndim == 2: img = np.stack([img] * 3, -1)
    img = img[..., :3]
    lab = color.rgb2lab(img)
    sp = base_superpixels(img, n_segments)
    mean_lab, tex, pos, cnt = node_features(img, lab, sp)
    loc = local_mask(sp, hops)
    reps = {
        'COL': knn_hypergraph(mean_lab, k, name='COL', allowed=loc),
        'TEX': knn_hypergraph(tex, k, dist='chi2', name='TEX', allowed=loc),
        'MS': multiscale_hypergraph(img, sp, mean_lab),
        'BD': boundary_graph(lab, sp),
    }
    if deep is not None:
        reps['DEEP'] = knn_hypergraph(deep_node_features(deep, sp), k, name='DEEP', allowed=loc)
    extra = {'RAG': color_rag(mean_lab, sp), 'feat': (mean_lab, tex, pos), 'loc': loc}
    return sp, reps, extra
