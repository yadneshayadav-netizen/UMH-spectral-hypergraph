"""
Unified Multi-representation Hypergraph (UMH) operator for image analysis.

Notation (matches the paper):
  base nodes V (fine superpixels), |V| = n
  representation r: incidence H_r (n x m_r), hyperedge weights w_r, sizes delta_r
  B_r = H_r W_r De_r^{-1} H_r^T,  B = sum_r alpha_r B_r,  D_v = diag(B 1)
  Theta = D_v^{-1/2} B D_v^{-1/2},  Delta = I - Theta
"""
import numpy as np
import scipy.sparse as sp


class Hypergraph:
    """One representation: list of hyperedges over the n base nodes."""

    def __init__(self, n, edges, weights, name=""):
        edges = [np.unique(np.asarray(e, dtype=int)) for e in edges]
        keep = [i for i, e in enumerate(edges) if len(e) >= 2]
        self.edges = [edges[i] for i in keep]
        self.w = np.asarray(weights, float)[keep]
        self.n = n
        self.name = name
        rows = np.concatenate([e for e in self.edges]) if self.edges else np.zeros(0, int)
        cols = np.concatenate([np.full(len(e), j) for j, e in enumerate(self.edges)]) if self.edges else np.zeros(0, int)
        self.H = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(self.edges)))
        self.delta = np.array([len(e) for e in self.edges], float)

    def B(self):
        """B_r = H W De^{-1} H^T (clique expansion with 1/delta normalisation)."""
        s = self.w / self.delta
        return (self.H @ sp.diags(s) @ self.H.T).tocsr()

    def degree(self):
        return np.asarray(self.H @ self.w).ravel()


def unified_operator(reps, alphas=None, balance=True, eps=1e-12):
    """Return Theta (dense n x n), total degree d, and per-representation degree shares m_r."""
    n = reps[0].n
    if alphas is None:
        if balance:  # volume balancing: each representation carries equal total volume
            alphas = [1.0 / max(r.degree().sum(), eps) for r in reps]
        else:
            alphas = [1.0] * len(reps)
    B = sp.csr_matrix((n, n))
    degs = []
    for a, r in zip(alphas, reps):
        B = B + a * r.B()
        degs.append(a * r.degree())
    d = np.asarray(B.sum(axis=1)).ravel()
    d = np.maximum(d, eps)
    Dm = sp.diags(1.0 / np.sqrt(d))
    Theta = (Dm @ B @ Dm).toarray()
    Theta = 0.5 * (Theta + Theta.T)
    shares = np.array([dr / d for dr in degs])  # m_r(v), sums to 1 over r
    return Theta, d, shares, alphas


def single_operator(rep, eps=1e-12):
    return unified_operator([rep], alphas=[1.0])[0]


def laplacian_average(reps, eps=1e-12):
    """Multi-view baseline: average of per-representation normalised operators."""
    Ts = [single_operator(r) for r in reps]
    return sum(Ts) / len(Ts)


def spectral_embedding(Theta, kmax):
    """Top-kmax eigenvectors of Theta (= bottom of Delta)."""
    vals, vecs = np.linalg.eigh(Theta)
    idx = np.argsort(vals)[::-1][:kmax]
    return 1.0 - vals[idx], vecs[:, idx]


def njw_cluster(U, K, seed=0):
    from sklearn.cluster import KMeans
    X = U[:, :K].copy()
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    km = KMeans(n_clusters=K, n_init=4, random_state=seed)
    return km.fit_predict(X)
