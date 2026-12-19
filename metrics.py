"""Region metrics against BSDS500 human segmentations: PRI, VoI, Segmentation Covering.
Re-implementation in Python (natural log for VoI); averages over the human annotations of each image."""
import numpy as np


def _cont(a, b):
    a = a.ravel().astype(np.int64); b = b.ravel().astype(np.int64)
    na, nb = a.max() + 1, b.max() + 1  # empty labels give zero rows/cols, which all metrics ignore
    return np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)


def rand_index(C):
    N = C.sum()
    c2 = lambda x: (x * (x - 1) / 2).sum()
    dis = c2(C.sum(1)) + c2(C.sum(0)) - 2 * c2(C)
    return 1 - dis / (N * (N - 1) / 2)


def voi(C):
    N = C.sum(); P = C / N
    pa, pb = P.sum(1), P.sum(0)
    H = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    nz = P > 0
    I = (P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum()
    pa, pb = pa[pa > 0], pb[pb > 0]
    return H(pa) + H(pb) - 2 * I


def covering(C):
    """Covering of the ground truth (columns) by the segmentation (rows)."""
    N = C.sum()
    sa, sb = C.sum(1), C.sum(0)
    union = sa[:, None] + sb[None, :] - C
    iou = np.divide(C, union, out=np.zeros_like(C), where=union > 0)
    return (sb * iou.max(0)).sum() / N


def evaluate(seg, gts):
    r = np.array([[rand_index(C), voi(C), covering(C)] for C in (_cont(seg, g) for g in gts)])
    return r.mean(0)  # PRI, VoI, Cov
