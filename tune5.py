"""Select weights for the 5-representation model (COL, TEX, MS, BD, DEEP) on BSDS500 val, step 1/4 grid."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import single_operator, spectral_embedding, njw_cluster
from representations import build_all
from metrics import evaluate
from extra_methods import umh_weighted
import datasets as D
R5 = ['COL', 'TEX', 'MS', 'BD', 'DEEP']; KS = [3, 5, 8, 12]
GRID = [np.array(c) / 4 for c in itertools.product(range(5), repeat=5) if sum(c) == 4]


def one(iid):
    img, gts, fm = D.load('bsds', iid, 'val', deep=True)
    sp, reps, _ = build_all(img, deep=fm)
    R = [reps[r] for r in R5]; Ts = [single_operator(r) for r in R]
    out = np.zeros((2, len(GRID), len(KS), 3), np.float32)
    for g, c in enumerate(GRID):
        for mi, Th in enumerate((umh_weighted(R, c), sum(c[i] * Ts[i] for i in range(5) if c[i] > 0))):
            _, U = spectral_embedding(Th, max(KS))
            for j, K in enumerate(KS): out[mi, g, j] = evaluate(njw_cluster(U, K)[sp], gts)
    return out


if __name__ == '__main__':
    ids = D.ids('bsds', 'val')
    with Pool(2) as p: res = np.stack(p.map(one, ids, chunksize=1))
    np.savez('./results/tune5.npz', res=res, grid=np.array(GRID), KS=KS)
    for mi, nm in enumerate(['UMH', 'LapAvg']):
        cov = res[:, mi, :, :, 2].mean(0).max(1); o = np.argsort(-cov)
        for g in o[:5]: print(nm, GRID[g], round(float(cov[g]), 4))
        for c in ([0, 0, 0, 0, 1], [0, 0, 1, 0, 0], [.25, 0, .75, 0, 0]):
            g = [i for i, x in enumerate(GRID) if np.allclose(x, c)][0]; print(nm, 'ref', c, round(float(cov[g]), 4))
