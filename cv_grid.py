"""Evaluate the 1/8 simplex grid of representation weights for UMH and weighted LapAvg on a split.
Saves per-image results so that cross-validation can be done offline (cv_select.py).
usage: python cv_grid.py SPLIT OUT.npz"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, glob, itertools, numpy as np, scipy.io as sio
from multiprocessing import Pool
from skimage import io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import unified_operator, single_operator, spectral_embedding, njw_cluster
from representations import build_all
from metrics import evaluate
ROOT = './data/BSDS500/BSDS500/data'; REPS = ['COL', 'TEX', 'MS', 'BD']; KS = [3, 5, 8, 12]
STEP = 8
GRID = [np.array(c) / STEP for c in itertools.product(range(STEP + 1), repeat=4) if sum(c) == STEP]


def one(args):
    split, iid = args
    img = io.imread(f'{ROOT}/images/{split}/{iid}.jpg')
    gt = sio.loadmat(f'{ROOT}/groundTruth/{split}/{iid}.mat')['groundTruth']
    gts = [gt[0, i]['Segmentation'][0, 0] for i in range(gt.shape[1])]
    sp, reps, _ = build_all(img)
    R = [reps[r] for r in REPS]; vol = [r.degree().sum() for r in R]
    Ts = [single_operator(r) for r in R]
    out = np.zeros((2, len(GRID), len(KS), 3), np.float32)
    for g, c in enumerate(GRID):
        idx = [i for i in range(4) if c[i] > 0]
        ops = (unified_operator([R[i] for i in idx], alphas=[c[i] / vol[i] for i in idx])[0],
               sum(c[i] * Ts[i] for i in idx))
        for mi, Th in enumerate(ops):
            _, U = spectral_embedding(Th, max(KS))
            for j, K in enumerate(KS):
                out[mi, g, j] = evaluate(njw_cluster(U, K)[sp], gts)
    return out


if __name__ == '__main__':
    split, OUT = sys.argv[1], sys.argv[2]
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{ROOT}/images/{split}/*.jpg'))
    with Pool(2) as p:
        res = np.stack(p.map(one, [(split, i) for i in ids], chunksize=1))
    np.savez(OUT, res=res, grid=np.array(GRID), KS=KS, ids=ids)
    print('done', split, res.shape)
