"""Diagnostic: semi-supervised propagation with class-mass normalisation (columns of F scaled to unit sum)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, glob, numpy as np, scipy.io as sio
from multiprocessing import Pool
from skimage import io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import single_operator
from representations import build_all
from metrics import _cont, covering
from extra_methods import umh_weighted, C_TUNED, REPS
import semisup as S
ROOT = S.ROOT; NAMES = ['MS', 'LapAvg-tuned', 'UMH-tuned']
def one(iid):
    img = io.imread(f'{ROOT}/images/test/{iid}.jpg')
    g = sio.loadmat(f'{ROOT}/groundTruth/test/{iid}.mat')['groundTruth'][0, 0]['Segmentation'][0, 0]
    sp, reps, extra = build_all(img); n = sp.max() + 1
    C = np.zeros((n, g.max() + 1)); np.add.at(C, (sp.ravel(), g.ravel()), 1); y = C.argmax(1); labels = np.unique(y)
    R = [reps[r] for r in REPS]; Ts = [single_operator(r) for r in R]
    ops = {'MS': Ts[2], 'LapAvg-tuned': sum(c * T for c, T in zip(C_TUNED, Ts) if c > 0), 'UMH-tuned': umh_weighted(R, C_TUNED)}
    inv = {m: np.linalg.inv(np.eye(n) - 0.99 * T) for m, T in ops.items()}
    res = np.zeros((len(NAMES), len(S.SETTINGS), S.REPEATS))
    for si, (_, s) in enumerate(S.SETTINGS):
        for rep in range(S.REPEATS):
            rng = np.random.default_rng(1000 * rep + int(iid) % 997)
            seeds = rng.choice(n, max(1, int(round(s * n))), replace=False) if s < 1 else np.concatenate(
                [rng.choice(np.where(y == l)[0], min(int(s), (y == l).sum()), replace=False) for l in labels])
            Y = np.zeros((n, g.max() + 1)); Y[seeds, y[seeds]] = 1
            for mi, m in enumerate(NAMES):
                F = inv[m] @ Y; cs = F.sum(0); F = F / np.where(cs > 0, cs, 1)
                pred = F.argmax(1); pred[seeds] = y[seeds]
                res[mi, si, rep] = covering(_cont(pred[sp], g))
    return res.mean(2)
if __name__ == '__main__':
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{ROOT}/images/test/*.jpg'))
    with Pool(2) as p: r = np.stack(p.map(one, ids, chunksize=1))
    np.savez('./results/semisup_cmn.npz', res=r, names=NAMES)
    for mi, m in enumerate(NAMES): print(f'{m:13s}', '  '.join(f'{s[0]}: cov {r[:, mi, si].mean():.3f}' for si, s in enumerate(S.SETTINGS)))
