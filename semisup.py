"""Semi-supervised segmentation by label propagation F = (I - beta*Theta)^{-1} Y (Zhou et al.)
on BSDS500 test, using the first human annotation as labels.
usage: python semisup.py OUT.npz [max_images]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, glob, numpy as np, scipy.io as sio
from multiprocessing import Pool
from skimage import io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import single_operator
from representations import build_all
from metrics import _cont, covering
from extra_methods import umh_weighted, knn_graph, region_graph, C_TUNED, REPS

ROOT = './data/BSDS500/BSDS500/data'
SETTINGS = [('1/seg', 1), ('3/seg', 3), ('5%', 0.05)]
BETAS = [0.5, 0.8, 0.9, 0.95, 0.99]; REPEATS = 3; SPLIT = 'test'


def operators(reps, extra, sp):
    R = [reps[r] for r in REPS]
    Ts = [single_operator(r) for r in R]
    ops = {'Ncut-RAG': single_operator(extra['RAG'])}
    for r, T in zip(REPS, Ts): ops[r] = T
    ops['LapAvg'] = sum(Ts) / 4
    ops['UMH'] = umh_weighted(R, [0.25] * 4)
    ops['LapAvg-tuned'] = sum(c * T for c, T in zip(C_TUNED, Ts) if c > 0)
    ops['UMH-tuned'] = umh_weighted(R, C_TUNED)
    colg = knn_graph(extra['feat'][0], 8, extra['loc']); msg = region_graph(reps['MS'], sp)
    ops['UMH-tuned-g'] = umh_weighted([colg, R[1], msg, R[3]], C_TUNED)
    return ops


def one(iid):
    img = io.imread(f'{ROOT}/images/{SPLIT}/{iid}.jpg')
    g = sio.loadmat(f'{ROOT}/groundTruth/{SPLIT}/{iid}.mat')['groundTruth'][0, 0]['Segmentation'][0, 0]
    sp, reps, extra = build_all(img)
    n = sp.max() + 1
    C = np.zeros((n, g.max() + 1)); np.add.at(C, (sp.ravel(), g.ravel()), 1)
    y = C.argmax(1)  # node label (majority)
    labels = np.unique(y)
    ops = operators(reps, extra, sp)
    inv = {(m, b): np.linalg.inv(np.eye(n) - b * T) for m, T in ops.items() for b in BETAS}
    res = np.zeros((len(ops), len(BETAS), len(SETTINGS), REPEATS, 2))
    for si, (_, s) in enumerate(SETTINGS):
        for rep in range(REPEATS):
            rng = np.random.default_rng(1000 * rep + int(iid) % 997)
            if s < 1:
                seeds = rng.choice(n, max(1, int(round(s * n))), replace=False)
            else:
                seeds = np.concatenate([rng.choice(np.where(y == l)[0], min(int(s), (y == l).sum()), replace=False) for l in labels])
            Y = np.zeros((n, g.max() + 1)); Y[seeds, y[seeds]] = 1
            for mi, m in enumerate(ops):
              for bi, b in enumerate(BETAS):
                pred = (inv[(m, b)] @ Y).argmax(1)
                pred[seeds] = y[seeds]
                pix = pred[sp]
                res[mi, bi, si, rep] = [(pix == g).mean(), covering(_cont(pix, g))]
    oracle = (y[sp] == g).mean()
    return res.mean(3), oracle, len(labels)


if __name__ == '__main__':
    SPLIT, OUT = sys.argv[1], sys.argv[2]; MAXI = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{ROOT}/images/{SPLIT}/*.jpg'))[:MAXI]
    with Pool(2) as p:
        rr = p.map(one, ids, chunksize=1)
    res = np.stack([r[0] for r in rr])
    import extra_methods  # noqa
    names = ['Ncut-RAG'] + REPS + ['LapAvg', 'UMH', 'LapAvg-tuned', 'UMH-tuned', 'UMH-tuned-g']
    np.savez(OUT, res=res, names=names, settings=[s[0] for s in SETTINGS], betas=BETAS, oracle=[r[1] for r in rr], nlab=[r[2] for r in rr], ids=ids)
    print('oracle acc', np.mean([r[1] for r in rr]))
    for mi, m in enumerate(names):
        for bi, b in enumerate(BETAS):
            print(f'{m:13s} b={b}', '  '.join(f'{s[0]}: acc {res[:, mi, bi, si, 0].mean():.3f} cov {res[:, mi, bi, si, 1].mean():.3f}' for si, s in enumerate(SETTINGS)))
