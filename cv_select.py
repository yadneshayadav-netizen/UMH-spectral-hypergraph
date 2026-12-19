"""5-fold cross-validated selection of representation weights on BSDS500 train+val (1/8 grid),
evaluated on the test grid results. Also reports the test-set landscape over the grid."""
import numpy as np
from scipy.stats import wilcoxon
R = './results/'
tr, va, te = (np.load(R + f'grid8_{s}.npz') for s in ('train', 'val', 'test'))
grid = tr['grid']; KS = list(tr['KS'])
X = np.concatenate([tr['res'], va['res']])  # img x method x grid x K x 3
T = te['res']
names = ['UMH', 'LapAvg']
rng = np.random.default_rng(0)
perm = rng.permutation(len(X)); folds = np.array_split(perm, 5)


def ods(a, q):  # a: img x K -> value at best K
    m = a.mean(0); return (m.min() if q == 1 else m.max()), (np.argmin(m) if q == 1 else np.argmax(m))


out = {}
for mi, nm in enumerate(names):
    sel, test_scores, heldout = [], [], []
    for f in folds:
        trn = np.setdiff1d(np.arange(len(X)), f)
        score = np.array([ods(X[trn, mi, g, :, 2], 2)[0] for g in range(len(grid))])
        g = int(np.argmax(score)); sel.append(grid[g])
        heldout.append(ods(X[f, mi, g, :, 2], 2)[0])
        test_scores.append([ods(T[:, mi, g, :, q], q)[0] for q in range(3)])
    test_scores = np.array(test_scores)
    out[nm] = (np.array(sel), test_scores, heldout)
    print(f'== {nm}: selected weights per fold (COL TEX MS BD):')
    for s in sel: print('   ', s)
    print(f'   held-out-fold Cov {np.mean(heldout):.4f} +- {np.std(heldout):.4f}')
    print(f'   test PRI {test_scores[:,0].mean():.4f}+-{test_scores[:,0].std():.4f}  VoI {test_scores[:,1].mean():.4f}+-{test_scores[:,1].std():.4f}  Cov {test_scores[:,2].mean():.4f}+-{test_scores[:,2].std():.4f}')
# weights selected on all 300 images
for mi, nm in enumerate(names):
    score = np.array([ods(X[:, mi, g, :, 2], 2)[0] for g in range(len(grid))]); g = int(np.argmax(score))
    print(f'{nm} weights selected on all train+val: {grid[g]} -> test', [round(ods(T[:, mi, g, :, q], q)[0], 4) for q in range(3)])
# landscape on test: MS-alone index, best grid point, equal weights
ms = [i for i, c in enumerate(grid) if np.allclose(c, [0, 0, 1, 0])][0]
eq = [i for i, c in enumerate(grid) if np.allclose(c, 0.25)][0]
for mi, nm in enumerate(names):
    cov = np.array([ods(T[:, mi, g, :, 2], 2)[0] for g in range(len(grid))])
    print(f'{nm} test Cov: MS-only {cov[ms]:.4f}, equal {cov[eq]:.4f}, best-on-test(oracle) {cov.max():.4f} at {grid[cov.argmax()]}; '
          f'fraction of grid beating MS-only: {(cov > cov[ms]).mean():.2f}')
np.savez(R + 'cv_select.npz', **{f'{k}_sel': v[0] for k, v in out.items()}, **{f'{k}_test': v[1] for k, v in out.items()})
# paired tests on test set with CV-selected weights (identical across folds)
def per_img(mi, c, q):
    g = [i for i, x in enumerate(grid) if np.allclose(x, c)][0]
    a = T[:, mi, g, :, q]; k = np.argmin(a.mean(0)) if q == 1 else np.argmax(a.mean(0)); return a[:, k]
cu, cl = out['UMH'][0][0], out['LapAvg'][0][0]
for q, nm in [(0, 'PRI'), (1, 'VoI'), (2, 'Cov')]:
    u = per_img(0, cu, q)
    for ref, rv in (('MS', per_img(0, [0, 0, 1, 0], q)), ('LapAvg-CV', per_img(1, cl, q))):
        b = (u < rv) if q == 1 else (u > rv)
        print(f'UMH-CV vs {ref:9s} {nm}: diff {np.mean(u-rv):+.4f} wins {b.mean()*100:.0f}% p={wilcoxon(u, rv).pvalue:.3g}')
