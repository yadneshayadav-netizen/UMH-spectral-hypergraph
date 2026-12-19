"""Robustness to an uninformative (pure-noise) representation, and empirical check of the perturbation bound."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, glob, numpy as np, scipy.io as sio
from multiprocessing import Pool
from skimage import io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import unified_operator, single_operator, spectral_embedding, njw_cluster
from representations import build_all, knn_hypergraph
from metrics import evaluate
ROOT = './data/BSDS500/BSDS500/data'; REPS = ['COL', 'TEX', 'MS', 'BD']; KS = [3, 5, 8, 12, 20]
GAMMAS = [0.0, 0.25, 0.5, 1.0, 2.0]  # weight of the noise representation relative to one real representation


def one(iid):
    rng = np.random.default_rng(int(iid))
    img = io.imread(f'{ROOT}/images/test/{iid}.jpg')
    gt = sio.loadmat(f'{ROOT}/groundTruth/test/{iid}.mat')['groundTruth']
    gts = [gt[0, i]['Segmentation'][0, 0] for i in range(gt.shape[1])]
    sp, reps, extra = build_all(img)
    n = sp.max() + 1
    noise = knn_hypergraph(rng.normal(size=(n, 3)), 8, name='NOISE', allowed=extra['loc'])
    R = [reps[r] for r in REPS]
    vol = [r.degree().sum() for r in R]; vn = noise.degree().sum()
    Ts = [single_operator(r) for r in R]; Tn = single_operator(noise)
    out = np.zeros((2, len(GAMMAS), len(KS), 3)); pert = np.zeros((2, len(GAMMAS), 3))
    for gi, g in enumerate(GAMMAS):
        # UMH (volume balanced, each real rep weight 1, noise weight g)
        if g == 0:
            Tu = unified_operator(R)[0]; Tl = sum(Ts) / 4
        else:
            Tu, d, M, _ = unified_operator(R + [noise], alphas=[1 / v for v in vol] + [g / vn])
            Tl = (sum(Ts) + g * Tn) / (4 + g)
        if gi == 0:
            Tu0, Tl0 = Tu, Tl
            _, U0u = spectral_embedding(Tu0, 20); _, U0l = spectral_embedding(Tl0, 20)
        for mi, T in enumerate((Tu, Tl)):
            _, U = spectral_embedding(T, max(KS))
            for j, K in enumerate(KS):
                out[mi, gi, j] = evaluate(njw_cluster(U, K)[sp], gts)
            T0, U0 = (Tu0, U0u) if mi == 0 else (Tl0, U0l)
            # subspace distance of the leading 8-dim embedding
            s = np.linalg.svd(U0[:, :8].T @ U[:, :8], compute_uv=False)
            sin = np.sqrt(max(0, 1 - s.min() ** 2))
            if g == 0:
                pert[mi, gi] = [0, 0, sin]
            else:
                rho = M[-1].max() if mi == 0 else g / (4 + g)
                pert[mi, gi] = [np.linalg.norm(T - T0, 2), rho, sin]
    return out, pert


if __name__ == '__main__':
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{ROOT}/images/test/*.jpg'))[:int(sys.argv[1])]
    with Pool(2) as p:
        res = p.map(one, ids, chunksize=1)
    out = np.stack([r[0] for r in res]); pert = np.stack([r[1] for r in res])
    np.savez('./results/robustness.npz', out=out, pert=pert, gammas=GAMMAS, KS=KS, ids=ids)
    for mi, name in enumerate(['UMH', 'LapAvg']):
        for gi, g in enumerate(GAMMAS):
            m = out[:, mi, gi].mean(0)
            print(f'{name:7s} gamma={g:4.2f} Cov_ods={m[:,2].max():.4f} PRI_ods={m[:,0].max():.4f} VoI_ods={m[:,1].min():.4f} '
                  f'||dTheta||={pert[:,mi,gi,0].mean():.3f} rho={pert[:,mi,gi,1].mean():.3f} sin8={pert[:,mi,gi,2].mean():.3f}')
