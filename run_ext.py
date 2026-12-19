"""Extended experiments on a BSDS500 split.
usage: python run_ext.py MODE OUT.npz [nseg k hops]
MODE: 'baselines' (graph counterparts, SAS-style, Co-reg, FH) or 'sens' (UMH-tuned + MS only)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, time, glob, numpy as np, scipy.io as sio
from multiprocessing import Pool
from skimage import io, segmentation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import single_operator, spectral_embedding, njw_cluster
from representations import build_all, node_features
from metrics import evaluate
from extra_methods import *

ROOT = './data/BSDS500/BSDS500/data'; SPLIT = 'test'
KS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
FH_SCALES = [50, 100, 200, 300, 500, 800, 1200, 2000, 3000, 5000, 8000, 12000]


def cluster_eval(U, sp, gts, n_base=None):
    res = []
    for K in KS:
        lab = njw_cluster(U, K)
        if n_base is not None: lab = lab[:n_base]
        res.append(evaluate(lab[sp], gts))
    return np.array(res)


def run_one(iid):
    img = io.imread(f'{ROOT}/images/{SPLIT}/{iid}.jpg')
    gt = sio.loadmat(f'{ROOT}/groundTruth/{SPLIT}/{iid}.mat')['groundTruth']
    gts = [gt[0, i]['Segmentation'][0, 0] for i in range(gt.shape[1])]
    sp, reps, extra = build_all(img, NSEG, KNN, HOPS)
    R = [reps[r] for r in REPS]
    out = {}
    out['UMH-tuned'] = cluster_eval(spectral_embedding(umh_weighted(R, C_TUNED), 30)[1], sp, gts)
    out['MS'] = cluster_eval(spectral_embedding(single_operator(reps['MS']), 30)[1], sp, gts)
    if MODE == 'baselines':
        mean_lab, tex, pos = extra['feat']
        loc = extra['loc']
        colg = knn_graph(mean_lab, KNN, loc, name='COL-g')
        msg = region_graph(reps['MS'], sp)
        out['COL-g'] = cluster_eval(spectral_embedding(single_operator(colg), 30)[1], sp, gts)
        out['MS-g'] = cluster_eval(spectral_embedding(single_operator(msg), 30)[1], sp, gts)
        out['UMH-tuned-g'] = cluster_eval(spectral_embedding(umh_weighted([colg, R[1], msg, R[3]], C_TUNED), 30)[1], sp, gts)
        n = sp.max() + 1
        out['SAS-style'] = cluster_eval(spectral_embedding(sas_operator(img, sp, None), 30)[1], sp, gts, n_base=n)
        Ts_all = [single_operator(r) for r in R]
        for name, Ts in (('CoReg-all', Ts_all), ('CoReg-COL+MS', [Ts_all[0], Ts_all[2]])):
            res = []
            for K in KS:
                U = coreg_embedding(Ts, K)
                res.append(evaluate(njw_cluster(U, K)[sp], gts))
            out[name] = np.array(res)
        out['FH'] = np.array([evaluate(segmentation.felzenszwalb(img, scale=s, sigma=0.8, min_size=50), gts) for s in FH_SCALES])
    return iid, out


if __name__ == '__main__':
    MODE, OUT = sys.argv[1], sys.argv[2]
    NSEG, KNN, HOPS = (int(x) for x in sys.argv[3:6]) if len(sys.argv) > 5 else (600, 8, 3)
    MAXI = int(sys.argv[6]) if len(sys.argv) > 6 else 10**9
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{ROOT}/images/{SPLIT}/*.jpg'))[:MAXI]
    t0 = time.time()
    with Pool(2) as pool:
        results = pool.map(run_one, ids, chunksize=1)
    methods = list(results[0][1].keys())
    arr = np.stack([np.stack([r[1][m] for m in methods]) for r in results])
    np.savez(OUT, arr=arr, methods=methods, ids=[r[0] for r in results], KS=KS, params=[NSEG, KNN, HOPS])
    print(f'done {MODE} {NSEG},{KNN},{HOPS}: {len(ids)} images in {time.time()-t0:.0f}s')
