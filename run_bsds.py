"""Run all methods on a BSDS500 split; saves per-image metrics for each K.
usage: python run_bsds.py SPLIT OUT.npz [max_images] [k] [nseg]"""
import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[_v]="1"
import sys, time, glob, numpy as np, scipy.io as sio
from multiprocessing import Pool
from skimage import io
sys.path.insert(0, os.path.dirname(__file__))
from umh import Hypergraph, unified_operator, single_operator, laplacian_average, spectral_embedding, njw_cluster
from representations import build_all, knn_hypergraph
from metrics import evaluate

ROOT = './data/BSDS500/BSDS500/data'
KS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
REPS = ['COL', 'TEX', 'MS', 'BD']


def zs(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def best_weights(path):
    t = np.load(path); m = t['res'].mean(0)
    return t['grid'][np.argmax(m[:, :, 2].max(1))]


C_UMH = best_weights('./results/tune_alpha.npz')
C_LAP = best_weights('./results/tune_lapavg.npz')


def operators(reps, extra):
    ops = {}
    ops['Ncut-RAG'] = single_operator(extra['RAG'])
    for r in REPS:
        ops[r] = single_operator(reps[r])
    mean_lab, tex, pos = extra['feat']
    ops['EarlyFusion'] = single_operator(knn_hypergraph(np.hstack([zs(mean_lab), zs(tex)]), KNN, allowed=extra['loc']))
    allr = [reps[r] for r in REPS]
    ops['LapAvg'] = laplacian_average(allr)
    ops['UMH-unbal'] = unified_operator(allr, balance=False)[0]
    ops['UMH'] = unified_operator(allr)[0]
    vol = [r.degree().sum() for r in allr]
    idx = [i for i in range(4) if C_UMH[i] > 0]
    ops['UMH-tuned'] = unified_operator([allr[i] for i in idx], alphas=[C_UMH[i] / vol[i] for i in idx])[0]
    ops['LapAvg-tuned'] = sum(C_LAP[i] * single_operator(allr[i]) for i in range(4) if C_LAP[i] > 0)
    for r in REPS:  # leave-one-out ablation
        ops[f'UMH-{r}'] = unified_operator([reps[q] for q in REPS if q != r])[0]
    return ops


def run_one(iid):
    img = io.imread(f'{ROOT}/images/{SPLIT}/{iid}.jpg')
    gt = sio.loadmat(f'{ROOT}/groundTruth/{SPLIT}/{iid}.mat')['groundTruth']
    gts = [gt[0, i]['Segmentation'][0, 0] for i in range(gt.shape[1])]
    t0 = time.time()
    sp, reps, extra = build_all(img, NSEG, KNN)
    t_build = time.time() - t0
    out, times = {}, {}
    for name, Th in operators(reps, extra).items():
        t1 = time.time()
        _, U = spectral_embedding(Th, max(KS))
        res = []
        for K in KS:
            lab = njw_cluster(U, K)
            res.append(evaluate(lab[sp], gts))
        out[name] = np.array(res); times[name] = time.time() - t1
    # non-graph reference: k-means on node features
    from sklearn.cluster import KMeans
    mean_lab, tex, pos = extra['feat']
    X = np.hstack([zs(mean_lab), zs(tex), zs(pos)])
    out['FeatKMeans'] = np.array([evaluate(KMeans(K, n_init=4, random_state=0).fit_predict(X)[sp], gts) for K in KS])
    return iid, out, t_build, times, sp.max() + 1


if __name__ == '__main__':
    SPLIT, OUT = sys.argv[1], sys.argv[2]
    MAXI = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    KNN = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    NSEG = int(sys.argv[5]) if len(sys.argv) > 5 else 600
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{ROOT}/images/{SPLIT}/*.jpg'))[:MAXI]
    t0 = time.time()
    with Pool(2) as pool:
        results = pool.map(run_one, ids, chunksize=1)
    methods = list(results[0][1].keys())
    arr = np.stack([np.stack([r[1][m] for m in methods]) for r in results])  # img x method x K x 3
    np.savez(OUT, arr=arr, methods=methods, ids=[r[0] for r in results], KS=KS,
             tbuild=[r[2] for r in results], nnodes=[r[4] for r in results],
             tspec=np.array([[r[3].get(m, np.nan) for m in methods] for r in results]))
    print(f'done {len(ids)} images in {time.time()-t0:.0f}s')
