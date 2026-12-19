"""Cross-dataset evaluation (BSDS500 test, Weizmann 1-object, Weizmann 2-object) including the deep view.
All weights are taken from BSDS500 (validation or train+val CV); nothing is tuned on Weizmann.
usage: python run_v3.py DATASET OUT.npz"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_v] = "1"
import sys, time, numpy as np
from multiprocessing import Pool
from skimage import segmentation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import single_operator, spectral_embedding, njw_cluster
from representations import build_all
from metrics import evaluate
from extra_methods import umh_weighted, knn_graph, region_graph, coreg_embedding
import datasets as D

KS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
FH_SCALES = [50, 100, 200, 300, 500, 800, 1200, 2000, 3000, 5000, 8000, 12000]
R4 = ['COL', 'TEX', 'MS', 'BD']
W = {'val4': [0.25, 0, 0.75, 0], 'cv4u': [0.125, 0, 0.75, 0.125], 'cv4l': [0.125, 0, 0.875, 0]}


def metrics(seg, gts):
    return np.append(evaluate(seg, gts), D.object_fmeasure(seg, gts))


def run_one(iid):
    img, gts, fm = D.load(DS, iid, 'test', deep=True)
    sp, reps, extra = build_all(img, deep=fm)
    R = [reps[r] for r in R4]; Ts = [single_operator(r) for r in R]
    ops = {'Ncut-RAG': single_operator(extra['RAG'])}
    for r, T in zip(R4, Ts): ops[r] = T
    ops['DEEP'] = single_operator(reps['DEEP'])
    ops['LapAvg'] = sum(Ts) / 4
    ops['UMH'] = umh_weighted(R, [0.25] * 4)
    ops['LapAvg-tuned'] = sum(c * T for c, T in zip(W['val4'], Ts) if c > 0)
    ops['UMH-tuned'] = umh_weighted(R, W['val4'])
    ops['LapAvg-CV'] = sum(c * T for c, T in zip(W['cv4l'], Ts) if c > 0)
    ops['UMH-CV'] = umh_weighted(R, W['cv4u'])
    colg = knn_graph(extra['feat'][0], 8, extra['loc']); msg = region_graph(reps['MS'], sp)
    ops['UMH-tuned-g'] = umh_weighted([colg, R[1], msg, R[3]], W['val4'])
    R5 = R + [reps['DEEP']]; T5 = Ts + [ops['DEEP']]
    ops['LapAvg+DEEP'] = sum(c * T for c, T in zip(W5L, T5) if c > 0)
    ops['UMH+DEEP'] = umh_weighted(R5, W5U)
    out = {}
    for m, T in ops.items():
        _, U = spectral_embedding(T, max(KS))
        out[m] = np.array([metrics(njw_cluster(U, K)[sp], gts) for K in KS])
    out['CoReg-COL+MS'] = np.array([metrics(njw_cluster(coreg_embedding([Ts[0], Ts[2]], K), K)[sp], gts) for K in KS])
    out['FH'] = np.array([metrics(segmentation.felzenszwalb(img, scale=s, sigma=0.8, min_size=50), gts) for s in FH_SCALES])
    return iid, out


if __name__ == '__main__':
    DS, OUT = sys.argv[1], sys.argv[2]
    t5 = np.load('./results/tune5.npz'); g = t5['grid']; r = t5['res']
    W5U = g[np.argmax(r[:, 0, :, :, 2].mean(0).max(1))]; W5L = g[np.argmax(r[:, 1, :, :, 2].mean(0).max(1))]
    print('5-view weights UMH', W5U, 'LapAvg', W5L)
    ids = D.ids(DS, 'test'); t0 = time.time()
    with Pool(2) as p: results = p.map(run_one, ids, chunksize=1)
    methods = list(results[0][1].keys())
    arr = np.stack([np.stack([x[1][m] for m in methods]) for x in results])  # img x method x K x 4
    np.savez(OUT, arr=arr, methods=methods, ids=[x[0] for x in results], KS=KS, W5U=W5U, W5L=W5L)
    print(f'done {DS}: {len(ids)} images in {time.time()-t0:.0f}s')
