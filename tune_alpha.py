"""Select representation weights c (alpha_r = c_r / vol_r) on BSDS500 *val* by grid search over the simplex."""
import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[_v]="1"
import sys, glob, itertools, numpy as np, scipy.io as sio
from multiprocessing import Pool
from skimage import io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import unified_operator, spectral_embedding, njw_cluster
from representations import build_all
from metrics import evaluate
ROOT='./data/BSDS500/BSDS500/data'; REPS=['COL','TEX','MS','BD']; KS=[3,5,8,12,20]
step=4
GRID=[np.array(c)/step for c in itertools.product(range(step+1),repeat=4) if sum(c)==step]
def one(iid):
    img=io.imread(f'{ROOT}/images/val/{iid}.jpg')
    gt=sio.loadmat(f'{ROOT}/groundTruth/val/{iid}.mat')['groundTruth']
    gts=[gt[0,i]['Segmentation'][0,0] for i in range(gt.shape[1])]
    sp,reps,_=build_all(img)
    R=[reps[r] for r in REPS]; vol=[r.degree().sum() for r in R]
    out=np.zeros((len(GRID),len(KS),3))
    for g,c in enumerate(GRID):
        idx=[i for i in range(4) if c[i]>0]
        Th=unified_operator([R[i] for i in idx],alphas=[c[i]/vol[i] for i in idx])[0]
        _,U=spectral_embedding(Th,max(KS))
        for j,K in enumerate(KS): out[g,j]=evaluate(njw_cluster(U,K)[sp],gts)
    return out
if __name__=='__main__':
    ids=sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{ROOT}/images/val/*.jpg'))[:int(sys.argv[1])]
    with Pool(2) as p: res=np.stack(p.map(one,ids,chunksize=1))
    np.savez('./results/tune_alpha.npz',res=res,grid=np.array(GRID),KS=KS,ids=ids)
    m=res.mean(0)  # grid x K x 3
    score=m[:,:,2].max(1)  # covering ODS
    order=np.argsort(-score)
    for g in order[:8]: print(GRID[g], f'Cov_ods={score[g]:.4f} PRI_ods={m[g,:,0].max():.4f} VoI_ods={m[g,:,1].min():.4f}')
    eq=[i for i,c in enumerate(GRID) if np.allclose(c,0.25)][0]
    print('balanced',GRID[eq],f'Cov_ods={score[eq]:.4f}')
