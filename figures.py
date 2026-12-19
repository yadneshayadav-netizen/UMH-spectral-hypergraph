"""Figures for the paper: degree-share maps, qualitative results, metric-vs-K curves, robustness."""
import os, sys, numpy as np, scipy.io as sio
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import io, segmentation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from umh import unified_operator, single_operator, spectral_embedding, njw_cluster
from representations import build_all
import run_bsds as rb
rb.KNN = 8; rb.NSEG = 600

ROOT = rb.ROOT; FIG = 'figures'; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
REPS = rb.REPS
main = np.load('./results/test_main.npz'); methods = list(main['methods']); KS = list(main['KS'])
arr = main['arr']


def ods_k(m):
    return KS[int(np.argmax(arr[:, methods.index(m), :, 2].mean(0)))]


def load(iid, split='test'):
    img = io.imread(f'{ROOT}/images/{split}/{iid}.jpg')
    gt = sio.loadmat(f'{ROOT}/groundTruth/{split}/{iid}.mat')['groundTruth']
    return img, [gt[0, i]['Segmentation'][0, 0] for i in range(gt.shape[1])]


# 1) degree-share maps m_r(v)
iid = '100039'
img, gts = load(iid)
sp, reps, extra = build_all(img)
R = [reps[r] for r in REPS]
_, d, M, _ = unified_operator(R)
fig, ax = plt.subplots(1, 5, figsize=(7.2, 1.25))
ax[0].imshow(img); ax[0].set_title('image')
for i, r in enumerate(REPS):
    im = ax[i + 1].imshow(M[i][sp], cmap='viridis', vmin=0, vmax=0.6); ax[i + 1].set_title(f'$m_{{\\mathrm{{{r}}}}}(v)$')
for a in ax: a.axis('off')
cb = fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01)
fig.savefig(f'{FIG}/degree_shares.pdf', bbox_inches='tight'); plt.close(fig)
print('share stats', [(r, float(M[i].min()), float(M[i].mean()), float(M[i].max())) for i, r in enumerate(REPS)])

# 2) qualitative comparison
show = ['Ncut-RAG', 'MS', 'LapAvg-tuned', 'UMH-tuned']
ids = ['100039', '108004', '160067', '296028']
fig, axes = plt.subplots(len(ids), 2 + len(show), figsize=(7.2, 0.95 * len(ids)))
for row, iid in enumerate(ids):
    img, gts = load(iid)
    sp, reps, extra = build_all(img)
    ops = rb.operators(reps, extra)
    axes[row, 0].imshow(img)
    axes[row, 1].imshow(segmentation.mark_boundaries(np.ones_like(img, float), gts[0], color=(0, 0, 0)))
    for c, m in enumerate(show):
        K = ods_k(m)
        _, U = spectral_embedding(ops[m], K)
        lab = njw_cluster(U, K)[sp]
        axes[row, 2 + c].imshow(segmentation.mark_boundaries(img, lab, color=(1, 0, 0)))
for c, t in enumerate(['image', 'human'] + [f'{m}\n(K={ods_k(m)})' for m in show]):
    axes[0, c].set_title(t, fontsize=7)
for a in axes.ravel(): a.axis('off')
fig.subplots_adjust(wspace=0.03, hspace=0.05)
fig.savefig(f'{FIG}/qualitative.pdf', bbox_inches='tight', dpi=200); plt.close(fig)

# 3) Covering / PRI versus K
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2))
for m, st in [('Ncut-RAG', 'k:'), ('MS', 'b--'), ('EarlyFusion', 'g-.'), ('LapAvg-tuned', 'm-'), ('UMH', 'c-'), ('UMH-tuned', 'r-')]:
    j = methods.index(m)
    for q, a in zip((2, 0), ax):
        a.plot(KS, arr[:, j, :, q].mean(0), st, label=m, lw=1.2, marker='o', ms=2.5)
ax[0].set_ylabel('Covering'); ax[1].set_ylabel('PRI')
for a in ax: a.set_xlabel('number of segments $K$'); a.grid(alpha=.3)
ax[1].legend(fontsize=6.5, ncol=2)
fig.savefig(f'{FIG}/vs_K.pdf', bbox_inches='tight'); plt.close(fig)

# 4) robustness
if os.path.exists('./results/robustness.npz'):
    rr = np.load('./results/robustness.npz'); out, pert, G = rr['out'], rr['pert'], rr['gammas']
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for mi, (name, st) in enumerate([('UMH', 'r-o'), ('LapAvg', 'm--s')]):
        cov = [out[:, mi, g].mean(0)[:, 2].max() for g in range(len(G))]
        ax[0].plot(G, cov, st, label=name, ms=3)
        ax[1].plot(G[1:], pert[:, mi, 1:, 0].mean(0), st, label=f'{name}: $\\|\\Theta-\\Theta_0\\|_2$', ms=3)
        if mi == 0:
            rho = pert[:, 0, 1:, 1].mean(0)
            ax[1].plot(G[1:], 2 * (1 - np.sqrt(1 - rho)) + rho, 'k:', label='UMH bound (Thm. 3)')
    ax[0].set_xlabel(r'noise weight $\gamma$'); ax[0].set_ylabel('Covering (ODS)'); ax[0].legend(fontsize=7)
    ax[1].set_xlabel(r'noise weight $\gamma$'); ax[1].set_ylabel('operator change'); ax[1].legend(fontsize=6.5)
    for a in ax: a.grid(alpha=.3)
    fig.savefig(f'{FIG}/robustness.pdf', bbox_inches='tight'); plt.close(fig)
print('figures done')
