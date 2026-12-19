import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
T = np.load('./results/grid8_test.npz'); grid = T['grid']; res = T['res']
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
vals = [res[:, mi, :, :, 2].mean(0).max(1) for mi in range(2)]
lo, hi = min(v[[i for i, c in enumerate(grid) if c[1] == 0]].min() for v in vals), max(v.max() for v in vals)
for mi, nm in enumerate(['UMH', 'LapAvg']):
    M = np.full((9, 9), np.nan)
    for g, c in enumerate(grid):
        if c[1] == 0: M[int(round(c[3] * 8)), int(round(c[0] * 8))] = vals[mi][g]
    im = ax[mi].imshow(M, origin='lower', cmap='viridis', vmin=lo, vmax=hi, extent=[-1/16, 1+1/16, -1/16, 1+1/16])
    ax[mi].set_title(f'{nm} (TEX weight 0)'); ax[mi].set_xlabel(r'$c_{\rm COL}$'); ax[mi].set_ylabel(r'$c_{\rm BD}$')
    ax[mi].text(0, 0, 'MS', ha='center', va='center', color='w', fontsize=7)
    b = np.nanargmax(M); ax[mi].plot((b % 9) / 8, (b // 9) / 8, 'r*', ms=8)
fig.colorbar(im, ax=ax, fraction=0.025, label='Covering (ODS)')
fig.savefig('figures/weight_landscape.pdf', bbox_inches='tight')
