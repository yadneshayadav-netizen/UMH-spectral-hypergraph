import sys, numpy as np
from scipy.stats import wilcoxon
for f in sys.argv[1:]:
    d = np.load(f); arr = d['arr']; M = list(d['methods']); print('==', f.split('/')[-1])
    def pi(m, q):
        a = arr[:, M.index(m), :, q]; mk = np.nanmean(a, 0); k = np.nanargmin(mk) if q == 1 else np.nanargmax(mk); return a[:, k]
    for ref in ['LapAvg-tuned', 'MS', 'COL', 'UMH-tuned-g', 'FH', 'CoReg-COL+MS']:
        s = f'UMH-tuned vs {ref:13s}'
        for q, nm in enumerate(['PRI', 'VoI', 'Cov', 'F']):
            u, r = pi('UMH-tuned', q), pi(ref, q); ok = ~(np.isnan(u) | np.isnan(r))
            s += f' {nm} {np.mean(u[ok]-r[ok]):+.3f} (p={wilcoxon(u[ok], r[ok]).pvalue:.1g})'
        print(s)
