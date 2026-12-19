import sys, numpy as np
d = np.load(sys.argv[1]); arr, M, KS = d['arr'], list(d['methods']), list(d['KS'])
print(f"{len(d['ids'])} images")
print(f"{'method':14s} | PRI ods  ois | VoI ods  ois | Cov ods  ois | F ods  ois")
for j, m in enumerate(M):
    a = arr[:, j]; mk = np.nanmean(a, 0); s = f"{m:14s} |"
    for q in range(4):
        if q == 1: o, i = mk[:, q].min(), np.nanmin(a[:, :, q], 1).mean()
        else: o, i = mk[:, q].max(), np.nanmax(a[:, :, q], 1).mean()
        s += f" {o:.3f} {i:.3f} |"
    print(s)
