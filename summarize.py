import sys, numpy as np
d = np.load(sys.argv[1]); arr, methods, KS = d['arr'], list(d['methods']), d['KS']
print(f"{len(d['ids'])} images, mean nodes {np.mean(d['nnodes']) if 'nnodes' in d else 0:.0f}")
print(f"{'method':14s} | {'PRI ods':>7s} {'(K)':>4s} {'ois':>6s} | {'VoI ods':>7s} {'(K)':>4s} {'ois':>6s} | {'Cov ods':>7s} {'(K)':>4s} {'ois':>6s}")
for j, m in enumerate(methods):
    a = arr[:, j]  # img x K x 3
    mk = a.mean(0)
    s = f"{m:14s} |"
    for q, best in ((0, np.argmax), (1, np.argmin), (2, np.argmax)):
        ko = best(mk[:, q]); ois = (a[:, :, q].max(1) if q != 1 else a[:, :, q].min(1)).mean()
        s += f" {mk[ko, q]:7.3f} {KS[ko]:4d} {ois:6.3f} |"
    print(s)
