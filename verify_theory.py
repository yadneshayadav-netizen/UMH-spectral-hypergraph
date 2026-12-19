"""Numerical checks of every proposition stated in the paper."""
import numpy as np, itertools, sys
sys.path.insert(0, './code')
from umh import Hypergraph, unified_operator, single_operator

rng = np.random.default_rng(1)
n = 30
def rand_hg(m, smin=2, smax=6):
    E = [rng.choice(n, rng.integers(smin, smax + 1), replace=False) for _ in range(m)]
    # ensure coverage
    E += [np.array([i, (i + 1) % n]) for i in range(n)]
    return Hypergraph(n, E, rng.uniform(0.1, 2, len(E)))

ok = True
def check(name, cond):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"); ok &= bool(cond)

reps = [rand_hg(40), rand_hg(25, 3, 8), rand_hg(0)]
alphas = [0.7, 1.3, 0.5]
Th, d, M, _ = unified_operator(reps, alphas=alphas)
Delta = np.eye(n) - Th
ev = np.linalg.eigvalsh(Delta)
check("P1: spectrum of Delta in [0,1]", ev.min() > -1e-10 and ev.max() < 1 + 1e-10)
check("P1: Delta sqrt(d) = 0", np.allclose(Delta @ np.sqrt(d), 0))

# Lemma (vertex-adaptive decomposition)
T = sum(np.diag(np.sqrt(M[r])) @ single_operator(reps[r]) @ np.diag(np.sqrt(M[r])) for r in range(3))
check("Lemma: Theta = sum_r M_r^1/2 Theta_r M_r^1/2", np.allclose(T, Th))
check("Lemma: sum_r m_r(v) = 1", np.allclose(M.sum(0), 1))

# Energy identity
f = rng.normal(size=n)
g = f / np.sqrt(d)
E = 0
for a, r in zip(alphas, reps):
    for e, w, de in zip(r.edges, r.w, r.delta):
        E += a * w / de * sum((g[u] - g[v]) ** 2 for u, v in itertools.combinations(e, 2))
check("P2: energy identity", np.isclose(f @ Delta @ f, E))

# Normalized multi-representation cut identity + relaxation bound
S = rng.random(n) < 0.4
volS, volSc, volV = d[S].sum(), d[~S].sum(), d.sum()
cut = sum(a * w / de * (S[e].sum() * (~S[e]).sum()) for a, r in zip(alphas, reps) for e, w, de in zip(r.edges, r.w, r.delta))
ncut = cut * (1 / volS + 1 / volSc)
fS = np.where(S, np.sqrt(volSc / (volS * volV)), -np.sqrt(volS / (volSc * volV))) * np.sqrt(d)
check("P2: f_S^T Delta f_S = NMCut(S)", np.isclose(fS @ Delta @ fS, ncut))
check("P2: ||f_S||=1, f_S _|_ sqrt(d)", np.isclose(fS @ fS, 1) and abs(fS @ np.sqrt(d)) < 1e-10)
check("P2: lambda_2 <= NMCut(S)", ev[1] <= ncut + 1e-12)

# Graph special case: 2-uniform -> Delta = L_sym/2 of A = sum alpha_r A_r
gs = []
for _ in range(2):
    Eg = [np.array(p) for p in itertools.combinations(range(n), 2) if rng.random() < 0.2]
    Eg += [np.array([i, (i + 1) % n]) for i in range(n)]
    gs.append(Hypergraph(n, Eg, rng.uniform(0.1, 2, len(Eg))))
ga = [0.4, 1.1]
Thg, dg, _, _ = unified_operator(gs, alphas=ga)
A = np.zeros((n, n))
for a, gr in zip(ga, gs):
    for e, w in zip(gr.edges, gr.w):
        A[e[0], e[1]] += a * w; A[e[1], e[0]] += a * w
D = A.sum(1)
Lsym = np.eye(n) - A / np.sqrt(np.outer(D, D))
check("P3: graph case Delta = L_sym(sum alpha A)/2", np.allclose(np.eye(n) - Thg, Lsym / 2))

# Corollary: proportional degrees -> Laplacian averaging
# build reps whose degree vectors are proportional: regular-like via scaling weights per rep
# (verify identity Theta = sum c_r Theta_r when M_r constant)
Th1 = single_operator(gs[0]); Th2 = single_operator(gs[1])
# construct second rep = copy of first with weights*3 -> degrees proportional
g3 = Hypergraph(n, gs[0].edges, gs[0].w * 3)
Thc, _, Mc, _ = unified_operator([gs[0], g3], alphas=[1, 1])
check("Cor: proportional degrees -> weighted Laplacian averaging", np.allclose(Thc, 0.25 * Th1 + 0.75 * single_operator(g3)))

# Robustness bound: ||Theta - Theta_{\r}|| <= 2(1-sqrt(1-rho)) + rho
for r in range(3):
    rest = [reps[i] for i in range(3) if i != r]; ra = [alphas[i] for i in range(3) if i != r]
    Thm, _, _, _ = unified_operator(rest, alphas=ra)
    rho = M[r].max()
    lhs = np.linalg.norm(Th - Thm, 2)
    bound = 2 * (1 - np.sqrt(1 - rho)) + rho
    check(f"P5: removal of rep {r}: {lhs:.3f} <= {bound:.3f} <= 3rho={3*rho:.3f}", lhs <= bound + 1e-10 and bound <= 3 * rho + 1e-12)
# random stress test of the bound
viol = 0
for t in range(300):
    R = [rand_hg(rng.integers(0, 40), 2, 8) for _ in range(3)]
    al = rng.uniform(0.05, 3, 3)
    Tt, _, Mt, _ = unified_operator(R, alphas=al)
    Tm, _, _, _ = unified_operator(R[1:], alphas=al[1:])
    rho = Mt[0].max()
    viol += np.linalg.norm(Tt - Tm, 2) > 2 * (1 - np.sqrt(1 - rho)) + rho + 1e-10
check(f"P5: stress test 300 random instances, violations={viol}", viol == 0)
print("ALL PASS" if ok else "SOME FAILED")

# K-way relaxation: sum of K smallest eigenvalues <= sum_k cut(S_k)/vol(S_k)
viol = 0
for t in range(200):
    K = int(rng.integers(2, 6)); lab = rng.integers(0, K, n)
    if len(np.unique(lab)) < K: continue
    val = 0
    for k in range(K):
        S = lab == k
        cut = sum(a * w / de * (S[e].sum() * (~S[e]).sum()) for a, r in zip(alphas, reps) for e, w, de in zip(r.edges, r.w, r.delta))
        g = S / np.sqrt(d[S].sum()); fk = np.sqrt(d) * g
        assert np.isclose(fk @ Delta @ fk, cut / d[S].sum())
        val += cut / d[S].sum()
    viol += ev[:K].sum() > val + 1e-10
check(f"P2(iii): K-way relaxation bound, violations={viol}", viol == 0)
