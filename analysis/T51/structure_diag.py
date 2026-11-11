import sys, math, numpy as np, torch
sys.path.insert(0, "/home/ubuntu/projects/multivariate_probit/src")
from multivariate_probit import orthant
from conjoint.cbc import mnp
torch.set_num_threads(2)
print("tier", orthant.tier)
def ghk(A, C, M=16384, seed=1):
    a, C = torch.as_tensor(A), torch.as_tensor(C)
    perm = mnp.genz_order(a, C); a, C = mnp.permute(a, C, perm)
    L = torch.linalg.cholesky(C); d = a.shape[1]
    base = torch.quasirandom.SobolEngine(d - 1, scramble=True, seed=seed).draw(M, dtype=torch.float64)
    out = []
    for lo in range(0, len(a), 20):
        w = torch.remainder(base[None] + torch.rand((len(a[lo:lo+20]), 1, d - 1), dtype=torch.float64), 1.0)
        out.append((torch.logsumexp(mnp.ghk(a[lo:lo+20, None, :], L[lo:lo+20], w), 1) - math.log(M)).numpy())
    return np.concatenate(out)
def case(name, R, d, n=300, seed=7):
    rng = np.random.default_rng(seed)
    X = np.c_[np.ones(n), rng.standard_normal((n, 3))]; eta = X @ rng.normal(0, .5, (4, d))
    Y = (eta + rng.multivariate_normal(np.zeros(d), R, n) > 0); s = 2. * Y - 1
    A = s * eta; C = s[:, :, None] * s[:, None, :] * R[None]
    ref = ghk(A, C)
    for kw in [dict(resolution="highest", dup_corr=0.0), dict(resolution="highest"), dict(resolution="high"), dict(resolution="ovus")]:
        p = orthant.cdf(np.ascontiguousarray(A), np.ascontiguousarray(C), **{k: v for k, v in kw.items()})
        e = np.log(np.clip(p, 1e-300, None)) - ref
        print(f"{name:28s} d={d:2d} {str(kw):45s} med|e| {np.median(np.abs(e)):.4f}  p<=0: {(p<=0).sum():3d}/{n}  p>1: {(p>1).sum()}  sum e {e.sum():+.1f}")
for d in (8, 12):
    rng = np.random.default_rng(51 + d)
    l1 = rng.uniform(.2, .7, d); l2 = rng.uniform(.2, .7, d) * rng.choice([-1, 1], d)
    R = np.outer(l1, l1) + np.outer(l2, l2); np.fill_diagonal(R, 1)
    case("T51 2-factor, mixed signs", R, d)
    R1 = np.outer(l1, l1); np.fill_diagonal(R1, 1)
    case("1-factor, all positive", R1, d)
    Re = np.full((d, d), 0.3); np.fill_diagonal(Re, 1)
    case("equicorrelated 0.3", Re, d)
