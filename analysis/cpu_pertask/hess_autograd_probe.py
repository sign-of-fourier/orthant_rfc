import sys, time, numpy as np, torch
sys.path.insert(0, "/home/ubuntu/projects/orthant_rfc/analysis/cpu_pertask")
from finish_h1 import make
from conjoint.cbc import mnp
from conjoint.cbc.mnl import fit_mnl
from torch.func import jacrev, grad
torch.set_num_threads(2)
D = make("A", 1, 100, 10, 12); Df = D.split_last()[0]
spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=256, likelihood="task", budget_mb=300)
P = D.design.n_params; lik = mnp.make_lik(Df, spec)
th = mnp.theta_start(P, spec, b0=fit_mnl(Df.X, Df.y_fit, Df.avail)["b"]); th[2*P:] = [0.3, 0.8, 0.3]
free = np.ones(len(th), bool); free[P + D.design.names.index("none")] = False; idx = np.flatnonzero(free)
lik.set_order(th); lik(th)
T = torch.as_tensor(th, dtype=torch.float64)
def ad(ch):
    H = 0
    for lo in range(0, lik.N, ch):
        r = slice(lo, lo + ch)
        H = H + jacrev(grad(lambda x: lik._chunk_ll(x, r).sum()))(T)
    return H
res = {}
for rep in range(2):
    for name, f in [("FD", lambda: mnp.neg_hessian(lik, th, free)), ("AD4", lambda: ad(4)), ("AD6", lambda: ad(6)), ("grad", lambda: lik(th))]:
        t = time.time(); f(); res.setdefault(name, []).append(time.time() - t)
print({k: [round(x, 2) for x in v] for k, v in res.items()})
