"""T49: exact Hessian by autograd (torch.func jacrev(grad), chunks of respondents) vs the finite-difference Hessian
(2 gradients per free entry) the per-task fit uses for its finish and ranges. Truth A, N = 1,000, 12 and 20 per task,
at the truth's theta, Modal CPU 4 cores (fit_cpu). Times alternated, 2 reps; peak RSS; max relative difference.
Local probe first: hess_autograd_probe.py (N = 100, 2 cores: ~1.5x). modal run hess_autograd.py"""
import json

import modal

from hess_diag import image

app = modal.App("choson-hess-autograd")
img = image.add_local_python_source("hess_diag", "finish_h1")


@app.function(image=img, cpu=4, memory=8192, timeout=3600)
def bench(J, N=1000, T=10, M=256, chunks=(4, 8, 16), reps=2):
    import resource
    import time

    import numpy as np
    import torch
    from torch.func import grad, jacrev

    from conjoint.cbc import mnp
    from conjoint.cbc import simulate as S
    from finish_h1 import make

    torch.set_num_threads(4)
    D = make("A", 1, N, T, J)
    Df = D.split_last()[0]
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=M, likelihood="task", budget_mb=3000)
    P = D.design.n_params
    lik = mnp.make_lik(Df, spec)
    th = mnp.theta_from_truth(S.showcase_truth(), P, spec)
    free = np.ones(len(th), bool)
    free[P + D.design.names.index("none")] = False
    idx = np.flatnonzero(free)
    lik.set_order(th)
    lik(th)
    Tth = torch.as_tensor(th, dtype=torch.float64)

    def ad(ch):
        H = 0
        for lo in range(0, lik.N, ch):
            r = slice(lo, lo + ch)
            H = H + jacrev(grad(lambda x: lik._chunk_ll(x, r).sum()))(Tth)
        return -H.numpy()[np.ix_(idx, idx)]

    rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out = dict(J=J, N=N, default_chunk=lik.chunk, times={}, rss_after={}, reldiff={})
    Hfd = None
    for _ in range(reps):
        for name, f in [("fd", lambda: mnp.neg_hessian(lik, th, free)), ("grad", lambda: lik(th))] + \
                       [(f"ad{c}", (lambda c=c: ad(c))) for c in chunks]:
            t = time.time()
            r = f()
            out["times"].setdefault(name, []).append(time.time() - t)
            out["rss_after"][name] = rss()
            if name == "fd":
                Hfd = r
            elif name.startswith("ad"):
                out["reldiff"][name] = float(np.abs(r - Hfd).max() / np.abs(Hfd).max())
            print(J, name, out["times"][name][-1], flush=True)
    return out


@app.local_entrypoint()
def main(out_file: str = "out_hess_autograd.json"):
    out = [c.get() for c in [bench.spawn(J) for J in (12, 20)]]
    json.dump(out, open(out_file, "w"), indent=1)
    for o in out:
        print(json.dumps({k: v for k, v in o.items()}))
