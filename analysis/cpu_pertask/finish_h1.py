"""T48: drop the first finite-difference Hessian from the per-task fit's finish. From one loose L-BFGS-B fit (same
likelihood, draws and Genz order), the old finish (FD Hessian, Newton finish, FD Hessian again) vs the new one
(Newton finish from L-BFGS-B's curvature estimate, FD Hessian, one more finish on it as a check, Hessian again only
if that moves). Per case: gradient evaluations, Hessians, time, final LL, max |d theta|, smallest eigenvalue of H,
ratio of curvature-based SEs. Truths A / B (hess_diag), Modal CPU 4 cores. modal run finish_h1.py"""
import json

import modal

from hess_diag import TRUTHS, image

app = modal.App("choson-finish-h1")
img = image.add_local_python_source("hess_diag")
CASES = [("A", 1, 12), ("A", 2, 12), ("A", 3, 12), ("B", 1, 12), ("B", 2, 12), ("A", 1, 20)]


def make(key, seed, N, T, J):
    import numpy as np

    from conjoint.cbc import simulate as S
    from conjoint.cbc.data import CbcData

    t = TRUTHS[key]
    design = S.showcase_design()
    truth = S.showcase_truth() if t is None else S.Truth(b=t["b"], sd=t["sd"], shares=t["shares"])
    rng = np.random.default_rng((20261104 if t is None else t["seed"]) + seed)
    prof = S.shelf_tasks(rng, design, S.SHOWCASE_SKUS, N, T, J)
    y, _ = S.simulate(rng, design, truth, prof)
    return CbcData.from_long(S.to_long(design, prof, y), design)


@app.function(image=img, cpu=4, memory=8192, timeout=2 * 3600)
def case(key, seed, J, N=1000, T=10, M=256):
    import time

    import numpy as np
    import torch

    from conjoint.cbc import mnp
    from conjoint.cbc.mnl import fit_mnl

    torch.set_num_threads(4)
    D = make(key, seed, N, T, J)
    Df = D.split_last()[0]
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=M, likelihood="task", budget_mb=3000)
    P = D.design.n_params

    class Counted:
        def __init__(self, lk):
            self.lk, self.n = lk, 0

        def __getattr__(self, k):
            return getattr(self.lk, k)

        def __call__(self, *a, **kw):
            self.n += 1
            return self.lk(*a, **kw)

    lik = Counted(mnp.make_lik(Df, spec))
    mnl = fit_mnl(Df.X, Df.y_fit, Df.avail)
    th0 = mnp.theta_start(P, spec, b0=mnl["b"])
    bounds, free = mnp.theta_bounds(P, spec), np.ones(len(th0), bool)
    i = P + D.design.names.index("none")
    th0[i], bounds[i], free[i] = bounds[i][0], (bounds[i][0], bounds[i][0]), False
    t = time.time()
    fit = mnp.fit(lik, th0, ftol=3e-6, max_rounds=2, bounds=bounds)
    out = dict(key=key, seed=seed, N=N, J=J, loose_s=time.time() - t, loose_evals=lik.n, ll_loose=fit["ll"])

    def summarize(name, th, H, n, s, hess, extra):
        w = np.linalg.eigvalsh(H)
        out[name] = dict(evals=n, hessians=hess, seconds=s, ll=float(lik.lk(th, grad=False)[0].sum()),
                         eig_min=float(w[0]), eig_max=float(w[-1]), theta=th.tolist(),
                         se=np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None)).tolist(), **extra)

    # old
    lik.n, t = 0, time.time()
    H = mnp.neg_hessian(lik, fit["theta"], free)
    fin = mnp.newton_finish(lik, fit["theta"], H, free=free, bounds=bounds)
    hess = 1
    if fin["gain"] > 0:
        H = mnp.neg_hessian(lik, fin["theta"], free)
        hess = 2
    summarize("old", fin["theta"], H, lik.n, time.time() - t, hess,
              dict(gain=fin["gain"], finish_evals=fin["n_eval"]))

    # new
    lik.n, t = 0, time.time()
    B0 = mnp.lbfgs_curvature(fit, free)
    fin = mnp.newton_finish(lik, fit["theta"], B0, free=free, bounds=bounds)
    H = mnp.neg_hessian(lik, fin["theta"], free)
    chk = mnp.newton_finish(lik, fin["theta"], H, free=free, bounds=bounds)
    hess, th, gain = 1, fin["theta"], fin["gain"]
    if chk["gain"] > 0:
        H = mnp.neg_hessian(lik, chk["theta"], free)
        hess, th, gain = 2, chk["theta"], gain + chk["gain"]
    summarize("new", th, H, lik.n, time.time() - t, hess,
              dict(gain=gain, finish_evals=fin["n_eval"], check_evals=chk["n_eval"], check_gain=chk["gain"],
                   check_pred=chk["predicted"], b0_eig=[float(x) for x in np.linalg.eigvalsh(B0)[[0, -1]]]))
    o, n = out["old"], out["new"]
    out["cmp"] = dict(dll=n["ll"] - o["ll"], max_dtheta=float(np.abs(np.array(n["theta"]) - o["theta"]).max()),
                      se_ratio_range=[float(x) for x in np.percentile(
                          np.array(n["se"]) / np.array(o["se"]), [0, 50, 100])],
                      time_saved_s=o["seconds"] - n["seconds"], evals_saved=o["evals"] - n["evals"])
    print(json.dumps({k: v for k, v in out.items() if k not in ("old", "new")}), flush=True)
    return out


@app.local_entrypoint()
def main(only: str = "", out_file: str = "out_finish_h1.json"):
    cases = [CASES[int(i)] for i in only.split(",")] if only else CASES
    out = [c.get() for c in [case.spawn(*k) for k in cases]]
    json.dump(out, open(out_file, "w"), indent=1)
