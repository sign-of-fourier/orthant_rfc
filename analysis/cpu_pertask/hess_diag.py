"""Why every per-task CPU fit warns "The data cannot pin down every quantity" (sandwich H has an eigenvalue <= 0).
For truth A (the showcase) and truth B (different means, spreads, shares; larger none spread), on Modal CPU (4 cores,
as fit_cpu): the product's run() (shares, diversion vs truth, warnings), then at its estimate: H's eigenvalues and
the worst direction, the asymmetry of the finite-difference H, and the same after a tight refit (same draws and
variable order). modal run hess_diag.py"""
import json

import modal

app = modal.App("choson-hess-diag")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
         .add_local_python_source("conjoint"))

TRUTHS = {
    "A": None,                                           # simulate.showcase_truth(), seed 20261104
    "B": dict(b=[0.5, -0.2, 0.1, -0.3, 0.2, 0.3, -0.2, 0.5, -1.2, 0.3],
              sd=[0.4, 0.7, 0.3, 0.6, 0.8, 0.4, 0.6, 0.6, 0.5, 1.2],
              shares=dict(brand=0.15, flavor=0.25, pack=0.30, product=0.30), seed=20261110),
}


def make(key, N, T, J):
    from dataclasses import asdict

    import numpy as np

    from conjoint.cbc import simulate as S
    from conjoint.cbc.data import CbcData

    t = TRUTHS[key]
    design = S.showcase_design()
    truth = S.showcase_truth() if t is None else S.Truth(b=t["b"], sd=t["sd"], shares=t["shares"])
    rng = np.random.default_rng(20261104 if t is None else t["seed"])
    prof = S.shelf_tasks(rng, design, S.SHOWCASE_SKUS, N, T, J)
    y, _ = S.simulate(rng, design, truth, prof)
    D = CbcData.from_long(S.to_long(design, prof, y), design)
    return D, dict(asdict(truth), names=design.names)


def hess(lik, th, free, h):
    import numpy as np

    idx = np.flatnonzero(free)
    H = np.empty((len(idx), len(idx)))
    for k, i in enumerate(idx):
        e = np.zeros(len(th))
        e[i] = h
        H[k] = -(lik(th + e)[1] - lik(th - e)[1])[idx] / (2 * h)
    asym = float(np.abs(H - H.T).max() / np.abs(H).max())
    return (H + H.T) / 2, asym


def eig_report(H, names):
    import numpy as np

    w, U = np.linalg.eigh(H)
    v = U[:, 0]
    top = np.argsort(-np.abs(v))[:5]
    # also in correlation form (scale-free): which pair is nearly collinear
    d = np.sqrt(np.abs(np.diag(H)))
    wc = np.linalg.eigvalsh(H / np.outer(d, d))
    return dict(eig=[float(x) for x in w[:4]], eig_max=float(w[-1]), eig_corr=[float(x) for x in wc[:3]],
                worst=[(names[i], round(float(v[i]), 3)) for i in top])


@app.function(image=image, cpu=4, memory=8192, timeout=3600)
def diag(key, N=1000, T=10, J=12, M=256):
    import copy
    import time

    import numpy as np
    import torch
    from scipy.optimize import minimize

    from conjoint.cbc import mnp
    from conjoint.cbc.run import run
    from conjoint.cbc.simulator import Simulator

    torch.set_num_threads(4)
    D, truth = make(key, N, T, J)
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=M, likelihood="task", budget_mb=3000)
    t0 = time.time()
    res, _, _ = run(D, spec, hb_iters=0, holdout_last=True, log=print)
    out = dict(key=key, run_s=time.time() - t0, timings=res["meta"]["timings"],
               warnings=res["fit"]["warnings"])

    Df, _, _ = D.split_last()
    lik = mnp.make_lik(Df, spec)
    names = mnp.theta_names(D.design.names, spec)
    P = D.design.n_params
    th = np.array(res["params"]["theta"]["est"])
    free = np.ones(len(th), bool)
    free[P + D.design.names.index("none")] = False
    fn = [n for n, f in zip(names, free) if f]
    lik.set_order(th)
    ll0, g0 = lik(th)
    H, asym = hess(lik, th, free, 1e-4)
    out["loose"] = dict(ll=float(ll0.sum()), grad_inf=float(np.abs(g0[free]).max()), fd_asym=asym, **eig_report(H, fn))
    print(key, "loose", out["loose"], flush=True)

    bounds = mnp.theta_bounds(P, spec)
    bounds[P + D.design.names.index("none")] = (th[P + D.design.names.index("none")],) * 2
    n_eval = [0]

    def f(x):
        ll, g = lik(x)
        n_eval[0] += 1
        return -ll.sum() / lik.N, -g / lik.N

    t1 = time.time()
    r = minimize(f, th, jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=400, gtol=1e-9, ftol=1e-15, maxcor=30))
    th2 = r.x
    ll2, g2 = lik(th2)
    H2, asym2 = hess(lik, th2, free, 1e-4)
    H3, _ = hess(lik, th2, free, 1e-3)
    out["tight"] = dict(ll=float(ll2.sum()), gain=float(ll2.sum() - ll0.sum()), n_iter=int(r.nit), n_eval=n_eval[0],
                        s=time.time() - t1, msg=str(r.message), grad_inf=float(np.abs(g2[free]).max()), fd_asym=asym2,
                        moved=[(n, round(float(a), 3), round(float(b), 3)) for n, a, b in zip(names, th, th2)
                               if abs(a - b) > 0.05],
                        **eig_report(H2, fn), eig_h1e3=[float(x) for x in np.linalg.eigvalsh(H3)[:3]])
    print(key, "tight", out["tight"], flush=True)

    # shares / diversion vs truth at the loose and the tight estimate (no ranges needed: zero covariance)
    def outputs(theta):
        rr = copy.deepcopy(res)
        rr["params"]["theta"]["est"] = list(map(float, theta))
        rr["params"]["theta"]["cov"] = np.zeros((len(theta), len(theta))).tolist()
        sim = Simulator(rr, truth=truth, n_draws=2)
        shelf = sim.design.meta["shelf"]
        a = sim.all_shares(shelf, ("model", "truth"))
        dm, dt = [], []
        for i in range(len(shelf)):
            m = sim.remove(shelf, i, ("model", "truth"))["models"]
            dm.append([x["est"] for x in m["model"]["diversion"]])
            dt.append([x["est"] for x in m["truth"]["diversion"]])
        dm, dt = np.array(dm), np.array(dt)
        return dict(shelf_mae_pts=float(100 * np.abs(a["model"][0] - a["truth"][0]).mean()),
                    none_share_model=float(a["model"][0][-1]) if len(a["model"][0]) > len(shelf) else None,
                    diversion_tv_pts=float(50 * np.abs(dm - dt).sum(1).mean()))

    out["outputs_loose"] = outputs(th)
    out["outputs_tight"] = outputs(th2)
    out["theta_loose"], out["theta_tight"], out["names"] = th.tolist(), th2.tolist(), names
    out["se_loose"] = np.sqrt(np.clip(np.diag(np.array(res["params"]["theta"]["cov"])), 0, None)).tolist()
    return out


@app.local_entrypoint()
def main():
    calls = [diag.spawn(k) for k in TRUTHS]
    out = [c.get() for c in calls]
    json.dump(out, open("out_hess_diag.json", "w"), indent=1)
    for o in out:
        print(json.dumps({k: v for k, v in o.items() if not k.startswith(("theta", "se_", "names"))}, indent=1))
