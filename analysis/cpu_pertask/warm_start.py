"""T47 smoke: does a cheap warm start cut the GHK work in the per-task CPU fit (T46)? Showcase truth A, N x J x T
simulated per seed, the product's fit stages (loose L-BFGS-B with none's spread held at 0, FD Hessian, Newton
finish, Hessian again). Arms, all on the same likelihood object (same draws):
  A0  b = 0, taste SDs 0.5, equal shares (a real cold start)
  A   the product's start: MNL utilities as they are, taste SDs 0.5, equal shares (run.py)
  B   MNL utilities scaled to the probit scale: x sqrt((TVAR + 0.25 E|x|^2) / TVAR) (probit errors already have
      the logit variance pi^2/6; the factor undoes the attenuation by taste spread at the 0.5 start)
  C   the engine at resolution="low" (orthant.cdf order=0): utilities + one common brand/flavor/pack share logit,
      forward differences, from B's start; then GHK with all three shares at that level
Per arm: warm-stage time and engine calls, L-BFGS iterations / GHK evaluations, Newton-finish evaluations,
Hessians, wall time, final LL (own Genz order and a common order at the truth), max |shelf share - truth|,
utility error vs truth. modal run warm_start.py [--seeds 1,2,3 --J 12]"""
import json

import modal

from hess_diag import image

app = modal.App("choson-warm-start")
img = image.add_local_python_source("hess_diag").add_local_file(
    "/home/ubuntu/projects/boaz/modal/orthant.py", "/root/orthant.py")


def make(seed, N, T, J):
    from dataclasses import asdict

    import numpy as np

    from conjoint.cbc import simulate as S
    from conjoint.cbc.data import CbcData

    design, truth = S.showcase_design(), S.showcase_truth()
    rng = np.random.default_rng(20261104 + seed)
    prof = S.shelf_tasks(rng, design, S.SHOWCASE_SKUS, N, T, J)
    y, _ = S.simulate(rng, design, truth, prof)
    D = CbcData.from_long(S.to_long(design, prof, y), design)
    return D, truth, dict(asdict(truth), names=design.names)


@app.function(image=img, cpu=4, memory=8192, timeout=3 * 3600)
def one_seed(seed, N=1000, J=12, T=10, M=256, arms=("A0", "A", "B", "C")):
    import math
    import multiprocessing as mp
    import time
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import torch
    from scipy.optimize import minimize

    import orthant
    from conjoint.cbc import mnp
    from conjoint.cbc.mnl import fit_mnl
    from conjoint.cbc.simulate import TVAR
    from conjoint.cbc.simulator import Simulator

    torch.set_num_threads(4)
    D, truth, tdict = make(seed, N, T, J)
    Df = D.split_last()[0]
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=M, likelihood="task", budget_mb=3000)
    P = D.design.n_params
    base_lik = mnp.make_lik(Df, spec)

    class Counted:
        def __init__(self, lk):
            self.lk, self.n = lk, 0

        def __getattr__(self, k):
            return getattr(self.lk, k)

        def __call__(self, *a, **kw):
            self.n += 1
            return self.lk(*a, **kw)

    lik = Counted(base_lik)
    th_true = mnp.theta_from_truth(truth, P, spec)
    bounds0 = mnp.theta_bounds(P, spec)
    i_none = P + D.design.names.index("none")

    def hold_none(th0):
        th0 = th0.copy()
        bounds, free = list(bounds0), np.ones(len(th0), bool)
        th0[i_none], bounds[i_none], free[i_none] = bounds[i_none][0], (bounds[i_none][0], bounds[i_none][0]), False
        return th0, bounds, free

    t0 = time.time()
    mnl = fit_mnl(Df.X, Df.y_fit, Df.avail)
    mnl_s = time.time() - t0
    X = np.asarray(Df.X, float)
    av = np.asarray(Df.avail, bool) if Df.avail is not None else np.ones(X.shape[:-1], bool)
    ex2 = float((X ** 2).sum(-1)[av].mean())
    scale = math.sqrt((TVAR + 0.25 * ex2) / TVAR)

    pool = ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"))

    def engine_ll(th):
        with torch.no_grad():
            eta, cov = base_lik._moments(torch.as_tensor(th, dtype=torch.float64), slice(0, base_lik.N))
        en, cn = eta.numpy(), cov.numpy()
        parts = np.array_split(np.arange(len(en)), 4)
        p = np.concatenate([f.result() for f in [pool.submit(orthant.cdf, en[ix], cn[ix], order=0) for ix in parts]])
        return float(np.log(np.clip(p, 1e-300, None)).sum())

    def warm_engine(th_start):
        sl = slice(2 * P, 2 * P + 3)
        calls = [0]

        def full(x):
            th = th_start.copy()
            th[:P], th[sl] = x[:P], x[P]
            return th

        def f(x, h=1e-5):
            l0 = engine_ll(full(x))
            g = np.empty(len(x))
            for k in range(len(x)):
                e = np.zeros(len(x))
                e[k] = h
                g[k] = (engine_ll(full(x + e)) - l0) / h
            calls[0] += 1 + len(x)
            return -l0 / N, -g / N

        x0 = np.r_[th_start[:P], 0.0]
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * P + [mnp.U_BOUNDS],
                     options=dict(maxiter=100, ftol=1e-8, gtol=1e-5))
        return full(r.x), dict(engine_calls=calls[0], engine_nit=int(r.nit), engine_ll=float(-r.fun * N),
                               u_common=float(r.x[P]), engine_msg=str(r.message))

    def starts(arm):
        t = time.time()
        info = {}
        if arm == "A0":
            th = mnp.theta_start(P, spec)
        elif arm == "A":
            th = mnp.theta_start(P, spec, b0=mnl["b"])
        else:
            th = mnp.theta_start(P, spec, b0=np.asarray(mnl["b"]) * scale)
            if arm == "C":
                th, _, _ = hold_none(th)
                th, info = warm_engine(th)
        return th, time.time() - t + (mnl_s if arm != "A0" else 0.0), info

    # common yardstick: Genz order at the truth, same draws
    def common_ll(th):
        base_lik.set_order(th_true)
        return float(base_lik(th, grad=False)[0].sum())

    sim_truth = Simulator(_result(D, spec, th_true, mnp), truth=tdict, n_draws=2)
    shelf = sim_truth.design.meta["shelf"]
    tr_sh = np.asarray(sim_truth.all_shares(shelf, ("truth",))["truth"][0])

    out = dict(seed=seed, N=N, J=J, T=T, M=M, mnl_s=mnl_s, scale_B=scale, arms={})
    for arm in arms:
        th0, warm_s, info = starts(arm)
        th0, bounds, free = hold_none(th0)
        lik.n = 0
        ll_start = float(base_lik(th0)[0].sum())
        t0 = time.time()
        fit = mnp.fit(lik, th0, ftol=3e-6, max_rounds=2, bounds=bounds)
        t_fit = time.time() - t0
        n_fit = lik.n
        t1 = time.time()
        H = mnp.neg_hessian(lik, fit["theta"], free)
        n_h1 = lik.n - n_fit
        fin = mnp.newton_finish(lik, fit["theta"], H, free=free, bounds=bounds)
        n_fin = fin["n_eval"]
        hess = 1
        if fin["gain"] > 0:
            mnp.neg_hessian(lik, fin["theta"], free)
            hess = 2
        t_fin = time.time() - t1
        th = fin["theta"]
        sim = Simulator(_result(D, spec, th, mnp), n_draws=2)
        m_sh = np.asarray(sim.all_shares(shelf, ("model",))["model"][0])
        db = np.abs(th[:P] - th_true[:P])
        rec = dict(warm_s=warm_s, **info, ll_start=ll_start, lbfgs_nit=fit["n_iter"], lbfgs_evals=n_fit,
                   rounds=fit["rounds"], fit_s=t_fit, ll_loose=fit["ll"], finish_evals=n_fin, finish_gain=fin["gain"],
                   finish_converged=fin["converged"], hessians=hess, hessian_evals_each=n_h1, finish_s=t_fin,
                   ghk_evals_excl_hessian=n_fit + n_fin, ghk_evals_total=lik.n,
                   wall_s=warm_s + t_fit + t_fin, ll=fin["ll"], ll_common=common_ll(th),
                   share_maxabs_pts=float(100 * np.abs(m_sh - tr_sh).max()),
                   share_mae_pts=float(100 * np.abs(m_sh - tr_sh).mean()),
                   b_mae=float(db.mean()), b_max=float(db.max()), theta=th.tolist())
        out["arms"][arm] = rec
        print(seed, arm, {k: v for k, v in rec.items() if k != "theta"}, flush=True)
    pool.shutdown()
    return out


def _result(D, spec, th, mnp):
    import numpy as np

    return dict(meta=dict(design=D.design.to_dict(), settings=dict(taste=spec.taste, error_shares=list(spec.shares))),
                params=dict(theta=dict(est=list(map(float, th)), cov=np.zeros((len(th), len(th))).tolist())),
                baselines={})


@app.local_entrypoint()
def main(seeds: str = "1,2,3", j: int = 12, out_file: str = "out_warm_start.json"):
    out = [c.get() for c in [one_seed.spawn(int(s), J=j) for s in seeds.split(",")]]
    json.dump(out, open(out_file, "w"), indent=1)
