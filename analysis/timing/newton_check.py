"""Newton finish vs float64 L-BFGS polish after a converged float32 GPU fit (2026-11-15). One H100, T41 shape (shelf
72, 12 per task, N = 2000 x 15, panel, diagonal + shares on brand / flavor / pack), data from scale_j.build
(independent errors, as in the 8 H100 run). From the same float32 theta: (a) the change in conjoint run.py
(curvature, then Newton steps), (b) the old path (L-BFGS polish, 200-iteration cap, then curvature). Reports time,
log-likelihood and range (SE) agreement. Cost ceiling: timeout 2400 s x ~$4.10/h = $2.75.

    cd analysis/timing && PYTHONPATH=~/projects/conjoint/src modal run newton_check.py
"""
import json
import time
from pathlib import Path

import numpy as np

from scale_j import CONFIGS, build, image

HERE = Path(__file__).resolve().parent
import modal
app = modal.App("orthant-rfc-newton-check")


def _se(mnp, H, th, P, spec, free):
    keep = free.copy()
    keep[[i for i in mnp.at_bounds(th, P, spec) if free[i]]] = False
    k = keep[free]
    se = np.full(len(th), np.nan)
    se[keep] = np.sqrt(np.clip(np.diag(np.linalg.pinv(H[np.ix_(k, k)])), 0, None))
    return se


@app.function(image=image.add_local_python_source("scale_j"), gpu="H100", timeout=2400)
def check(cfg):
    from dataclasses import replace
    from conjoint.cbc import mnp
    from conjoint.cbc.mnl import fit_mnl
    out = {}
    def say(k, v):
        out[k] = v
        print(json.dumps({k: v}), flush=True)
    name, nb, nf, npk, J, likelihood = cfg
    D = build(nb, nf, npk, J)
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=1024, device="cuda",
                       dtype="float32", budget_mb=30000)
    P = D.design.n_params
    mnl = fit_mnl(D.X, D.y_fit, D.avail)
    th0 = mnp.theta_start(P, spec, b0=mnl["b"])
    bounds, free = mnp.theta_bounds(P, spec), np.ones(len(th0), bool)
    t0 = time.time()
    f32 = mnp.fit(mnp.make_lik(D, spec), th0, bounds=bounds)
    say("float32", dict(min=(time.time() - t0) / 60, ll=f32["ll"], converged=bool(f32["converged"]),
                        iterations=f32["n_iter"], message=str(f32["message"])))
    lik = mnp.make_lik(D, replace(spec, dtype="float64"))
    lik.set_order(f32["theta"])
    # (a) the change: curvature at the float32 answer, Newton steps, curvature again if it moved
    t0 = time.time()
    H = mnp.neg_hessian(lik, f32["theta"], free)
    fin = mnp.newton_finish(lik, f32["theta"], H, free=free, bounds=bounds)
    if fin["gain"] > 0:
        H = mnp.neg_hessian(lik, fin["theta"], free)
    tha, sea = fin["theta"], _se(mnp, H, fin["theta"], P, spec, free)
    say("newton", dict(min=(time.time() - t0) / 60, ll=fin["ll"], gain=fin["gain"], steps=fin["n_iter"],
                       evaluations=fin["n_eval"], converged=bool(fin["converged"])))
    # (b) the old path: L-BFGS polish in float64 (200-iteration cap), then curvature
    t0 = time.time()
    pol = mnp.fit(lik, f32["theta"], max_iter=200, bounds=bounds)
    t_pol = time.time() - t0
    H = mnp.neg_hessian(lik, pol["theta"], free)
    seb = _se(mnp, H, pol["theta"], P, spec, free)
    say("polish", dict(min=(time.time() - t0) / 60, polish_min=t_pol / 60, ll=pol["ll"], gain=pol["ll"] - f32["ll"],
                       iterations=pol["n_iter"], converged=bool(pol["converged"])))
    ok = np.isfinite(sea) & np.isfinite(seb)
    say("compare", dict(ll_newton_minus_polish=fin["ll"] - pol["ll"],
                        max_abs_theta_diff=float(np.abs(tha - pol["theta"]).max()),
                        max_abs_theta_diff_in_se=float(np.nanmax(np.abs(tha - pol["theta"])[ok] / seb[ok])),
                        se_ratio_range=[float(np.min(sea[ok] / seb[ok])), float(np.max(sea[ok] / seb[ok]))],
                        n_se=int(ok.sum())))
    return out


@app.local_entrypoint()
def main():
    r = check.remote(CONFIGS[0])
    (HERE / "newton_check.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))
