"""T50: 95% range coverage of the paid-tier per-task CPU fit (conjoint run(), as in production, no HB). Truth A
(showcase), N = 1,000, 12 per task, T = 10 (9 fitted), one simulated survey per seed, Modal CPU 4 cores (fit_cpu).

Pre-registered (2026-11-11), before any result:
  ranges scored: parameters (est +- 1.96 SE from the reported covariance; entries held at a box edge have SE 0) and
  the simulator's ranges as users see them (2.5-97.5 percentiles of 200 parameter draws): shelf shares (20 SKUs +
  none) and diversion when each of 3 SKUs is removed (shelf SKUs 0, 1, 4: Volt Original 250ml and 500ml, a near-copy
  pair, and Surge Berry 250ml).
  groups: mean tastes (8 attribute levels + price), none's mean, taste spreads (9; none's held at 0, excluded), error shares (3),
  shelf shares, diversion.
  pass: a group passes if the exact 95% CI of its coverage (Clopper-Pearson, ignoring within-dataset correlation,
  so read it as optimistic) contains 0.95. Fail low (< 0.90 point estimate) = ranges too narrow: do not show
  that group's ranges on CPU fits as they are.
modal run coverage.py --seeds 101-120"""
import json

import modal

from hess_diag import image

app = modal.App("choson-coverage")
img = image.add_local_python_source("hess_diag", "finish_h1")


@app.function(image=img, cpu=4, memory=8192, timeout=2 * 3600)
def one(seed, N=1000, J=12, T=10, M=256, remove=(0, 1, 4)):
    import time

    import numpy as np
    import torch

    from conjoint.cbc import mnp
    from conjoint.cbc import simulate as S
    from conjoint.cbc.run import run
    from conjoint.cbc.simulator import Simulator
    from dataclasses import asdict
    from finish_h1 import make

    torch.set_num_threads(4)
    D = make("A", seed, N, T, J)
    truth = S.showcase_truth()
    tdict = dict(asdict(truth), names=D.design.names)
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=M, likelihood="task", budget_mb=3000)
    t0 = time.time()
    res, _, _ = run(D, spec, hb_iters=0, holdout_last=True, log=lambda s: None)
    fit_s = time.time() - t0
    P = D.design.n_params
    th = np.array(res["params"]["theta"]["est"])
    se = np.sqrt(np.clip(np.diag(np.array(res["params"]["theta"]["cov"])), 0, None))
    tt = mnp.theta_from_truth(truth, P, spec)
    names = mnp.theta_names(D.design.names, spec)
    par = [dict(name=n, est=float(e), se=float(s), truth=float(v), hit=bool(abs(e - v) <= 1.96 * s))
           for n, e, s, v in zip(names, th, se, tt)]

    sim = Simulator(res, truth=tdict)
    shelf = sim.design.meta["shelf"]
    sh = sim.shares(shelf, ("model", "truth"))
    shares = [dict(alt=a, est=m["est"], lo=m["lo"], hi=m["hi"], truth=t["est"], hit=bool(m["lo"] <= t["est"] <= m["hi"]))
              for a, m, t in zip(sh["alternatives"], sh["models"]["model"], sh["models"]["truth"])]
    div = []
    for i in remove:
        r = sim.remove(shelf, i, ("model", "truth"))
        for a, m, t in zip(r["alternatives"], r["models"]["model"]["diversion"], r["models"]["truth"]["diversion"]):
            div.append(dict(removed=r["removed"], alt=a, est=m["est"], lo=m["lo"], hi=m["hi"], truth=t["est"],
                            hit=bool(m["lo"] <= t["est"] <= m["hi"])))
    out = dict(seed=seed, fit_s=fit_s, total_s=time.time() - t0, warnings=res["fit"]["warnings"],
               at_bounds=[names[i] for i in mnp.at_bounds(th, P, spec)], params=par, shares=shares, diversion=div)
    print(seed, round(fit_s), "s", sum(p["hit"] for p in par), "/", len(par), "params,",
          sum(s["hit"] for s in shares), "/", len(shares), "shares", flush=True)
    return out


@app.local_entrypoint()
def main(seeds: str = "101-120", out_file: str = "out_coverage.json"):
    a, b = (int(x) for x in seeds.split("-")) if "-" in seeds else (int(seeds), int(seeds))
    out = []
    for c in [one.spawn(s) for s in range(a, b + 1)]:
        try:
            out.append(c.get())
        except Exception as e:                                         # keep the others
            print("seed failed:", type(e).__name__, str(e)[:200], flush=True)
    json.dump(out, open(out_file, "w"), indent=1)
