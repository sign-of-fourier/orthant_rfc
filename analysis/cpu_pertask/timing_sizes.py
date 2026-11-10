"""The product's per-task CPU fit (run(), no HB, Newton finish) on Modal CPU at fit_cpu's size (4 cores, 8 GB):
warnings and outputs vs truth on truths A and B (hess_diag.py), and times at 3 sizes for MODAL_CPU_MAX and TASK_FIT_S
(conjoint src/conjoint/api/tiers.py, main.py). Showcase shelf; N x J x T varied. modal run timing_sizes.py"""
import json

import modal

from hess_diag import image, make

app = modal.App("choson-cpu-timing")
RUNS = [("A", 1000, 12, 10, True), ("B", 1000, 12, 10, True), ("A", 1000, 20, 10, False), ("A", 3000, 12, 10, False)]


@app.function(image=image.add_local_python_source("hess_diag"), cpu=4, memory=8192, timeout=3 * 3600)
def timed(key, N, J, T, with_outputs, M=256):
    import copy
    import resource
    import time

    import numpy as np
    import torch

    from conjoint.cbc import mnp
    from conjoint.cbc.run import run
    from conjoint.cbc.simulator import Simulator

    torch.set_num_threads(4)
    D, truth = make(key, N, T, J)
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=M, likelihood="task", budget_mb=3000)
    lik = mnp.make_lik(D.split_last()[0], spec)
    t = time.time()
    lik(mnp.theta_start(D.design.n_params, spec))
    one = time.time() - t
    del lik
    logs = []
    t0 = time.time()
    res, _, _ = run(D, spec, hb_iters=0, holdout_last=True, log=lambda s: (print(s, flush=True), logs.append(s)))
    out = dict(key=key, N=N, J=J, T=T, units=N * T * J * J, eval_s=one, total_s=time.time() - t0,
               timings=res["meta"]["timings"], iterations=res["fit"]["iterations"], warnings=res["fit"]["warnings"],
               log=logs, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               theta=res["params"]["theta"]["est"],
               se=np.sqrt(np.clip(np.diag(np.array(res["params"]["theta"]["cov"])), 0, None)).tolist())
    if with_outputs:
        rr = copy.deepcopy(res)
        rr["params"]["theta"]["cov"] = np.zeros_like(np.array(rr["params"]["theta"]["cov"])).tolist()
        sim = Simulator(rr, truth=truth, n_draws=2)
        shelf = sim.design.meta["shelf"]
        a = sim.all_shares(shelf, ("model", "truth"))
        m, tr = np.asarray(a["model"][0]), np.asarray(a["truth"][0])
        dm, dt = [], []
        for i in range(len(shelf)):
            r = sim.remove(shelf, i, ("model", "truth"))["models"]
            dm.append([x["est"] for x in r["model"]["diversion"]])
            dt.append([x["est"] for x in r["truth"]["diversion"]])
        dm, dt = np.array(dm), np.array(dt)
        out["outputs"] = dict(shelf_mae_pts=float(100 * np.abs(m - tr).mean()), none_model=float(m[-1]),
                              none_truth=float(tr[-1]), diversion_tv_pts=float(50 * np.abs(dm - dt).sum(1).mean()))
    return out


@app.local_entrypoint()
def main(only: str = "", out_file: str = "out_timing_sizes.json"):
    runs = [RUNS[int(i)] for i in only.split(",")] if only else RUNS
    calls = [timed.spawn(*r) for r in runs]
    out = [c.get() for c in calls]
    json.dump(out, open(out_file, "w"), indent=1)
    for o in out:
        print(json.dumps({k: v for k, v in o.items() if k not in ("theta", "se")}))
