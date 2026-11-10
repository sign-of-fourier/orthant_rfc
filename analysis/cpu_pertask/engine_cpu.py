"""Does the engine beat per-task GHK inside the CPU fit at 16-20 products per task (T27: GHK needs 6-23x the engine's
time for the same accuracy from d = 16)? Modal CPU, 4 cores, as fit_cpu. Showcase truth A, 200 respondents x 10
tasks, at the 1,000 x 20 fit's estimate (out_timing_sizes.json). Per task: probability error vs GHK at M = 16,384,
and time; per fit evaluation (log-likelihood + gradient, 22 free parameters): GHK by autograd vs the engine by
central finite differences (1 + 2 x 22 value calls). modal run engine_cpu.py"""
import json

import modal

from hess_diag import image, make

app = modal.App("choson-engine-cpu")
img = image.add_local_python_source("hess_diag").add_local_file(
    "/home/ubuntu/projects/boaz/modal/orthant.py", "/root/orthant.py")
N_FREE = 22


@app.function(image=img, cpu=4, memory=8192, timeout=3600)
def bench(J, THETA, N=200, T=10):
    import math
    import time

    import numpy as np
    import torch

    import orthant
    from conjoint.cbc import mnp

    torch.set_num_threads(4)
    D, _ = make("A", N, T, J)
    Df = D.split_last()[0]
    out = dict(J=J, d=J)

    def lik_for(M):
        spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=M, likelihood="task",
                           budget_mb=3000)
        lk = mnp.make_lik(Df, spec)
        lk.set_order(np.array(THETA))
        return lk

    lk = lik_for(256)
    th = torch.as_tensor(THETA, dtype=torch.float64)
    with torch.no_grad():
        eta, cov = lk._moments(th, slice(0, lk.N))
        eta, cov = mnp.permute(eta, cov, lk.perm)
    rows = eta.shape[0]
    out["rows"] = rows
    K = lk.K
    out["d"] = K

    def ghk_p(M, seed):
        w = torch.quasirandom.SobolEngine(K - 1, scramble=True, seed=seed).draw(M, dtype=torch.float64)
        L, ps, step = torch.linalg.cholesky(cov), [], max(1, 4_000_000 // (M * K))
        with torch.no_grad():
            for lo in range(0, rows, step):
                s = slice(lo, lo + step)
                lw = mnp.ghk(eta[s, None, :], L[s], w[None].expand(len(eta[s]), -1, -1)[..., :K - 1])
                ps.append((torch.logsumexp(lw, 1) - math.log(M)).exp())
        return torch.cat(ps).numpy()

    t = time.time(); ref = ghk_p(16384, 3); out["ref_s"] = time.time() - t
    en, cn = eta.numpy(), cov.numpy()
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    pool = ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"))
    parts = np.array_split(np.arange(rows), 4)

    def eng4(**kw):
        fs = [pool.submit(orthant.cdf, en[ix], cn[ix], **kw) for ix in parts]
        return np.concatenate([f.result() for f in fs])
    eng4(order=2, smooth=True)                                           # start the workers
    arms = {"ghk64": lambda: ghk_p(64, 5), "ghk256": lambda: ghk_p(256, 5), "ghk1024": lambda: ghk_p(1024, 5),
            "engine_smooth_4proc": lambda: eng4(order=2, smooth=True),
            "engine_o2_4proc": lambda: eng4(order=2),
            "engine_smooth": lambda: orthant.cdf(en, cn, order=2, smooth=True),
            "engine_o2": lambda: orthant.cdf(en, cn, order=2)}
    for a, f in arms.items():
        f() if a.startswith("engine") else None                          # warm
        t = time.time(); p = f(); s = time.time() - t
        lr = np.log(np.clip(p, 1e-300, None)) - np.log(ref)
        out[a] = dict(ms_per_task=1000 * s / rows, median_abs_dlogp=float(np.median(np.abs(lr))),
                      p99_abs_dlogp=float(np.percentile(np.abs(lr), 99)), sum_dlogp=float(lr.sum()),
                      nonpositive=int((p <= 0).sum()))
        print(J, a, out[a], flush=True)

    # one fit evaluation (ll + gradient), per task
    for M in (256, 1024):
        lkM = lk if M == 256 else lik_for(M)
        lkM(np.array(THETA))
        t = time.time(); lkM(np.array(THETA)); s = time.time() - t
        t = time.time(); lkM(np.array(THETA), grad=False); s0 = time.time() - t
        out[f"ghk{M}_eval"] = dict(ms_per_task_grad=1000 * s / rows, ms_per_task_value=1000 * s0 / rows)
    out["engine_smooth_eval_fd"] = dict(ms_per_task_grad=out["engine_smooth"]["ms_per_task"] * (1 + 2 * N_FREE))
    out["engine_smooth_4proc_eval_fd"] = dict(
        ms_per_task_grad=out["engine_smooth_4proc"]["ms_per_task"] * (1 + 2 * N_FREE),
        forward_diff=out["engine_smooth_4proc"]["ms_per_task"] * (1 + N_FREE))
    t = time.time(); lk(np.array(THETA), grad=False); out["ghk256_eval"]["ms_per_task_value"] = 1000 * (time.time() - t) / rows
    import os
    out["threads"] = dict(torch=torch.get_num_threads(), cpu_count=os.cpu_count())
    print(J, {k: v for k, v in out.items() if k.endswith("_eval") or k.endswith("_fd")}, flush=True)
    return out


@app.local_entrypoint()
def main():
    theta = json.load(open("out_timing_sizes.json"))[2]["theta"]          # truth A, 1,000 x 20
    out = [c.get() for c in [bench.spawn(J, theta) for J in (12, 16, 20)]]
    json.dump(out, open("out_engine_cpu_4proc.json", "w"), indent=1)
    for o in out:
        print(json.dumps(o))
