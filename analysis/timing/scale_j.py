"""Timing at shelf sizes past 60 (2026-11-14): seconds per likelihood + gradient evaluation of the product's CBC
fit on one H100, for shelf size and products per task. Fit time is then T41's measured fit (6-9 min at a 66-product
shelf, 12 per task) scaled by the ratio of evaluation times (similar iteration counts assumed; reported as an
estimate, not a measured fit).

    cd analysis/timing && PYTHONPATH=~/projects/conjoint/src modal run scale_j.py
"""
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N, T = 2000, 15
CONFIGS = [  # name, brands, flavors, packs, products per task, likelihood
    ("T41 shape: shelf 72, 12 per task", 6, 6, 2, 12, "panel"),
    ("shelf 200, 12 per task", 10, 10, 2, 12, "panel"),
    ("shelf 200, 30 per task", 10, 10, 2, 30, "panel"),
    ("shelf 200, 60 per task", 10, 10, 2, 60, "panel"),
    ("shelf 200, 60 per task, per-task likelihood", 10, 10, 2, 60, "task"),
]

try:
    import modal
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("orthant-rfc-timing-scale-j")
except ImportError:
    app = None


def build(nb, nf, npk, J, seed=0):
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.design import Attribute, Design
    grid = [round(x, 2) for x in np.arange(1.0, 4.01, 0.1)]
    d = Design(attributes=[Attribute("brand", [f"B{i}" for i in range(nb)]), Attribute("flavor", [f"F{i}" for i in range(nf)]),
                           Attribute("pack", [f"P{i}" for i in range(npk)]), Attribute("price", grid, kind="linear")],
               none=True, price="price")
    rng = np.random.default_rng(seed)
    combos = np.array([(b, f, p) for b in range(nb) for f in range(nf) for p in range(npk)])
    pick = np.argsort(rng.random((N, T, len(combos))), -1)[..., :J]
    prof = np.concatenate([combos[pick], rng.integers(0, len(grid), pick.shape)[..., None]], -1)
    X = d.code(prof)
    beta = 0.3 * rng.standard_normal(d.n_params) + 0.5 * rng.standard_normal((N, d.n_params))
    beta[:, d.names.index("price")] = -1.5
    y = (np.einsum("ntjp,np->ntj", X, beta) + rng.gumbel(size=X.shape[:3])).argmax(-1)
    return CbcData(d, prof, y, np.arange(N))


if app is not None:
    @app.function(image=image, gpu="H100", timeout=3600)
    def time_one(cfg):
        import torch
        from conjoint.cbc import mnp
        name, nb, nf, npk, J, likelihood = cfg
        D = build(nb, nf, npk, J)
        spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=1024, device="cuda",
                           dtype="float32", budget_mb=30000, likelihood=likelihood)
        th = mnp.theta_start(D.design.n_params, spec)
        out = dict(name=name, shelf=nb * nf * npk, J=J, likelihood=likelihood, P=D.design.n_params, theta=len(th))
        t0 = time.time()
        lik = mnp.make_lik(D, spec)
        lik.set_order(th)
        torch.cuda.synchronize()
        out["setup_s"] = time.time() - t0
        ts = []
        for i in range(3):
            t0 = time.time()
            ll, g = lik(th + 0.01 * i)
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
        out["eval_s"] = ts
        out["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        return out

    def _time_multi(cfg, k):
        import torch
        from conjoint.cbc import mnp
        name, nb, nf, npk, J, likelihood = cfg
        D = build(nb, nf, npk, J)
        spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=1024, device="cuda",
                           dtype="float32", budget_mb=30000, likelihood=likelihood, n_gpu=k)
        th = mnp.theta_start(D.design.n_params, spec)
        out = dict(name=f"{name}, {k} H100", shelf=nb * nf * npk, J=J, n_gpu=k)
        t0 = time.time()
        lik = mnp.make_lik(D, spec)
        lik.set_order(th)
        for i in range(k):
            torch.cuda.synchronize(i)
        out["setup_s"] = time.time() - t0
        ts, lls = [], []
        for i in range(3):
            t0 = time.time()
            ll, g = lik(th + 0.01 * i)
            for j in range(k):
                torch.cuda.synchronize(j)
            ts.append(time.time() - t0)
            lls.append(float(ll.sum()))
        out["eval_s"], out["ll_sums"] = ts, lls
        return out

    @app.function(image=image, gpu="H100:4", cpu=16, timeout=3600)
    def time_4(cfg):
        return _time_multi(cfg, 4)

    @app.function(image=image, gpu="H100:8", cpu=32, timeout=3600)
    def time_8(cfg):
        return _time_multi(cfg, 8)

    @app.function(image=image, gpu="H100", timeout=3600)
    def time_1_ll(cfg):
        return _time_multi(cfg, 1)

    @app.function(image=image, gpu="H100:8", cpu=32, memory=65536, timeout=7200)
    def fit_8(cfg):
        from conjoint.cbc import mnp
        from conjoint.cbc.run import run
        name, nb, nf, npk, J, likelihood = cfg
        D = build(nb, nf, npk, J)
        spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=1024, device="cuda",
                           dtype="float32", budget_mb=30000, n_gpu=8)
        t0 = time.time()
        res, resp, arrays = run(D, spec, hb_iters=20000, holdout_last=False, log=print)
        return dict(name=f"{name}: end-to-end run(), 8 H100", wall_min=(time.time() - t0) / 60,
                    timings=res["meta"].get("timings"), converged=res["fit"]["converged"],
                    n_eval=res["fit"].get("n_eval"), warnings=res["fit"]["warnings"],
                    error_shares={k: v["est"] for k, v in res["params"]["error_shares"].items()})

    @app.local_entrypoint()
    def fit8():
        r = fit_8.remote(CONFIGS[3])
        print(json.dumps(r))
        (HERE / "scale_j_fit8.json").write_text(json.dumps(r, indent=1))

    @app.local_entrypoint()
    def multi():
        cfg = CONFIGS[3]                                   # shelf 200, 60 per task, panel
        calls = [time_1_ll.spawn(cfg), time_4.spawn(cfg), time_8.spawn(cfg)]
        res = []
        for c in calls:
            try:
                res.append(c.get())
            except Exception as e:
                res.append(dict(error=f"{type(e).__name__}: {str(e)[:300]}"))
        b = res[0].get("eval_s")
        for r in res:
            if "eval_s" in r and b:
                r["speedup"] = min(b[1:]) / min(r["eval_s"][1:])
                r["fit_min_estimate"] = [round(6 * 37.3 / r["speedup"], 1), round(9 * 37.3 / r["speedup"], 1)]
            print(json.dumps(r))
        (HERE / "scale_j_multi.json").write_text(json.dumps(res, indent=1))

    @app.local_entrypoint()
    def main():
        res = []
        for c, r in zip(CONFIGS, time_one.map(CONFIGS, return_exceptions=True)):
            if isinstance(r, Exception):
                res.append(dict(name=c[0], error=f"{type(r).__name__}: {str(r)[:200]}"))
            else:
                res.append(r)
        base = next((r for r in res if r["name"].startswith("T41") and "eval_s" in r), None)
        for r in res:
            if "eval_s" in r and base:
                ratio = min(r["eval_s"][1:]) / min(base["eval_s"][1:])
                r["ratio_vs_T41"] = ratio
                r["fit_min_estimate"] = [round(6 * ratio, 1), round(9 * ratio, 1)]
            print(json.dumps(r))
        (HERE / "scale_j.json").write_text(json.dumps(res, indent=1))
