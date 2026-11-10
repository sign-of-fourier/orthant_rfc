"""Class-bound timing (docs/TIERS.md, 2026-11-10): per-evaluation time of the product's CBC fit path at each
compute-class bound, not full fits. modal run timing_app.py  (ephemeral app; scales to zero)."""
import json
import time

import modal

app = modal.App("choson-timing")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
         .add_local_python_source("conjoint"))


def time_cfg(cfg, device="cuda", budget=30000):
    import numpy as np
    import torch
    from dataclasses import replace
    from itertools import product
    from conjoint.cbc import mnp
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.design import Attribute, Design
    from conjoint.cbc.hb import fit_hb
    from conjoint.cbc.simulate import SHOWCASE_PRICES, Truth, shelf_tasks, simulate, to_long

    out, t = dict(cfg=cfg), time.time()
    brands, flavors = [f"B{i}" for i in range(10)], [f"F{i}" for i in range(6)]
    design = Design(attributes=[Attribute("brand", brands), Attribute("flavor", flavors),
                                Attribute("pack", ["small", "large"]), Attribute("price", SHOWCASE_PRICES, kind="linear")],
                    none=True, price="price")
    rng = np.random.default_rng(0)
    P = design.n_params
    truth = Truth(b=list(np.r_[rng.normal(0, .4, P - 2), -1.4, 0.0]), sd=[0.5] * P,
                  shares=dict(brand=0.25, flavor=0.35, pack=0.20, product=0.20))
    skus = list(product(brands, flavors, ["small", "large"]))
    prof = shelf_tasks(rng, design, skus, cfg["N"], cfg["T"], cfg["J"])
    y, _ = simulate(rng, design, truth, prof)
    D = CbcData.from_long(to_long(design, prof, y), design)
    Df, _, _ = D.split_last()
    out["data_s"] = time.time() - t
    dt = "float32" if device == "cuda" else "float64"
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=cfg["M"], device=device, dtype=dt,
                       budget_mb=budget)
    t = time.time(); lik = mnp.panel_lik(Df, spec); out["build_s"] = time.time() - t
    th0 = mnp.theta_start(P, spec)
    out["n_theta"] = len(th0)
    t = time.time(); lik.set_order(th0); out["order_s"] = time.time() - t
    lik(th0)                                                        # warm-up
    ts = []
    for _ in range(cfg.get("evals", 2)):
        t = time.time(); lik(th0); ts.append(time.time() - t)
    out["eval_s"] = ts
    if device == "cuda":
        out["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        l64 = mnp.panel_lik(Df, replace(spec, dtype="float64")); l64.set_order(th0); l64(th0)
        t = time.time(); l64(th0); out["eval64_s"] = time.time() - t
        lik = l64
    t = time.time(); lik.per_respondent_grad(th0); out["prgrad_s"] = time.time() - t
    t = time.time()
    fit_hb(Df.X, Df.y_fit, iters=cfg.get("hb", 500), device=device, avail=Df.avail,
           dtype="float32" if device == "cuda" else "float64")
    out["hb_s_per_1000"] = (time.time() - t) * 1000 / cfg.get("hb", 500)
    print(json.dumps(out), flush=True)
    return out


@app.function(image=image, gpu="T4", timeout=1800, memory=16384)
def on_t4(cfg):
    return time_cfg(cfg, budget=6000)


@app.function(image=image, gpu="H100", timeout=1800, memory=32768)
def on_h100(cfg):
    return time_cfg(cfg, budget=30000)


@app.local_entrypoint()
def main():
    t4 = [dict(name="A", J=12, N=500, T=12, M=1024), dict(name="B", J=20, N=1000, T=12, M=1024)]
    h = [dict(name="C", J=20, N=1000, T=12, M=1024), dict(name="D", J=60, N=1000, T=12, M=1024),
         dict(name="E", J=60, N=3000, T=12, M=1024), dict(name="F", J=60, N=2500, T=15, M=1024)]
    calls = [on_t4.spawn(c) for c in t4] + [on_h100.spawn(c) for c in h]
    res = [c.get() for c in calls]
    with open("out_gpu.json", "w") as f:
        json.dump(res, f, indent=1)
