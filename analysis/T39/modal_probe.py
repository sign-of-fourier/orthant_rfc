"""T39 Step 0 GPU probe: panel-MVP eval + gradient time on T4 / H100 at k = 12 / 20 / 30, M = 256 / 512 / 1024,
float32 and float64; LL at the truth by M (H3, 200 respondents, scaled to N = 1,000).

    cd analysis/T39 && PYTHONPATH=~/projects/conjoint/src modal run modal_probe.py
"""
import json
from pathlib import Path

import modal

app = modal.App("t39-probe")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
         .add_local_python_source("conjoint", "t39"))
BUDGET = {"T4": 6000, "H100": 30000}


def _probe(gpu):
    import time

    import numpy as np
    import torch

    import t39

    out = []
    n_sub = 200
    for k in (12, 20, 30):
        tr = t39.truth("H3", k)
        logp, Y = t39.simulate(tr, n_sub, seed=1)
        for dtype in ("float32", "float64"):
            for M in (256, 512, 1024):
                spec = t39.Spec(k, rank=None if k <= 12 else 2, M=M, device="cuda", dtype=dtype,
                                budget_mb=BUDGET[gpu])
                lik = t39.PanelMVP(logp, Y, spec)
                th = t39.pack(tr, spec)
                lik.set_order(th)
                lik(th)                                    # warm-up
                torch.cuda.synchronize()
                t0 = time.time()
                ll, g = lik(th)
                torch.cuda.synchronize()
                sec = time.time() - t0
                row = dict(gpu=gpu, k=k, d=10 * k, dtype=dtype, M=M, n_theta=spec.n,
                           sec_per_eval_N1000=sec * 1000 / n_sub, ll_per_resp=float(ll.mean()),
                           grad_finite=bool(np.isfinite(g).all()), chunk=lik.chunk)
                print(row, flush=True)
                out.append(row)
    return out


@app.function(image=image, gpu="T4", timeout=1800)
def probe_t4():
    return _probe("T4")


@app.function(image=image, gpu="H100", timeout=1800)
def probe_h100():
    return _probe("H100")


@app.local_entrypoint()
def main():
    h = probe_h100.spawn()
    t = probe_t4.spawn()
    res = h.get() + t.get()
    out = Path(__file__).resolve().parent / "out" / "step0_gpu.json"
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)
