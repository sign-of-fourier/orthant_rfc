"""T41: other tools on rep 0 of the uneven truth: xlogit (Python, GPU mixed logit) and Apollo (R, error components).

    python others.py test [xlogit,apollo]      # 100 respondents
    python others.py full [xlogit,apollo]      # all 2,000; Apollo 6-hour limit

xlogit A: mixed logit, normal tastes per respondent (panel), the standard spec.
xlogit B: shared in-the-moment effects: normal coefficients on brand / flavor / pack dummies redrawn per choice (no
          panel), tastes fixed. xlogit's random coefficients are either per respondent or per choice, not both.
Apollo:   tastes per respondent and per-choice shocks by brand / flavor / pack level together (apollo.R).
Products enter by screen position (12 + none), generic attributes, as in rbench.
"""
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import modal
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
LIMIT = 6 * 3600
BR = ["Volt", "Surge", "Apex", "Nova", "Bolt", "Rush"]
FL = ["Original", "Berry", "Citrus", "Mango", "Cherry", "Lime"]

gpu_image = modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11").pip_install("xlogit==0.2.7", "cupy-cuda12x==13.3.0",
                                                                         "numpy<2", "scipy", "pandas")
r_image = (modal.Image.from_registry("rocker/r-ver:4.4.1", add_python="3.11")
           .pip_install("pandas", "numpy")
           .run_commands("Rscript -e 'install.packages(\"apollo\", Ncpus=4)'",
                         "Rscript -e 'library(apollo)'")
           .add_local_file(str(HERE / "apollo.R"), "/root/apollo.R"))
app = modal.App("orthant-rfc-t41-others")


def long_x(csv_text):
    d = pd.read_csv(io.StringIO(csv_text))
    none = d["brand"].isna()
    X = pd.DataFrame({"chid": (d.resp - 1) * d.task.max() + d.task, "resp": d.resp, "alt": d.alt, "chosen": d.chosen})
    names = []
    for b in BR[1:]:
        X[f"b_{b}"] = ((d.brand == b) & ~none).astype(float); names.append(f"b_{b}")
    for fl in FL[1:]:
        X[f"f_{fl}"] = ((d.flavor == fl) & ~none).astype(float); names.append(f"f_{fl}")
    X["p500"] = ((d.pack == "500ml can") & ~none).astype(float)
    X["price"] = d.price.fillna(0.0)
    X["none"] = none.astype(float)
    return X, names + ["p500", "price", "none"]


@app.function(image=gpu_image, gpu="H100", timeout=3600)
def run_xlogit(csv_text: str, n_draws: int) -> dict:
    from xlogit import MixedLogit, device
    X, names = long_x(csv_text)
    out = {"device": str(device.using_gpu)}
    for spec in ("A", "B"):
        t0 = time.time()
        m = MixedLogit()
        try:
            if spec == "A":
                m.fit(X=X[names], y=X["chosen"], varnames=names, alts=X["alt"], ids=X["chid"], panels=X["resp"],
                      randvars={n: "n" for n in names}, n_draws=n_draws, batch_size=max(1, n_draws // 4),
                      maxiter=2000, verbose=1)
            else:
                rv = {n: "n" for n in names if n.startswith(("b_", "f_")) or n == "p500"}
                m.fit(X=X[names], y=X["chosen"], varnames=names, alts=X["alt"], ids=X["chid"], randvars=rv,
                      n_draws=n_draws, batch_size=max(1, n_draws // 4), maxiter=2000, verbose=1)
            out[spec] = dict(status="finished" if m.convergence else "stopped without converging",
                             seconds=time.time() - t0, loglik=float(m.loglikelihood),
                             coef=dict(zip(m.coeff_names, map(float, m.coeff_))))
        except Exception as e:                                           # noqa: BLE001
            out[spec] = dict(status=f"error: {type(e).__name__}: {str(e)[:500]}", seconds=time.time() - t0)
    return out


@app.function(image=r_image, cpu=4.0, memory=16384, timeout=LIMIT + 900)
def run_apollo(wide_csv: str, n_inter: int, n_intra: int, limit: int) -> dict:
    Path("/tmp/w").mkdir(exist_ok=True)
    Path("/tmp/w/wide.csv").write_text(wide_csv)
    t0 = time.time()
    try:
        p = subprocess.run(["Rscript", "/root/apollo.R", "/tmp/w/wide.csv", "/tmp/w/out", str(n_inter), str(n_intra),
                            "4"], capture_output=True, text=True, timeout=limit)
        status = "finished" if p.returncode == 0 else f"error (exit {p.returncode})"
        so, se = p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        status = f"stopped at the {limit / 3600:g}-hour limit"
        so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
    c = Path("/tmp/w/out_coef.csv")
    return dict(status=status, seconds=time.time() - t0, stdout=so[-20000:], stderr=se[-5000:],
                coef=c.read_text() if c.exists() else None)


def wide(csv_text):
    d = pd.read_csv(io.StringIO(csv_text))
    d["chid"] = (d.resp - 1) * d.task.max() + d.task
    rows = d[d.alt <= 12].copy()
    rows["brand_i"] = rows.brand.map({b: i + 1 for i, b in enumerate(BR)})
    rows["flavor_i"] = rows.flavor.map({f: i + 1 for i, f in enumerate(FL)})
    rows["pack_i"] = (rows.pack == "500ml can").astype(int) + 1
    W = rows.pivot(index="chid", columns="alt", values=["brand_i", "flavor_i", "pack_i", "price"])
    W.columns = [f"{a.replace('_i', '')}_{k}" for a, k in W.columns]
    ch = d[d.chosen == 1].set_index("chid")
    W.insert(0, "choice", ch.alt)
    W.insert(0, "resp", ch.resp)
    return W.reset_index().to_csv(index=False)


def subset(csv, n):
    lines = csv.splitlines()
    return "\n".join([lines[0]] + [l for l in lines[1:] if int(l.split(",", 1)[0]) <= n]) + "\n"


if __name__ == "__main__":
    mode = sys.argv[1]
    kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["xlogit", "apollo"]
    csv = (OUT / "uneven_r0" / "responses.csv").read_text()
    if mode == "test":
        csv = subset(csv, 100)
    nd, ni, nn, lim = (50, 20, 5, 1200) if mode == "test" else (500, 20, 5, LIMIT)
    if len(sys.argv) > 3:                                                # draws override: inter,intra[,limit_s]
        ov = list(map(int, sys.argv[3].split(",")))
        ni, nn = ov[0], ov[1]
        lim = ov[2] if len(ov) > 2 else lim
    tag = mode + (f"_{ni}x{nn}" if len(sys.argv) > 3 else "")
    with modal.enable_output(), app.run():
        calls = {}
        if "xlogit" in kinds:
            calls["xlogit"] = run_xlogit.spawn(csv, nd)
        if "apollo" in kinds:
            calls["apollo"] = run_apollo.spawn(wide(csv), ni, nn, lim)
        for k, c in calls.items():
            r = c.get()
            (OUT / f"others_{tag}_{k}.json").write_text(json.dumps(r, indent=1))
            if k == "xlogit":
                for s in ("A", "B"):
                    x = r.get(s, {})
                    print(f"xlogit {s}: {x.get('status')} in {x.get('seconds', 0) / 60:.1f} min; "
                          f"{ {n: round(v, 3) for n, v in (x.get('coef') or {}).items()} }")
            else:
                print(f"apollo: {r['status']} in {r['seconds'] / 60:.1f} min")
                print(r["stdout"][-2500:])
                print(r["stderr"][-1500:])
