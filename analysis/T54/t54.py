"""T54: volumetric CBC. Our MDCP (C9) vs Sawtooth's documented volumetric approach (HB logit on allocations with a
None row = max volume - units bought; volume = share x max volume) and MDCEV, on a known truth with a money budget.
Modal CPU (the box is shared).

    cd analysis/T54 && MODAL_PROFILE=markshipman4273 PYTHONPATH=~/projects/conjoint/src modal run t54.py
    modal run t54.py --surveys 1 --tiny          # wiring check
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SURVEYS = 20
N, T, J = 300, 10, 4
HB_ITERS, M = 20000, 256
SH = ("brand", "flavor", "pack")
#      Surge Apex  Nova  Berry Citrus Mango 500ml inside
B = [0.6, 0.3, -0.4, 0.5, -0.3, 0.2, 0.4, -2.0]
SD = [0.5] * 8
W = [0.15, 0.40, 0.10, 0.35]                      # error shares brand, flavor, pack, product
GAMMA, SIGMA = 1.0, 1.0
E_MU, E_SD = math.log(10.0), 0.3                  # budget, $ (lognormal)
SHELF = [("Volt", "Berry", "250ml can", 1.99), ("Volt", "Berry", "500ml can", 2.49),   # near-duplicates
         ("Surge", "Berry", "500ml can", 2.49), ("Surge", "Original", "250ml can", 1.49),
         ("Apex", "Citrus", "250ml can", 1.49), ("Nova", "Original", "500ml can", 2.99)]
CUT = 2                                            # Surge Berry 500ml: 2.49 -> 1.99
LAUNCH = ("Apex", "Berry", "500ml can", 2.49)
R_TRUE = 200_000

try:
    import modal

    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3", "scikit-learn==1.7.0")
             .add_local_python_source("conjoint"))
    app = modal.App("choson-t54")
except ImportError:
    app = None


def designs():
    from conjoint.cbc.simulate import tutorial_design
    d = tutorial_design()
    return replace(d, none=False), d                       # ours / MDCEV (price via budget); Sawtooth (price + none)


def shelf_profiles(d, shelf):
    idx = []
    for br, fl, pk, pr in shelf:
        lv = [d.attributes[0].levels.index(br), d.attributes[1].levels.index(fl), d.attributes[2].levels.index(pk),
              d.attributes[3].levels.index(pr) if pr in d.attributes[3].levels else 0]
        idx.append(lv)
    return np.array(idx)


def scenarios():
    """name -> (shelf rows, prices)."""
    base = list(SHELF)
    cut = [r if i != CUT else r[:3] + (1.99,) for i, r in enumerate(base)]
    up = [r[:3] + (round(r[3] * 1.2, 4),) for r in base]
    return dict(base=base, cut=cut, up20=up, launch=base + [LAUNCH])


def coded(dv, ds, shelf):
    from conjoint.cbc import volumetric as vo
    prof = shelf_profiles(dv, shelf)
    X, _, _, _ = vo.code_design(dv, prof[None, None], SH)
    Gs = vo.shelf_G(dv, prof, SH)
    prices = np.array([r[3] for r in shelf], float)
    Xs_saw = ds.code(prof)                                     # (J + 1, P) with none last; price column overwritten
    pcol = ds.names.index("price")
    Xs_saw[:-1, pcol] = prices - ds.attributes[3].ref
    return X[0, 0], prices, Gs, Xs_saw


def truth_units(dv, ds, rng):
    from conjoint.cbc import volumetric as vo
    out = {}
    E = np.exp(rng.normal(E_MU, E_SD, R_TRUE))
    eta = rng.standard_normal((R_TRUE, len(B))) * np.asarray(SD)
    for k, sh in scenarios().items():
        X, p, Gs, _ = coded(dv, ds, sh)
        Lc = np.linalg.cholesky(SIGMA ** 2 * np.einsum("a,aij->ij", np.asarray(W), Gs))
        r2 = np.random.default_rng([54, 7, len(sh)])          # the same errors for the base / cut / up20 shelves
        eps = r2.standard_normal((R_TRUE, len(sh))) @ Lc.T
        psi = np.exp((np.asarray(B) + eta) @ X.T + eps)
        x, _ = vo.demand(psi, np.broadcast_to(p, psi.shape), E, GAMMA)
        out[k] = x.mean(0)
    return out


def measures(u):
    """units per scenario -> the compared quantities."""
    return dict(base=u["base"], total=u["base"].sum(), cut_own=u["cut"][CUT] - u["base"][CUT],
                cut_total=u["cut"].sum() - u["base"].sum(), up20_total=u["up20"].sum() - u["base"].sum(),
                launch_units=u["launch"][-1], launch_incr=u["launch"].sum() - u["base"].sum(),
                launch_cannib=u["base"].sum() - u["launch"][:-1].sum())


def score(seed):
    import time

    import torch
    from conjoint.cbc import volumetric as vo
    from conjoint.cbc.hb import fit_hb
    from conjoint.cbc.simulate import random_tasks

    torch.set_num_threads(4)
    t0 = time.time()
    dv, ds = designs()
    rng = np.random.default_rng([54, seed])
    prof = random_tasks(rng, dv, N, T, J)
    X, price, G, names = vo.code_design(dv, prof, SH)
    E = np.exp(rng.normal(E_MU, E_SD, N))
    q = vo.simulate(rng, X, price, G, E, B, SD, W, GAMMA, SIGMA)
    D = vo.VolData(X, price, q, E, G, names, SH)
    out = dict(seed=seed, bought=float((q > 0).mean()), none_tasks=float((q.sum(-1) == 0).mean()),
               units_per_task=float(q.sum(-1).mean()))
    # ours
    f = vo.fit(D, M=M, log=lambda *_: None)
    out["converged"], out["edge"], out["fit_seconds"] = f["converged"], len(f["edge"]), f["seconds"]
    ours, draws = {}, {}
    rs = np.random.default_rng([54, seed, 1])
    for k, sh in scenarios().items():
        Xs, p, Gs, _ = coded(dv, ds, sh)
        ours[k], _ = vo.forecast(f["theta"], Xs, p, Gs, E, np.random.default_rng([54, seed, 2]), draws=200)
    # ranges: theta ~ N(th, V) and the budgets resampled, the same random numbers across scenarios per draw
    K = 100
    Lv = np.linalg.cholesky(f["V"] + 1e-12 * np.eye(len(f["V"])))
    for k in scenarios():
        draws[k] = []
    for i in range(K):
        th = f["theta"] + Lv @ rs.standard_normal(len(f["theta"]))
        Eb = E[rs.integers(0, N, N)]
        for k, sh in scenarios().items():
            Xs, p, Gs, _ = coded(dv, ds, sh)
            u, _ = vo.forecast(th, Xs, p, Gs, Eb, np.random.default_rng([54, seed, 3, i]), draws=40)
            draws[k].append(u)
    md = [measures({k: draws[k][i] for k in draws}) for i in range(K)]
    # MDCEV
    m = vo.fit_mdcev(D)
    mdcev = {k: vo.mdcev_forecast(m, coded(dv, ds, sh)[0], coded(dv, ds, sh)[1], E,
                                  np.random.default_rng([54, seed, 4]), draws=200) for k, sh in scenarios().items()}
    # Sawtooth's documented approach
    Xsaw = ds.code(prof)                                         # (N, T, J + 1, P) price linear, none last
    maxvol = q.sum(-1).max(1)                                    # their default: largest total in any task
    alloc = np.concatenate([q, (maxvol[:, None] - q.sum(-1))[..., None]], -1)
    tot = alloc.sum(-1, keepdims=True)
    alloc = np.where(tot > 0, alloc / np.where(tot > 0, tot, 1), np.r_[np.zeros(J), 1.0])
    hb = fit_hb(Xsaw, np.zeros((N, T), int), iters=HB_ITERS, seed=seed, alloc=alloc)
    hbd = hb["draws"].astype(np.float64)                        # (S, N, P)
    saw = {}
    for k, sh in scenarios().items():
        Xs_saw = coded(dv, ds, sh)[3]
        v = np.einsum("jp,snp->snj", Xs_saw, hbd)
        sh_ = np.exp(v - v.max(-1, keepdims=True))
        sh_ /= sh_.sum(-1, keepdims=True)
        saw[k] = (sh_[..., :-1] * maxvol[None, :, None]).mean((0, 1))
    tr = truth_units(dv, ds, np.random.default_rng([54, 999]))
    mt = measures(tr)
    res = {}
    for name, u in dict(ours=ours, mdcev=mdcev, sawtooth=saw).items():
        mm = measures(u)
        res[name] = {k: (float(np.abs(mm[k] - mt[k]).mean())) for k in mt}
        res[name]["values"] = {k: (np.asarray(mm[k]).tolist()) for k in mt}
    cover = {}
    for k in mt:
        arr = np.array([np.asarray(x[k]) for x in md])
        lo, hi = np.percentile(arr, [2.5, 97.5], 0)
        cover[k] = float(np.mean((lo <= mt[k]) & (mt[k] <= hi)))
    out.update(err=res, cover=cover, truth={k: np.asarray(v).tolist() for k, v in mt.items()},
               theta=f["theta"].tolist(), mdcev=dict(gamma=m["gamma"], sigma=m["sigma"]),
               maxvol_mean=float(maxvol.mean()), seconds=time.time() - t0)
    return out


if app is not None:
    @app.function(image=image, cpu=4, memory=8192, timeout=3 * 3600)
    def one(seed, tiny=False):
        global N, T, HB_ITERS, M, R_TRUE
        if tiny:
            N, T, HB_ITERS, M, R_TRUE = 60, 5, 1000, 32, 20000
        return score(seed)

    @app.local_entrypoint()
    def main(surveys: int = SURVEYS, tiny: bool = False):
        calls = [one.spawn(s, tiny) for s in range(surveys)]
        out = []
        for c in calls:
            try:
                out.append(c.get())
            except Exception as e:
                print("survey failed:", type(e).__name__, str(e)[:300], flush=True)
        if tiny:
            print(json.dumps(out, indent=1)[:6000])
            return
        (HERE / "out.json").write_text(json.dumps(out, indent=1))
        summary(out)


def ci(x):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [round(float(x.mean()), 4), round(float(x.mean() - 1.96 * se), 4), round(float(x.mean() + 1.96 * se), 4)]


def summary(out):
    keys = list(out[0]["err"]["ours"].keys() - {"values"})
    res = dict(n=len(out), converged=sum(r["converged"] for r in out), edge=sum(r["edge"] > 0 for r in out),
               fit_seconds=round(float(np.mean([r["fit_seconds"] for r in out]))),
               data=dict(bought=ci([r["bought"] for r in out]), none_tasks=ci([r["none_tasks"] for r in out]),
                         units_per_task=ci([r["units_per_task"] for r in out])),
               truth={k: out[0]["truth"][k] for k in out[0]["truth"]})
    res["err"] = {m: {k: ci([r["err"][m][k] for r in out]) for k in keys} for m in ("ours", "mdcev", "sawtooth")}
    res["diff_vs_sawtooth"] = {k: ci([r["err"]["ours"][k] - r["err"]["sawtooth"][k] for r in out]) for k in keys}
    res["diff_vs_mdcev"] = {k: ci([r["err"]["ours"][k] - r["err"]["mdcev"][k] for r in out]) for k in keys}
    res["cover"] = {k: ci([r["cover"][k] for r in out]) for k in keys}
    res["estimates"] = {m: {k: ci([np.sum(r["err"][m]["values"][k]) for r in out]) for k in
                            ("total", "cut_total", "up20_total", "launch_incr", "launch_cannib")}
                        for m in ("ours", "mdcev", "sawtooth")}
    print(json.dumps(res, indent=1))
    (HERE / "summary.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(json.loads((HERE / "out.json").read_text()))
