"""T56: respondent covariates in the CBC model (C4): recovery on a known truth, and group shares vs the usual
practice (HB logit utilities filtered to the group). Modal CPU (the box is shared).

    cd analysis/T56 && MODAL_PROFILE=markshipman4273 PYTHONPATH=~/projects/conjoint/src modal run t56.py
    python t56.py summary
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SURVEYS = 20
N, T, J = 300, 10, 4
HB_ITERS, M = 20000, 256
SHARES = ("brand", "flavor", "pack")
# truth: Gamma per SD of age (numeric) and for heavy vs light users (30% heavy); region has no effect
G_AGE = {"price": 0.30, "brand=Nova": -0.35}
G_HEAVY = {"flavor=Berry": 0.50, "none": -0.50}
SHELF = [dict(brand="Volt", flavor="Berry", pack="250ml can", price=1.99),
         dict(brand="Surge", flavor="Berry", pack="500ml can", price=2.49),
         dict(brand="Apex", flavor="Citrus", pack="250ml can", price=1.49),
         dict(brand="Nova", flavor="Original", pack="500ml can", price=2.99)]

try:
    import modal

    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("choson-t56")
except ImportError:
    app = None


def _name(design, key):
    return {"price": "price", "none": "none"}.get(key, key)


def survey(seed):
    """-> CbcData, covariates DataFrame, truth Gamma in the model's coding (P, Q), betas (N, P)."""
    import pandas as pd
    from conjoint.cbc import simulate as sm
    from conjoint.cbc.data import CbcData

    rng = np.random.default_rng([56, seed])
    d, t = sm.tutorial_design(), sm.tutorial_truth()
    names = d.names
    P = len(names)
    age_s = rng.standard_normal(N)
    age = 40 + 12 * age_s
    heavy = rng.random(N) < 0.3
    region = rng.choice(["North", "South", "East", "West"], N, p=[0.3, 0.3, 0.2, 0.2])
    za = (age - age.mean()) / age.std()                                   # the model's coding: per sample SD
    zh = heavy.astype(float) - heavy.mean()                               # heavy vs light (light is most common)
    G = np.zeros((P, 5))                                                  # age, heavy, region N/E/W vs South (or base)
    for k, v in G_AGE.items():
        G[names.index(_name(d, k)), 0] = v
    for k, v in G_HEAVY.items():
        G[names.index(_name(d, k)), 1] = v
    beta = np.asarray(t.b) + za[:, None] * G[:, 0] + zh[:, None] * G[:, 1] \
        + np.asarray(t.sd) * rng.standard_normal((N, P))
    prof = sm.random_tasks(rng, d, N, T, J)
    X = d.code(prof)
    L = np.linalg.cholesky(sm.error_cov(d, t, prof))
    eps = (L @ rng.standard_normal(L.shape[:-1] + (1,)))[..., 0]
    y = (np.einsum("ntjp,np->ntj", X, beta) + eps).argmax(-1)
    D = CbcData(d, prof, y, np.arange(1, N + 1))
    cov = pd.DataFrame(dict(resp=np.arange(1, N + 1), age=age,
                            user=np.where(heavy, "heavy", "light"), region=region))
    return D, cov, G, beta


def true_group_shares(d, t, Gtrue, groups_mask, za, zh, X, prof, rng, R=400_000):
    """Shares on SHELF (coded X (J', P), level indices prof (J, k)) for each group, by simulating shoppers from the
    truth: a group's covariates are resampled from the survey's members of the group (the population the group
    stands for), tastes and errors drawn."""
    from conjoint.cbc import simulate as sm

    Lc = np.linalg.cholesky(sm.error_cov(d, t, prof))
    out = {}
    for key, m in groups_mask.items():
        idx = rng.choice(np.flatnonzero(m), R)
        beta = np.asarray(t.b) + za[idx, None] * Gtrue[:, 0] + zh[idx, None] * Gtrue[:, 1] \
            + np.asarray(t.sd) * rng.standard_normal((R, len(t.b)))
        u = beta @ X.T + rng.standard_normal((R, X.shape[0])) @ Lc.T
        out[key] = np.bincount(u.argmax(1), minlength=X.shape[0]) / R
    return out


def score(seed):
    import time
    from dataclasses import replace

    import torch
    from scipy.special import softmax
    from conjoint.cbc import covariates as cc
    from conjoint.cbc import mnp
    from conjoint.cbc import simulate as sm
    from conjoint.cbc.results import partworths
    from conjoint.cbc.run import run
    from conjoint.cbc.simulator import Simulator

    torch.set_num_threads(4)
    t0 = time.time()
    D, cov, Gt, beta = survey(seed)
    d, t = D.design, sm.tutorial_truth()
    cv, raw = cc.build(cov, D.resp_ids, ["age", "user", "region"])
    base_region = cv.spec[2]["base"]
    D = replace(D, Z=cv.Z)
    spec = mnp.MnpSpec(taste="diagonal", shares=SHARES, M=M, n_cov=cv.Q)
    res, resp, arrays = run(D, spec, hb_iters=HB_ITERS, log=lambda *_: None, covariates=cc.to_meta(cv, raw))
    c = res["covariates"]
    out = dict(seed=seed, seconds=time.time() - t0, converged=res["fit"]["converged"], names=cv.names,
               tests={x["column"]: x["p"] for x in c["tests"]})
    # level effects vs truth (centred part-worth shifts); region truth 0
    Gq = np.zeros((len(d.names), cv.Q))
    Gq[:, 0], Gq[:, 1] = Gt[:, 0], Gt[:, 1]
    cover, err, n = 0, 0.0, 0
    cover_nz, n_nz = 0, 0
    for q, e in enumerate(c["effects"]):
        pw = partworths(d, Gq[None, :, q])
        for r in e["rows"]:
            tv = Gq[-1, q] if r["attribute"] == "none" else float(pw[r["attribute"]][0, (
                [str(l) for l in next(a for a in d.attributes if a.name == r["attribute"]).levels].index(r["level"])
                if r["level"] != "per unit" else 0)])
            ok = r["lo"] <= tv <= r["hi"]
            cover += ok; err += abs(r["est"] - tv); n += 1
            if abs(tv) > 1e-9:
                cover_nz += ok; n_nz += 1
    out["effects"] = dict(cover=cover / n, mae=err / n, cover_nonzero=cover_nz / n_nz, n=n)
    # residual spread vs truth sd
    sd = np.array([res["params"]["taste_sd"][k]["est"] for k in d.names])
    out["sd_mae"] = float(np.abs(sd - np.asarray(t.sd)).mean())
    # group shares: ours (covariates) vs HB logit filtered to the group's respondents
    zh = (cov.user == "heavy").to_numpy(float) - (cov.user == "heavy").mean()
    age = cov.age.to_numpy()
    med = float(np.median(age))
    masks = {f"age at or below {med:g}": age <= med, f"age above {med:g}": age > med,
             "user: heavy": cov.user.to_numpy() == "heavy", "user: light": cov.user.to_numpy() == "light",
             f"region: {base_region}": cov.region.to_numpy() == base_region}
    sim0 = Simulator(res, n_draws=200)
    X, prof = sim0.code(SHELF)
    truth = true_group_shares(d, t, Gt, masks, cv.Z[:, 0], zh, X, prof, np.random.default_rng([56, seed, 1]))
    hb = arrays["hb_draws"].astype(np.float64)                           # (S, N, P)
    groups = {}
    for key, m in masks.items():
        s = Simulator(res, n_draws=200, group=key)
        sh = s.model_shares(X, prof)                                      # (1 + draws, J')
        lo, hi = np.percentile(sh[1:], [2.5, 97.5], 0)
        h = softmax(np.einsum("jp,snp->snj", X, hb[:, m]), -1).mean(1)   # (S, J'): HB filtered, per posterior draw
        hlo, hhi = np.percentile(h, [2.5, 97.5], 0)
        tr = truth[key]
        groups[key] = dict(
            model=dict(mae=float(np.abs(sh[0] - tr).mean()), cover=float(((lo <= tr) & (tr <= hi)).mean()),
                       width=float((hi - lo).mean())),
            hb=dict(mae=float(np.abs(h.mean(0) - tr).mean()), cover=float(((hlo <= tr) & (tr <= hhi)).mean()),
                    width=float((hhi - hlo).mean())))
    out["groups"] = groups
    # the group difference itself (heavy minus light): what a segment readout reports
    dm = {}
    sh_h = Simulator(res, n_draws=200, group="user: heavy").model_shares(X, prof)
    sh_l = Simulator(res, n_draws=200, group="user: light").model_shares(X, prof)
    hb_h = softmax(np.einsum("jp,snp->snj", X, hb[:, masks["user: heavy"]]), -1).mean(1)
    hb_l = softmax(np.einsum("jp,snp->snj", X, hb[:, masks["user: light"]]), -1).mean(1)
    td = truth["user: heavy"] - truth["user: light"]
    for k, dd in (("model", sh_h - sh_l), ("hb", hb_h - hb_l)):
        est = dd[0] if k == "model" else dd.mean(0)
        body = dd[1:] if k == "model" else dd
        lo, hi = np.percentile(body, [2.5, 97.5], 0)
        dm[k] = dict(mae=float(np.abs(est - td).mean()), cover=float(((lo <= td) & (td <= hi)).mean()))
    out["heavy_minus_light"] = dm
    return out


if app is not None:
    @app.function(image=image, cpu=4, memory=6144, timeout=3600)
    def one(seed, tiny=False):
        if tiny:                                                          # wiring check
            global N, T, HB_ITERS, M
            N, T, HB_ITERS, M = 60, 4, 1000, 32
        return score(seed)

    @app.local_entrypoint()
    def main(surveys: int = SURVEYS, tiny: bool = False, first: int = 0, tag: str = ""):
        calls = [one.spawn(s, tiny) for s in range(first, first + surveys)]
        out = []
        for c in calls:
            try:
                out.append(c.get())
            except Exception as e:
                print("survey failed:", type(e).__name__, str(e)[:300], flush=True)
        if tiny:
            print(json.dumps(out, indent=1)[:3000])
            return
        (HERE / f"out{tag}.json").write_text(json.dumps(out, indent=1))
        summary(out, tag)


def ci(x):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [round(float(x.mean()), 4), round(float(x.mean() - 1.96 * se), 4), round(float(x.mean() + 1.96 * se), 4)]


def summary(out, tag=""):
    res = dict(n=len(out), seconds=round(float(np.mean([r["seconds"] for r in out])), 1),
               converged=sum(r["converged"] for r in out))
    res["power"] = {k: float(np.mean([r["tests"][k] < 0.05 for r in out])) for k in ("age", "user")}
    res["false_positive_region"] = float(np.mean([r["tests"]["region"] < 0.05 for r in out]))
    res["effects"] = {k: ci([r["effects"][k] for r in out]) for k in ("cover", "cover_nonzero", "mae")}
    res["sd_mae"] = ci([r["sd_mae"] for r in out])
    g = {}
    for q in ("mae", "cover", "width"):
        m = [np.mean([v["model"][q] for v in r["groups"].values()]) for r in out]
        h = [np.mean([v["hb"][q] for v in r["groups"].values()]) for r in out]
        g[q] = dict(model=ci(m), hb=ci(h), diff=ci(np.array(m) - np.array(h)))
    res["group_shares"] = g
    res["heavy_minus_light"] = {q: dict(model=ci([r["heavy_minus_light"]["model"][q] for r in out]),
                                        hb=ci([r["heavy_minus_light"]["hb"][q] for r in out]),
                                        diff=ci([r["heavy_minus_light"]["model"][q] - r["heavy_minus_light"]["hb"][q]
                                                 for r in out])) for q in ("mae", "cover")}
    print(json.dumps(res, indent=1))
    (HERE / f"summary{tag}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__" and len(sys.argv) > 1:
    if sys.argv[1] == "summary":
        summary(json.loads((HERE / "out.json").read_text()))
    elif sys.argv[1] == "local":                                          # wiring check, tiny
        N, T, HB_ITERS, M = 60, 4, 1000, 32
        print(json.dumps(score(0), indent=1)[:2000])
