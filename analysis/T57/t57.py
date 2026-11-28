"""T57: pooling countries in CBC (TEST.md). Modal CPU.

    cd analysis/T57 && PYTHONPATH=~/projects/conjoint/src modal run t57.py
    python t57.py summary
    PYTHONPATH=~/projects/conjoint/src python t57.py tiny      # local wiring check
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SURVEYS, DELTAS = 20, (0.0, 0.25, 0.5, 1.0)
SIZES = {"A100": 100, "A300": 300, **{f"C{i}": 600 for i in range(1, 7)}}
SCORED = ("A100", "A300", "C1")
T, J, M, DRAWS, R = 10, 4, 256, 200, 400_000
SHARES = ("brand", "flavor", "pack")
SHELF = [dict(brand="Volt", flavor="Berry", pack="250ml can", price=1.99),
         dict(brand="Surge", flavor="Berry", pack="500ml can", price=2.49),
         dict(brand="Apex", flavor="Citrus", pack="250ml can", price=1.49),
         dict(brand="Nova", flavor="Original", pack="500ml can", price=2.99)]

try:
    import modal

    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("choson-t57")
except ImportError:
    app = None


def survey(seed, delta):
    """-> CbcData (everyone), country label per respondent, true country means {c: (P,)}."""
    from conjoint.cbc import simulate as sm
    from conjoint.cbc.data import CbcData

    rng = np.random.default_rng([57, int(delta * 100), seed])
    d, t = sm.tutorial_design(), sm.tutorial_truth()
    b, sd = np.asarray(t.b), np.asarray(t.sd)
    means = {c: b + delta * sd * rng.standard_normal(len(b)) for c in SIZES}
    country = np.concatenate([[c] * n for c, n in SIZES.items()])
    N = len(country)
    beta = np.stack([means[c] for c in country]) + sd * rng.standard_normal((N, len(b)))
    prof = sm.random_tasks(rng, d, N, T, J)
    X = d.code(prof)
    L = np.linalg.cholesky(sm.error_cov(d, t, prof))
    eps = (L @ rng.standard_normal(L.shape[:-1] + (1,)))[..., 0]
    y = (np.einsum("ntjp,np->ntj", X, beta) + eps).argmax(-1)
    return CbcData(d, prof, y, np.arange(1, N + 1)), country, means


def subset(D, m):
    from conjoint.cbc.data import CbcData
    return CbcData(D.design, D.profiles[m], D.y[m], D.resp_ids[m])


def true_shares(d, t, mean, X, prof, rng):
    from conjoint.cbc import simulate as sm
    Lc = np.linalg.cholesky(sm.error_cov(d, t, prof))
    sd = np.asarray(t.sd)
    out = np.zeros(X.shape[0])
    for _ in range(4):                                               # 4 x R/4 keeps memory small
        n = R // 4
        u = (mean + sd * rng.standard_normal((n, len(mean)))) @ X.T + rng.standard_normal((n, X.shape[0])) @ Lc.T
        out += np.bincount(u.argmax(1), minlength=X.shape[0])
    return out / R


def shrink(alone, P):
    """Empirical Bayes on the alone fits' mean parameters (first P of theta). -> {c: result with shrunk theta}."""
    est = {c: np.array(r["params"]["theta"]["est"]) for c, r in alone.items()}
    cov = {c: np.array(r["params"]["theta"]["cov"]) for c, r in alone.items()}
    B = np.stack([est[c][:P] for c in alone])                        # (C, P)
    V = np.stack([np.diag(cov[c])[:P] for c in alone])
    w = 1 / V
    mu_fe = (w * B).sum(0) / w.sum(0)
    Qs = (w * (B - mu_fe) ** 2).sum(0)
    k = len(alone)
    tau2 = np.maximum(0.0, (Qs - (k - 1)) / (w.sum(0) - (w ** 2).sum(0) / w.sum(0)))
    ws = 1 / (V + tau2)
    mu = (ws * B).sum(0) / ws.sum(0)
    var_mu = 1 / ws.sum(0)
    out = {}
    for i, c in enumerate(alone):
        lam = tau2 / (tau2 + V[i])
        th, C = est[c].copy(), cov[c].copy()
        th[:P] = mu + lam * (B[i] - mu)
        W = np.ones(len(th)); W[:P] = lam
        C = C * np.outer(W, W)
        C[np.arange(P), np.arange(P)] += (1 - lam) ** 2 * var_mu
        r = copy.deepcopy(alone[c])
        r["params"]["theta"]["est"], r["params"]["theta"]["cov"] = th.tolist(), C.tolist()
        out[c] = r
    return out, dict(tau2=tau2.tolist())


def summ(sh, tr):
    lo, hi = np.percentile(sh[1:], [2.5, 97.5], 0)
    return dict(mae=float(100 * np.abs(sh[0] - tr).mean()), cover=float(((lo <= tr) & (tr <= hi)).mean()),
                width=float(100 * (hi - lo).mean()))


def score(seed, delta):
    import time
    from dataclasses import replace

    import pandas as pd
    import torch
    from conjoint.cbc import covariates as cc
    from conjoint.cbc import mnp
    from conjoint.cbc import simulate as sm
    from conjoint.cbc.run import run
    from conjoint.cbc.simulator import Simulator

    torch.set_num_threads(4)
    t0 = time.time()
    D, country, means = survey(seed, delta)
    d, t = D.design, sm.tutorial_truth()
    P = d.n_params
    spec = mnp.MnpSpec(taste="diagonal", shares=SHARES, M=M, likelihood="task")
    quiet = lambda *_: None
    alone = {c: json.loads(json.dumps(run(subset(D, country == c), spec, hb_iters=0, log=quiet)[0], default=float))
             for c in SIZES}
    shrunk, eb = shrink(alone, P)
    cov = pd.DataFrame(dict(resp=D.resp_ids, country=country))
    cv, raw = cc.build(cov, D.resp_ids, ["country"])
    pooled = run(replace(D, Z=cv.Z), replace(spec, n_cov=cv.Q), hb_iters=0, log=quiet,
                 covariates=cc.to_meta(cv, raw))[0]
    lumped = run(D, spec, hb_iters=0, log=quiet)[0]
    X, prof = Simulator(lumped, n_draws=1).code(SHELF)
    rng = np.random.default_rng([57, int(delta * 100), seed, 1])
    pop = np.mean([true_shares(d, t, means[c], X, prof, rng) * SIZES[c] for c in SIZES], 0) \
        * len(SIZES) / sum(SIZES.values())
    out = dict(seed=seed, delta=delta, eb=eb, countries={})
    for c in SCORED:
        tr = true_shares(d, t, means[c], X, prof, rng)
        arms = dict(alone=Simulator(alone[c], n_draws=DRAWS), shrunk=Simulator(shrunk[c], n_draws=DRAWS),
                    separate=Simulator(pooled, n_draws=DRAWS, group=f"country: {c}"),
                    lumped=Simulator(lumped, n_draws=DRAWS))
        out["countries"][c] = dict(dist=float(100 * np.abs(tr - pop).mean()),
                                   **{a: summ(s.model_shares(X, prof), tr) for a, s in arms.items()})
    out["seconds"] = time.time() - t0
    return out


def summary(out, tag=""):
    from scipy import stats
    res = {}
    for delta in DELTAS:
        rows = [o for o in out if o["delta"] == delta]
        for c in SCORED:
            k = f"delta {delta} / {c}"
            r = dict(n=len(rows), dist=float(np.mean([o["countries"][c]["dist"] for o in rows])))
            base = np.array([o["countries"][c]["alone"]["mae"] for o in rows])
            for a in ("alone", "shrunk", "separate", "lumped"):
                m = np.array([o["countries"][c][a]["mae"] for o in rows])
                cv = np.mean([o["countries"][c][a]["cover"] for o in rows])
                wd = np.mean([o["countries"][c][a]["width"] for o in rows])
                e = dict(mae=round(float(m.mean()), 3), cover=round(float(cv), 3), width=round(float(wd), 2))
                if a != "alone" and len(rows) > 1:
                    dd = m - base
                    h = stats.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd))
                    e["minus_alone"] = [round(float(dd.mean()), 3), round(float(dd.mean() - h), 3),
                                        round(float(dd.mean() + h), 3)]
                r[a] = e
            res[k] = r
    (HERE / f"summary{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if app is not None:
    @app.function(image=image, cpu=4, memory=6144, timeout=7200)
    def one(seed, delta):
        return score(seed, delta)

    @app.local_entrypoint()
    def main(surveys: int = SURVEYS, tag: str = "", deltas: str = ""):
        ds = [float(x) for x in deltas.split(",")] if deltas else DELTAS
        calls = [one.spawn(s, dl) for dl in ds for s in range(surveys)]
        out = []
        for c in calls:
            try:
                out.append(c.get())
            except Exception as e:
                print("survey failed:", type(e).__name__, str(e)[:300], flush=True)
        (HERE / f"out{tag}.json").write_text(json.dumps(out, indent=1))
        summary(out, tag)


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary(json.loads((HERE / "out.json").read_text()))
    elif sys.argv[1:] == ["tiny"]:                                     # wiring: small countries, few draws
        SIZES = {"A100": 60, "A300": 80, **{f"C{i}": 100 for i in range(1, 4)}}
        T, M, DRAWS, R = 6, 32, 20, 20_000
        o = score(0, 0.5)
        print(json.dumps(o, indent=1))
