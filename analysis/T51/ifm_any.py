"""T51d: the user's pipeline (pre-registered 2026-11-11, before any result). Fit an MVP with multivariate-probit's
IFM, dependence="pairwise" (stage 1 linear probit margins with 5-fold out-of-fold indices, stage 2 one rho per pair,
then the nearest-correlation projection), on a training set; score a 350K holdout by P(any) = 1 - P(all 0) with
the fitted margins and fitted R; AUC against any(Y) on the holdout.

Data per (d, structure): d = 4 and 9; 3 covariates + intercept, beta ~ N(0, 0.5), intercepts set so P(any) is
about 0.4; training N = 20,000, holdout 350,000, Y from the true model. Structures for the true R:
  two_factor  T51's (loadings U(0.2, 0.7), random signs on the second factor)
  strong      one factor with loadings U(0.7, 0.95) plus a second mixed-sign factor scaled so the true R's
              smallest eigenvalue is about 0.02 (near-singular, so pairwise estimates may need projection)
Arms on the holdout (user: no GHK / scipy): engine "highest" dup_corr 0 via orthant.cdf; OVUS; also the library's
own path model.predict_proba(X).any() with evaluator="orthant", resolution="highest" (to confirm the direct call
matches it). Oracle: engine "highest" at the true parameters (the AUC ceiling for this data).
Reported: fitted R's smallest eigenvalue (raw pairwise and projected), whether projection changed R, max |R_fit -
R_true|, AUC per arm, paired bootstrap (200) engine - OVUS with 95% CI, rows the engine puts at P(all 0) <= 0,
wall times. Reading: engine beats OVUS at d if the CI excludes 0 in the engine's favour.
modal run ifm_any.py"""
import json
import os

import modal

from evaluate import img as _img, secret

img = _img.add_local_python_source("evaluate")
app = modal.App("orthant-t51d")


@app.function(image=img, cpu=4, memory=16384, timeout=2 * 3600, secrets=[secret])
def run(d, structure, n_train=20_000, n_hold=350_000, seed=514):
    import time

    import numpy as np
    from scipy.stats import norm

    from multivariate_probit import MultivariateProbit, orthant
    from multivariate_probit.ifm import pairwise_correlation

    if orthant.tier != "paid":
        raise RuntimeError(f"orthant license not bound: {orthant._notice}")
    rng = np.random.default_rng(seed + d + (0 if structure == "two_factor" else 1000))
    l1 = rng.uniform(0.2, 0.7, d) if structure == "two_factor" else rng.uniform(0.7, 0.95, d)
    l2 = rng.uniform(0.2, 0.7, d) * rng.choice([-1, 1], d)
    if structure == "strong":
        R0 = np.outer(l1, l1)
        np.fill_diagonal(R0, 1.0)
        lo, hi = 0.0, 3.0                                   # scale the 2nd factor until R's min eigenvalue ~ 0.02
        for _ in range(60):
            s = (lo + hi) / 2
            Rs = R0 + s * s * np.outer(l2, l2)
            Rs = Rs / np.sqrt(np.outer(np.diag(Rs), np.diag(Rs)))
            lo, hi = (s, hi) if np.linalg.eigvalsh(Rs)[0] > 0.02 else (lo, s)
        R = Rs
    else:
        R = np.outer(l1, l1) + np.outer(l2, l2)
    np.fill_diagonal(R, 1.0)
    B = rng.normal(0, 0.5, (4, d))
    N = n_train + n_hold
    X = rng.standard_normal((N, 3))
    eta = np.c_[np.ones(N), X] @ B
    q = 1 - 0.6 ** (1 / d)
    B[0] += -eta.mean(0) + norm.ppf(q) * np.sqrt(eta.var(0) + 1)
    eta = np.c_[np.ones(N), X] @ B
    Y = (eta + rng.multivariate_normal(np.zeros(d), R, N) > 0).astype(int)
    tr, ho = slice(0, n_train), slice(n_train, N)
    anyY = Y[ho].any(1)
    out = dict(d=d, structure=structure, n_train=n_train, n_hold=n_hold, any_rate=float(anyY.mean()),
               true_min_eig=float(np.linalg.eigvalsh(R)[0]))

    t = time.time()
    m = MultivariateProbit(dependence="pairwise", evaluator="orthant", resolution="highest", random_state=0)
    m.fit(X[tr], Y[tr])
    out["fit_s"] = time.time() - t
    raw = pairwise_correlation(m.eta_, Y[tr].astype(float), project=False)
    Rf = m.correlation_
    out.update(raw_min_eig=float(np.linalg.eigvalsh(raw)[0]), fit_min_eig=float(np.linalg.eigvalsh(Rf)[0]),
               projected=bool(np.abs(raw - Rf).max() > 1e-12), max_abs_R_err=float(np.abs(Rf - R).max()),
               fit_cond=float(np.linalg.cond(Rf)))
    A = -m.decision_function(X[ho])

    def auc(score, y):
        r = np.empty(len(score))
        r[np.argsort(score, kind="mergesort")] = np.arange(1, len(score) + 1)
        _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
        if (cnt > 1).any():
            r = (np.bincount(inv, r) / cnt)[inv]
        n1 = y.sum()
        return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))

    def cdf(a, C, **kw):
        return np.concatenate([orthant.cdf(np.ascontiguousarray(a[i:i + 50_000]), C, **kw)
                               for i in range(0, len(a), 50_000)])

    scores = {}
    arms = [("engine_highest", lambda: cdf(A, Rf, resolution="highest", dup_corr=0.0)),
            ("ovus", lambda: cdf(A, Rf, resolution="ovus")),
            ("library_any", lambda: 1.0 - m.predict_proba(X[ho]).any()),
            ("oracle", lambda: cdf(-eta[ho], R, resolution="highest", dup_corr=0.0))]
    for name, f in arms:
        t = time.time()
        p0 = np.clip(f(), 0.0, 1.0)
        scores[name] = 1.0 - p0
        out[name] = dict(seconds=time.time() - t, auc=auc(1.0 - p0, anyY), at_or_below_0=int((p0 <= 0).sum()))
        print(d, structure, name, out[name], flush=True)
    out["library_vs_direct_max_abs"] = float(np.abs(scores["library_any"] - scores["engine_highest"]).max())
    out["engine_vs_ovus_p_max_abs"] = float(np.abs(scores["ovus"] - scores["engine_highest"]).max())
    brng = np.random.default_rng(7)
    diffs = []
    for _ in range(200):
        ix = brng.integers(0, n_hold, n_hold)
        diffs.append(auc(scores["engine_highest"][ix], anyY[ix]) - auc(scores["ovus"][ix], anyY[ix]))
    out["engine_minus_ovus"] = dict(est=out["engine_highest"]["auc"] - out["ovus"]["auc"],
                                    ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))])
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}), out["engine_minus_ovus"], flush=True)
    return out


@app.local_entrypoint()
def main(ds: str = "4,9", structures: str = "two_factor,strong", out_file: str = "out_t51d.json"):
    calls = [run.spawn(int(x), s) for s in structures.split(",") for x in ds.split(",")]
    res = []
    for c in calls:
        try:
            res.append(c.get())
        except Exception as e:
            print("failed:", type(e).__name__, str(e)[:300])
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), out_file), "w"), indent=1)
