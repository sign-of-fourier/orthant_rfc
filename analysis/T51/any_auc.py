"""T51b: the user's actual scoring task (pre-registered 2026-11-11, before any result). T51 scored P(observed
pattern), which flips the correlation signs per row; the user scored P(any) = 1 - P(all n outcomes are 0) per row
and ranked rows by it (AUC against "any outcome = 1"). P(all 0) is one lower orthant with limits -eta and the
model's correlation R itself (no sign flips).

Setup as T51 (evaluate.py): d = 8 / 12 / 16 / 24, N = 350,000, Y drawn from the model; two correlations: T51's
2-factor (second factor with random signs) and one positive factor (loadings U(0.2, 0.7)). Score = 1 - P(all 0) at
the true parameters, per evaluator.
Arms: engine (compiled, "highest" with dup_corr 0, and "high"), OVUS, state-of-the-art GHK M = 256 / 1,024 (all rows),
library GHK (all rows), library scipy (time on 300 rows only).
Metrics: AUC of the score against any(Y) on all 350K rows, and its paired difference from GHK M = 1,024 (bootstrap
over rows, 200 reps, 95% CI); absolute probability error |P(all 0) - ref| (median, p99, mean) on 2,000 rows vs GHK
M = 65,536; wall time for 350K.
Reading (set before the run): an evaluator is as good as GHK for this task if its AUC difference CI contains 0 or
is within 0.0005; then the faster wins. modal run any_auc.py
T51c (2026-11-11, after T51b put P(any) at 0.98-0.999): --balanced --arms engine_highest,ovus; P(any) about 0.5,
engine vs OVUS only (user: no GHK / scipy rerun); paired AUC difference engine - OVUS."""
import json
import os

import modal

from evaluate import img as _img, secret

img = _img.add_local_python_source("evaluate")
app = modal.App("orthant-t51b")
N_ROWS = 350_000


@app.function(image=img, cpu=4, memory=16384, timeout=3 * 3600, secrets=[secret])
def run(d, structure, N=N_ROWS, seed=51, n_sub=2000, balanced=False, arms_only=None):
    import math
    import time

    import numpy as np
    import torch

    from conjoint.cbc import mnp
    from multivariate_probit import _mvn, orthant

    torch.set_num_threads(4)
    if orthant.tier != "paid":
        raise RuntimeError(f"orthant license not bound: {orthant._notice}")
    rng = np.random.default_rng(seed + d)
    l1 = rng.uniform(0.2, 0.7, d)
    l2 = rng.uniform(0.2, 0.7, d) * rng.choice([-1, 1], d)
    R = np.outer(l1, l1) + (np.outer(l2, l2) if structure == "two_factor" else 0)
    np.fill_diagonal(R, 1.0)
    X = np.c_[np.ones(N), rng.standard_normal((N, 3))]
    eta = X @ rng.normal(0, 0.5, (4, d))
    if balanced:                                        # T51c: intercepts so P(any) is about 0.5
        from scipy.stats import norm
        q = 1 - 0.5 ** (1 / d)                          # each outcome's rate if they were independent
        sd = np.sqrt(eta[:, :].var(0) + 1)
        eta = eta - eta.mean(0) + norm.ppf(q) * sd
    Y = eta + rng.multivariate_normal(np.zeros(d), R, N) > 0
    anyY = Y.any(1)
    A = -eta                                                            # P(all 0) = P(Z <= -eta)
    out = dict(d=d, structure=structure, N=N, any_rate=float(anyY.mean()),
               mean_abs_corr=float(np.abs(R[np.triu_indices(d, 1)]).mean()))
    sub = rng.choice(N, n_sub, replace=False)

    def ghk(ix, M, sd, step=None):
        dt = torch.float64
        base = torch.quasirandom.SobolEngine(d - 1, scramble=True, seed=sd).draw(M, dtype=dt)
        g = torch.Generator().manual_seed(sd + 7)
        step = step or max(1, int(1.5e8 // (M * d * 8)))
        Rt = torch.as_tensor(R, dtype=dt)
        res = []
        for lo in range(0, len(ix), step):
            r = ix[lo:lo + step]
            a = torch.as_tensor(A[r], dtype=dt)
            C = Rt.expand(len(r), d, d)
            with torch.no_grad():
                a, C = mnp.permute(a, C, mnp.genz_order(a, C))
                L = torch.linalg.cholesky(C)
                w = torch.remainder(base[None] + torch.rand((len(r), 1, d - 1), generator=g, dtype=dt), 1.0)
                res.append((torch.logsumexp(mnp.ghk(a[:, None, :], L, w), 1) - math.log(M)).exp().numpy())
        return np.concatenate(res)

    if arms_only:
        ref = None
    else:
        t = time.time()
        ref = 0.5 * (ghk(sub, 65536, 1001, 8) + ghk(sub, 65536, 2002, 8))
        out["ref_s"] = time.time() - t

    def auc(score, y):
        r = np.empty(len(score))
        r[np.argsort(score, kind="mergesort")] = np.arange(1, len(score) + 1)
        _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)        # ties: average ranks
        if (cnt > 1).any():
            s = np.bincount(inv, r) / cnt
            r = s[inv]
        n1 = y.sum()
        return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))

    scores = {}

    def eng(res):
        def f():
            kw = dict(resolution=res) if res != "highest" else dict(resolution=res, dup_corr=0.0)
            return np.concatenate([orthant.cdf(np.ascontiguousarray(A[lo:lo + 50_000]), R, **kw)
                                   for lo in range(0, N, 50_000)])
        return f

    arms = [("engine_highest", eng("highest")), ("engine_high", eng("high")), ("ovus", eng("ovus")),
            ("ghk_sota_256", lambda: ghk(np.arange(N), 256, 3259)), ("ghk_sota_1024", lambda: ghk(np.arange(N), 1024, 4027)),
            ("ghk_lib", lambda: np.concatenate([_mvn.lower_orthant(A[lo:lo + 20_000],
                                                np.repeat(R[:, :, None], len(A[lo:lo + 20_000]), 2), "ghk")
                                                for lo in range(0, N, 20_000)]))]
    if arms_only:
        arms = [a for a in arms if a[0] in arms_only]
    for name, f in arms:
        t = time.time()
        p0 = np.clip(f(), 0.0, 1.0)
        sec = time.time() - t
        scores[name] = 1.0 - p0
        out[name] = dict(seconds=sec, auc=auc(1.0 - p0, anyY), at_or_below_0=int((p0 <= 0).sum()))
        if ref is not None:
            e = np.abs(p0[sub] - ref)
            out[name].update(abs_err_median=float(np.median(e)), abs_err_p99=float(np.percentile(e, 99)),
                             abs_err_mean=float(e.mean()))
        print(d, structure, name, out[name], flush=True)
    if not arms_only:
        tix = np.arange(300)
        t = time.time()
        _mvn.lower_orthant(A[tix], np.repeat(R[:, :, None], 300, 2), "scipy")
        out["scipy_lib"] = dict(seconds_extrapolated=(time.time() - t) * N / 300)
    # paired bootstrap of AUC differences vs GHK M = 1,024 (T51c: engine vs OVUS)
    brng = np.random.default_rng(7)
    bname = "ghk_sota_1024" if "ghk_sota_1024" in scores else "ovus"
    base = scores[bname]
    diffs = {k: [] for k in scores if k != bname}
    for _ in range(200):
        ix = brng.integers(0, N, N)
        a0 = auc(base[ix], anyY[ix])
        for k in diffs:
            diffs[k].append(auc(scores[k][ix], anyY[ix]) - a0)
    for k, v in diffs.items():
        out[k]["auc_diff_vs"] = bname
        out[k]["auc_diff_vs_ghk1024"] = out[k]["auc"] - out[bname]["auc"]
        out[k]["auc_diff_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


@app.local_entrypoint()
def main(ds: str = "8,12,16,24", structures: str = "two_factor,one_factor", out_file: str = "out_t51b.json",
         balanced: bool = False, arms: str = ""):
    ao = tuple(arms.split(",")) if arms else None
    calls = [run.spawn(int(x), s, balanced=balanced, arms_only=ao) for s in structures.split(",") for x in ds.split(",")]
    res = []
    for c in calls:
        try:
            res.append(c.get())
        except Exception as e:
            print("failed:", type(e).__name__, str(e)[:300])
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), out_file), "w"), indent=1)
