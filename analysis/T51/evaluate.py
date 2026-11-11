"""T51: evaluation-only multivariate-probit scoring at scale (pre-registered 2026-11-11, before any result).

Question (user, 2026-11-11): scoring a 350K-row holdout from a fitted MVP at d > 8, every evaluator in
multivariate-probit except the engine timed out; OVUS finished but the engine was more accurate at larger d, and
per-row error adds up over many rows. Does that hold against a state-of-the-art GHK, not only the library's?

Setup per d in (8, 12, 16, 24): an MVP with a 2-factor correlation (loadings U(0.2, 0.7), random signs on the second
factor; unit diagonal), linear predictor eta = X beta (3 covariates + intercept, beta ~ N(0, 0.5)), N = 350,000 rows,
Y drawn from the model. Each row's probability P(Y = y | x) at the true parameters is a lower orthant with
signed limits and signed correlations (the library's pattern_prob). Modal CPU, 4 cores, 16 GB.

Arms:
  engine  multivariate-probit's compiled orthant, resolution="highest", dup_corr=0 (the user's setting), all rows,
          one process; also resolution="high" (default)
  ovus    compiled, resolution="ovus", all rows
  ghk_sota  torch GHK as in conjoint mnp: Genz-Bretz order per row, scrambled Sobol with a per-row random shift,
          4 threads, chunked; M = 256 and 1,024, all rows
  ghk_lib   the library's evaluator="ghk" (n_draws 512) on 20,000 rows, time extrapolated linearly
  scipy_lib the library's evaluator="scipy" on 300 rows, time extrapolated linearly
Reference: ghk_sota at M = 65,536 on a random 2,000-row subsample (two independent shifts; their difference bounds
the reference noise). Error per row e = log P_arm - log P_ref on the subsample. Summed holdout log-likelihood error
over 350K = 350,000 x mean(e), 95% CI from the subsample SE; also median and p99 |e|.

Pre-registered reading: at each d, an arm is dominated if another arm is at least as fast (350K wall time) and has a
smaller |summed error| (CI upper bound). The engine "wins at d" if it is not dominated and it dominates the library
GHK and OVUS. The user's claim is supported if the engine wins at every d >= 12.
modal run evaluate.py"""
import json
import os

import modal

ROOT = "/home/ubuntu/projects"
img = (modal.Image.debian_slim(python_version="3.12")
       .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3", "cryptography")
       .add_local_dir(f"{ROOT}/multivariate_probit/src/multivariate_probit", "/root/multivariate_probit")
       .add_local_python_source("conjoint"))
app = modal.App("orthant-t51")
secret = modal.Secret.from_dotenv(f"{ROOT}/orthant_rfc")
N_ROWS = 350_000


@app.function(image=img, cpu=4, memory=16384, timeout=4 * 3600, secrets=[secret])
def run(d, N=N_ROWS, seed=51, n_sub=2000, engine_only=False):
    import math
    import resource
    import time

    import numpy as np
    import torch

    from conjoint.cbc import mnp
    from multivariate_probit import _mvn, orthant

    torch.set_num_threads(4)
    if orthant.tier != "paid":
        raise RuntimeError(f"orthant license not bound in the container: {orthant._notice}")
    out = dict(d=d, N=N)
    rng = np.random.default_rng(seed + d)
    l1 = rng.uniform(0.2, 0.7, d)
    l2 = rng.uniform(0.2, 0.7, d) * rng.choice([-1, 1], d)
    R = np.outer(l1, l1) + np.outer(l2, l2)
    np.fill_diagonal(R, 1.0)
    X = np.c_[np.ones(N), rng.standard_normal((N, 3))]
    beta = rng.normal(0, 0.5, (4, d))
    eta = X @ beta
    Y = (eta + rng.multivariate_normal(np.zeros(d), R, N) > 0).astype(float)
    s = 2 * Y - 1
    A = s * eta                                                         # (N, d) upper limits
    out["mean_abs_corr"] = float(np.abs(R[np.triu_indices(d, 1)]).mean())

    def cov_rows(ix):                                                   # (n, d, d) signed correlations
        ss = s[ix]
        return ss[:, :, None] * ss[:, None, :] * R[None]

    sub = rng.choice(N, n_sub, replace=False)
    rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    def ghk_sota(ix, M, shift_seed, chunk_rows=None):
        dt = torch.float64
        base = torch.quasirandom.SobolEngine(d - 1, scramble=True, seed=shift_seed).draw(M, dtype=dt)
        g = torch.Generator().manual_seed(shift_seed + 7)
        step = chunk_rows or max(1, int(1.5e8 // (M * d * 8)))
        res = []
        for lo in range(0, len(ix), step):
            r = ix[lo:lo + step]
            a = torch.as_tensor(A[r], dtype=dt)
            C = torch.as_tensor(cov_rows(r), dtype=dt)
            with torch.no_grad():
                perm = mnp.genz_order(a, C)
                a, C = mnp.permute(a, C, perm)
                L = torch.linalg.cholesky(C)
                w = torch.remainder(base[None] + torch.rand((len(r), 1, d - 1), generator=g, dtype=dt), 1.0)
                lw = mnp.ghk(a[:, None, :], L, w)
                res.append((torch.logsumexp(lw, 1) - math.log(M)).numpy())
        return np.concatenate(res)

    # reference
    t = time.time()
    ref1 = ghk_sota(sub, 65536, 1001, chunk_rows=8)
    ref2 = ghk_sota(sub, 65536, 2002, chunk_rows=8)
    ref = 0.5 * (ref1 + ref2)
    out["ref"] = dict(seconds=time.time() - t, half_diff_median=float(np.median(np.abs(ref1 - ref2)) / 2),
                      half_diff_sum_350k=float(N * np.mean(ref1 - ref2) / 2))

    def score(name, logp_sub, seconds, extrapolated=False, n_timed=None):
        e = logp_sub - ref
        m, se = float(e.mean()), float(e.std(ddof=1) / math.sqrt(len(e)))
        out[name] = dict(seconds_350k=seconds, extrapolated=extrapolated, n_timed=n_timed,
                         median_abs=float(np.median(np.abs(e))), p99_abs=float(np.percentile(np.abs(e), 99)),
                         sum_err=N * m, sum_err_ci=[N * (m - 1.96 * se), N * (m + 1.96 * se)],
                         nonfinite=int((~np.isfinite(logp_sub)).sum()), rss_mb=rss())
        print(d, name, {k: v for k, v in out[name].items()}, flush=True)

    allix = np.arange(N)

    def engine(res):
        def f(ix):
            ps = []
            for lo in range(0, len(ix), 50_000):
                r = ix[lo:lo + 50_000]
                ps.append(orthant.cdf(np.ascontiguousarray(A[r]), np.ascontiguousarray(cov_rows(r)),
                                      resolution=res, dup_corr=0.0) if res != "ovus" else
                          orthant.cdf(np.ascontiguousarray(A[r]), np.ascontiguousarray(cov_rows(r)), resolution=res))
            return np.concatenate(ps)
        return f

    for name, f in [("engine_highest", engine("highest")), ("engine_high", engine("high")), ("ovus", engine("ovus"))]:
        try:
            t = time.time(); p_all = f(allix); sec = time.time() - t
            score(name, np.log(np.clip(p_all[sub], 1e-300, None)), sec)
        except Exception as e:
            out[name] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
            print(d, name, out[name], flush=True)

    out["tier"] = orthant.tier
    if engine_only:
        return out
    for M in (256, 1024):
        t = time.time(); lp = ghk_sota(allix, M, 3003 + M); sec = time.time() - t
        score(f"ghk_sota_{M}", lp[sub], sec)

    for name, ev, n_t in [("ghk_lib", "ghk", 20_000), ("scipy_lib", "scipy", 300)]:
        n_t = min(n_t, N)
        tix = np.arange(n_t)
        t = time.time()
        _mvn.lower_orthant(A[tix], np.moveaxis(cov_rows(tix), 0, 2), ev)
        sec = (time.time() - t) * N / n_t
        p_sub = _mvn.lower_orthant(A[sub], np.moveaxis(cov_rows(sub), 0, 2), ev) if ev == "ghk" else None
        if p_sub is not None:
            score(name, np.log(np.clip(p_sub, 1e-300, None)), sec, extrapolated=True, n_timed=n_t)
        else:
            out[name] = dict(seconds_350k=sec, extrapolated=True, n_timed=n_t, accuracy="not scored (Genz QMC, "
                             "scipy's own error control)")
            print(d, name, out[name], flush=True)
    return out


@app.local_entrypoint()
def main(ds: str = "8,12,16,24", out_file: str = "out_t51.json", engine_only: bool = False):
    res = []
    for c in [run.spawn(int(x), engine_only=engine_only) for x in ds.split(",")]:
        try:
            res.append(c.get())
        except Exception as e:
            print("failed:", type(e).__name__, str(e)[:300])
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), out_file), "w"), indent=1)
