"""T75 (stylized): tiered screen for the next 32-recipe test round (T74's GP and target, brute-force ranking).

Pool: the POOL recipes with the highest marginal PI out of 50,000 random ones. Candidates: random 32-recipe subsets
of the pool. Every method scores P(all 32 <= tau) (q-PI = 1 - that) for a batch; a tiered screen ranks many batches
with a cheap method, keeps the best, rescores them with a better one, and so on.
Methods:
  independence           product of the marginals
  engine low/high/highest, OVUS   one orthant per batch (multivariate-probit 0.3.6)
  GHK-M                  scrambled Sobol, per-row variable order
  shared draws N         N joint draws over the whole pool made once; a batch's q-PI = share of draws whose max over
                         its 32 columns beats tau (the fixed-pool method: cost N x 32 per batch, no orthant)
Pilot: PILOT random batches scored by every method and by the reference (GHK 2^14, 4 scramblings); reports cost per
batch, Spearman vs truth, and recall of the true top 1% / 5% at each keep fraction (sets the tier sizes).
    python t75.py pilot [pool]   -> out/pilot_<pool>.md
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr
from scipy.stats import qmc, spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent / "T74"))
import t74  # noqa: E402

OUT = Path(__file__).parent / "out"
Q = t74.Q
PILOT = 2000


class Pool:
    def __init__(self, seed, size):
        self.gp = gp = t74.GP(seed)
        self.tau, _, _ = t74.calibrate(gp, seed)              # T74's tau: start batch q-PI 0.03
        C = np.random.default_rng([751, seed]).uniform(0, 1, (50_000, t74.DIM))
        mc, sd = [], []
        for c in np.array_split(C, 25):
            Kn = t74.kern(gp.X, c)
            a = solve_triangular(gp.L, Kn, lower=True)
            mc.append(Kn.T @ gp.alpha)
            sd.append(np.sqrt(np.maximum(1 - (a * a).sum(0), 1e-12)))
        mc, sd = np.concatenate(mc), np.concatenate(sd)
        top = np.argsort(-ndtr((mc - self.tau) / sd))[:size]
        self.Z = C[top]
        self.m, self.S, _ = gp.post(self.Z)                   # pool mean (P,), cov (P, P)
        self.Lp = np.linalg.cholesky(self.S + 1e-8 * np.eye(size))

    def batches(self, idx):
        """idx (n, Q) -> upper limits (n, Q), covariances (n, Q, Q)."""
        return self.tau - self.m[idx], self.S[idx[:, :, None], idx[:, None, :]]


def ghk(up, S, M, seed, chunk=64):
    """GHK with scrambled Sobol and a per-row variable order (tightest bound first)."""
    U = qmc.Sobol(Q, scramble=True, seed=seed).random(M)
    out = np.empty(len(up))
    for r0 in range(0, len(up), chunk):
        a, C = up[r0:r0 + chunk], S[r0:r0 + chunk]
        o = np.argsort(a / np.sqrt(np.einsum("nii->ni", C)), 1)
        a = np.take_along_axis(a, o, 1)
        C = np.take_along_axis(np.take_along_axis(C, o[:, :, None], 1), o[:, None, :], 2)
        out[r0:r0 + chunk] = t74.ghk_ordered(a, C, U)
    return out


def methods(pool):
    from multivariate_probit import orthant
    eng = lambda **kw: (lambda up, S, idx: np.asarray(orthant.cdf(up, S, **kw), float))
    out = {
        "independence": lambda up, S, idx: ndtr(up / np.sqrt(np.einsum("nii->ni", S))).prod(1),
        "engine low": eng(resolution="low"), "engine high": eng(resolution="high"),
        "engine highest": eng(resolution="highest"), "OVUS": eng(resolution="ovus"),
        "GHK-256": lambda up, S, idx: ghk(up, S, 256, 1), "GHK-1024": lambda up, S, idx: ghk(up, S, 1024, 1),
    }
    for N in (1024, 4096):
        F = pool.m[None] + np.random.default_rng(N).standard_normal((N, len(pool.m))) @ pool.Lp.T     # (N, P), once
        def shared(up, S, idx, F=F, chunk=256):
            res = np.empty(len(idx))
            for r0 in range(0, len(idx), chunk):
                res[r0:r0 + chunk] = (F[:, idx[r0:r0 + chunk]].max(2) <= pool.tau).mean(0)
            return res
        out[f"shared draws {N}"] = shared
    return out


def pilot(size=500, seed=0):
    pool = Pool(seed, size)
    idx = np.array([np.random.default_rng([752, seed, b]).choice(size, Q, replace=False) for b in range(PILOT)])
    up, S = pool.batches(idx)
    t0 = time.perf_counter()
    ref = np.mean([ghk(up, S, 2 ** 12, 7500 + k) for k in range(4)], 0)
    t_ref = time.perf_counter() - t0
    pi = 1 - ref
    R = S / np.sqrt(np.einsum("nii->ni", S)[:, :, None] * np.einsum("nii->ni", S)[:, None, :])
    off = R[:, ~np.eye(Q, dtype=bool)]
    lines = [f"# T75 pilot: pool {size}, {PILOT} random batches, seed {seed}", "",
             f"tau {pool.tau:.3f}; true q-PI of random batches: median {np.median(pi):.3f}, p99 {np.quantile(pi, .99):.3f}, "
             f"max {pi.max():.3f}; batch max |corr| median {np.median(np.abs(off).max(1)):.2f}; "
             f"reference {1e6 * t_ref / PILOT:.0f} us/batch", "",
             "| method | us / batch | Spearman vs truth | mean |dq-PI| | overclaim on true top 1% | "
             "recall true top 1% @ keep 5 / 10 / 25% | recall true top 5% @ keep 10 / 25% |",
             "|---|---|---|---|---|---|---|"]
    top1 = pi >= np.quantile(pi, .99)
    top5 = pi >= np.quantile(pi, .95)
    for name, f in methods(pool).items():
        t0 = time.perf_counter()
        P = f(up, S, idx)
        us = 1e6 * (time.perf_counter() - t0) / PILOT
        est = 1 - P
        rank = np.argsort(-est)
        rec = lambda top, k: top[rank[:int(k * PILOT)]].sum() / top.sum()
        lines.append(f"| {name} | {us:.0f} | {spearmanr(est, pi)[0]:.3f} | {np.abs(est - pi).mean():.4f} | "
                     f"{(est - pi)[top1].mean():+.4f} | {rec(top1, .05):.2f} / {rec(top1, .10):.2f} / {rec(top1, .25):.2f} | "
                     f"{rec(top5, .10):.2f} / {rec(top5, .25):.2f} |")
        print(lines[-1], flush=True)
    (OUT / f"pilot_{size}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3]))




def local_candidates(pool, n, seed=0, kmin=1, kmax=4):
    """Local moves around T74's GHK-1024 optimum (seed 0): swap k = 1-4 recipes, each for a pool recipe or a jittered
    copy of a batch recipe (sd 0.03: near-duplicates). Returns points (n, Q, DIM)."""
    import pandas as pd
    df = pd.read_csv(Path(__file__).parent.parent / "T74" / "out" / "results.csv")
    x = df[(df.seed == seed) & (df.arm == "GHK-1024 fixed")].x.iloc[0]
    base = np.array([float(v) for v in x.split()]).reshape(Q, t74.DIM)
    rng = np.random.default_rng([753, seed])
    out = np.repeat(base[None], n, 0)
    for c in range(n):
        for j in rng.choice(Q, rng.integers(kmin, kmax + 1), replace=False):
            if rng.random() < 0.5:
                out[c, j] = pool.Z[rng.integers(len(pool.Z))]
            else:
                out[c, j] = np.clip(base[rng.integers(Q)] + 0.03 * rng.standard_normal(t74.DIM), 0, 1)
    return base, out


def pilot_local(n=2000, seed=0, kmin=1, kmax=4):
    pool = Pool(seed, 500)
    base, pts = local_candidates(pool, n, seed, kmin, kmax)
    ms, Ss = zip(*[pool.gp.post(p)[:2] for p in pts])
    up, S = pool.tau - np.array(ms), np.array(Ss)
    ref = 1 - np.mean([ghk(up, S, 2 ** 12, 7500 + k) for k in range(4)], 0)
    mb, Sb, _ = pool.gp.post(base)
    base_pi = 1 - np.mean([ghk((pool.tau - mb)[None], Sb[None], 2 ** 12, 7500 + k) for k in range(4)])
    R = S / np.sqrt(np.einsum("nii->ni", S)[:, :, None] * np.einsum("nii->ni", S)[:, None, :])
    mx = np.abs(R[:, ~np.eye(Q, dtype=bool)]).max(1)
    top1 = ref >= np.quantile(ref, .99)
    lines = [f"# T75 local pilot: {n} moves of {kmin}-{kmax} recipes around T74's optimum (seed {seed})", "",
             f"base true q-PI {base_pi:.4f}; candidates: median {np.median(ref):.4f}, p99 {np.quantile(ref, .99):.4f}, "
             f"max {ref.max():.4f} ({(ref > base_pi).sum()} beat the base); max |corr| median {np.median(mx):.2f}, "
             f"share >= 0.97 {np.mean(mx >= 0.97):.2f}", "",
             "| method | us / batch | Spearman | overclaim on true top 1% | recall true top 1% @ keep 1 / 5 / 10% | "
             "regret of #1 | regret of best of top 10 (by truth) |", "|---|---|---|---|---|---|---|"]
    for name, f in methods(pool).items():
        if name.startswith("shared"):
            continue                                       # pool draws don't cover jittered new points
        t0 = time.perf_counter()
        est = 1 - f(up, S, None)
        us = 1e6 * (time.perf_counter() - t0) / n
        rank = np.argsort(-est)
        rec = lambda k: top1[rank[:max(1, int(k * n))]].sum() / top1.sum()
        lines.append(f"| {name} | {us:.0f} | {spearmanr(est, ref)[0]:.3f} | {(est - ref)[top1].mean():+.4f} | "
                     f"{rec(.01):.2f} / {rec(.05):.2f} / {rec(.10):.2f} | {ref.max() - ref[rank[0]]:.4f} | "
                     f"{ref.max() - ref[rank[:10]].max():.4f} |")
        print(lines[-1], flush=True)
    (OUT / f"pilot_local_{kmin}_{kmax}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3]))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if cmd == "pilot":
        pilot(int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    elif cmd == "local":
        pilot_local(kmin=int(sys.argv[2]) if len(sys.argv) > 2 else 1, kmax=int(sys.argv[3]) if len(sys.argv) > 3 else 4)
