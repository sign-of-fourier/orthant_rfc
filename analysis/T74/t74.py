"""T74 (stylized): choose the next 32 product concepts to test, jointly, in a continuous design space.

A food company has tested N_OBS recipes (points in [0, 1]^DIM: sweetness, acidity, texture, ...). A GP (RBF kernel)
models appeal over the whole space. The next test round has Q slots. Goal: choose all Q recipes at once to maximize
    q-PI = P(at least one of the Q beats the bestseller by DELTA) = 1 - P(f(x_1) <= tau, ..., f(x_Q) <= tau)
one Q-dim orthant per candidate batch; the batch's joint distribution only exists once the batch is chosen (no draws
can be made up front over a continuous space). Every arm runs the same optimizer: L-BFGS-B over all Q x DIM
coordinates at once (joint search), forward differences batched into one call per gradient (each perturbation moves
one recipe, so only its row of the posterior covariance is recomputed). Same start per seed (top-Q marginal PI out
of 5,000 random recipes). Final batch scored by GHK 2^15 (8 scramblings).

Arms:
  engine low / high / highest, OVUS     one orthant per batch (multivariate-probit 0.3.6)
  GHK-M fixed                           fixed scrambled Sobol points, fixed variable order (smooth, deterministic)
  draws N (BoTorch-style)               fixed base normals reparameterized through each batch's Cholesky,
                                        f = m + L z; q-PI = mean_n sigmoid((max_i f_i - tau) / 1e-3) (qPI's default)

    python t74.py check    # calibrate DELTA
    python t74.py tiny
    python t74.py run      # -> out/results.csv, out/summary.md
"""
import os
import sys

THREADS = "2"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = THREADS

import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, ndtr, ndtri
from scipy.stats import qmc

OUT = Path(__file__).parent / "out"
DIM = 6
N_OBS = 300
ELL = 0.35
NOISE = 0.1
Q = 32
FD_H = 1e-4
MAXITER = 100
SEEDS = 3
TARGET_START_PI = 0.03           # DELTA set so the start batch has q-PI ~ 0.03 (0.30 saturates: optimum ~0.95)


# ---------------------------------------------------------------------------------------------------------------
# GP posterior
# ---------------------------------------------------------------------------------------------------------------
def kern(A, B):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * ELL ** 2))


class GP:
    def __init__(self, seed):
        rng = np.random.default_rng([74, seed])
        self.X = rng.uniform(0, 1, (N_OBS, DIM))
        K = kern(self.X, self.X)
        f = np.linalg.cholesky(K + 1e-8 * np.eye(N_OBS)) @ rng.standard_normal(N_OBS)
        y = f + NOISE * rng.standard_normal(N_OBS)
        self.L = np.linalg.cholesky(K + NOISE ** 2 * np.eye(N_OBS))
        self.alpha = cho_solve((self.L, True), y)
        self.best = float(np.max(kern(self.X, self.X) @ self.alpha))     # bestseller: best posterior mean tested

    def post(self, Z):
        """mean (q,), cov (q, q) at points Z (q, DIM), plus A = L^-1 K_nZ for row updates."""
        Kn = kern(self.X, Z)
        A = solve_triangular(self.L, Kn, lower=True)
        m = Kn.T @ self.alpha
        S = kern(Z, Z) - A.T @ A
        return m, S + 1e-9 * np.eye(len(Z)), A

    def batch_rows(self, Z):
        """Base batch plus every one-coordinate forward step: (1 + Q*DIM) means and covariances, row updates only."""
        m0, S0, A0 = self.post(Z)
        n = Q * DIM
        M = np.repeat(m0[None], n + 1, 0)
        S = np.repeat(S0[None], n + 1, 0)
        Zp = np.repeat(Z[None], n, 0)                                     # (n, Q, DIM)
        j = np.repeat(np.arange(Q), DIM)
        k = np.tile(np.arange(DIM), Q)
        Zp[np.arange(n), j, k] += FD_H
        zj = Zp[np.arange(n), j]                                           # (n, DIM): the moved recipe
        kn = kern(self.X, zj)                                              # (N_OBS, n)
        a = solve_triangular(self.L, kn, lower=True)                       # (N_OBS, n)
        M[1:, :][np.arange(n), j] = kn.T @ self.alpha
        row = np.exp(-((zj[:, None, :] - Zp) ** 2).sum(-1) / (2 * ELL ** 2)) - a.T @ A0      # (n, Q) vs base points
        row[np.arange(n), j] = 1.0 - (a * a).sum(0) + 1e-9
        Sv = S[1:]
        Sv[np.arange(n), j, :] = row
        Sv[np.arange(n), :, j] = row
        return M, S


# ---------------------------------------------------------------------------------------------------------------
# Evaluators of P(all f <= tau)
# ---------------------------------------------------------------------------------------------------------------
class EngineEval:
    def __init__(self, res):
        from multivariate_probit import orthant
        self.orthant, self.res = orthant, res

    def __call__(self, M, S, tau):
        return np.asarray(self.orthant.cdf(tau - M, S, resolution=self.res), float)


class GHKFixed:
    def __init__(self, M, seed=1):
        self.U = qmc.Sobol(Q, scramble=True, seed=seed).random(M)
        self.order = None

    def __call__(self, M, S, tau):
        up = tau - M
        if self.order is None:
            self.order = np.argsort(up[0] / np.sqrt(np.diag(S[0])))
        o = self.order
        return ghk_ordered(up[:, o], S[:, o][:, :, o], self.U)


def ghk_ordered(a, S, U, row_chunk=32, draw_chunk=1024):
    n, d = a.shape
    L = np.linalg.cholesky(S)
    out = np.empty(n)
    for r0 in range(0, n, row_chunk):
        Lc, ac = L[r0:r0 + row_chunk], a[r0:r0 + row_chunk]
        tot = np.zeros(Lc.shape[0])
        for m0 in range(0, len(U), draw_chunk):
            u = U[m0:m0 + draw_chunk]
            z = np.zeros((Lc.shape[0], u.shape[0], d))
            w = np.ones((Lc.shape[0], u.shape[0]))
            for k in range(d):
                mu = (z[:, :, :k] @ Lc[:, k, :k][:, :, None])[..., 0] if k else 0.0
                b = (ac[:, k][:, None] - mu) / Lc[:, k, k][:, None]
                p = ndtr(b)
                w *= p
                if k < d - 1:
                    z[:, :, k] = ndtri(np.clip(u[None, :, k] * p, 1e-300, 1 - 1e-16))
            tot += w.sum(1)
        out[r0:r0 + row_chunk] = tot / len(U)
    return out


class DrawsBoTorch:
    """Reparameterized MC with fixed base normals; sigmoid-smoothed indicator as in BoTorch's qPI (tau = 1e-3)."""
    def __init__(self, N, seed=1, temp=1e-3):
        self.Z = np.random.default_rng(seed).standard_normal((N, Q))
        self.temp = temp

    def __call__(self, M, S, tau):
        L = np.linalg.cholesky(S)                                          # (r, Q, Q)
        out = np.empty(len(M))
        for i in range(len(M)):
            f = M[i] + self.Z @ L[i].T                                     # (N, Q)
            out[i] = 1.0 - expit((f.max(1) - tau) / self.temp).mean()      # P(all <= tau)
        return out


class Unreleased:
    """An unreleased engine variant (not in the public package); the arm is skipped where it is not installed."""
    def __init__(self, cut=0.5):
        sys.path.insert(0, str(Path(__file__).parent.parent / "T38" / "private"))
        import blockauto
        from multivariate_probit import orthant
        self.ba, self.orthant, self.cut = blockauto, orthant, cut

    def __call__(self, M, S, tau):
        up = tau - M
        key = self.ba.keys_of(S[:1], self.cut)[0]
        P = self.ba.cdf(up, S, order=2, keys=[key] * len(up), fallback=False)[0]
        bad = ~(P > 0)
        if bad.any():
            P[bad] = np.asarray(self.orthant.cdf(up[bad], S[bad], ovus=True), float)
        return P


def reference(M, S, tau, Mref=2 ** 15, k=8):
    up = (tau - M)[None]
    o = np.argsort(up[0] / np.sqrt(np.diag(S)))
    reps = [ghk_ordered(up[:, o], S[None][:, o][:, :, o], qmc.Sobol(Q, scramble=True, seed=7400 + s).random(Mref // k))[0]
            for s in range(k)]
    return float(np.mean(reps)), float(np.std(reps, ddof=1) / np.sqrt(k))


# ---------------------------------------------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------------------------------------------
def start_batch(gp, seed, tau):
    rng = np.random.default_rng([741, seed])
    C = rng.uniform(0, 1, (5000, DIM))
    m, _, A = gp.post(C[:1])
    Kn = kern(gp.X, C)
    a = solve_triangular(gp.L, Kn, lower=True)
    mc = Kn.T @ gp.alpha
    sd = np.sqrt(np.maximum(1 - (a * a).sum(0), 1e-12))
    return C[np.argsort(-ndtr((mc - tau) / sd))[:Q]]


def optimize(ev, gp, Z0, tau):
    rows = [0]
    cache = {}

    def fg(v):
        key = v.tobytes()
        if key not in cache:
            M, S = gp.batch_rows(v.reshape(Q, DIM))
            P = ev(M, S, tau)
            rows[0] += len(P)
            cache.clear()
            cache[key] = (P[0], (P[1:] - P[0]) / FD_H)                     # minimize P(all <= tau) = 1 - qPI
        return cache[key]

    t0 = time.perf_counter()
    r = minimize(lambda v: fg(v)[0], Z0.ravel(), jac=lambda v: fg(v)[1], method="L-BFGS-B",
                 bounds=[(0, 1)] * (Q * DIM), options=dict(maxiter=MAXITER))
    return r.x.reshape(Q, DIM), time.perf_counter() - t0, rows[0], r, 1.0 - float(r.fun)


def arms():
    out = {f"engine {r}": (lambda r=r: EngineEval(r)) for r in ("high", "highest", "ovus")}
    for M in (256, 1024):
        out[f"GHK-{M} fixed"] = lambda M=M: GHKFixed(M)
    for N in (1024, 4096):
        out[f"draws {N} (BoTorch-style)"] = lambda N=N: DrawsBoTorch(N)
        out[f"draws {N}, temp 0.05"] = lambda N=N: DrawsBoTorch(N, temp=0.05)   # tuned: default 1e-3 has no gradient at low q-PI
    out["engine high > highest"] = lambda: [EngineEval("high"), EngineEval("highest")]     # warm start (T72)
    if (Path(__file__).parent.parent / "T38" / "private").exists():
        out["unreleased variant"] = lambda: Unreleased(0.5)
    return out


def calibrate(gp, seed):
    lo, hi = 0.0, 3.0
    for _ in range(25):
        delta = 0.5 * (lo + hi)
        tau = gp.best + delta
        Z0 = start_batch(gp, seed, tau)
        m, S, _ = gp.post(Z0)
        pi = 1 - reference(m, S, tau, Mref=2 ** 12, k=4)[0]
        lo, hi = (delta, hi) if pi > TARGET_START_PI else (lo, delta)
    return gp.best + delta, Z0, pi


def run(seeds=SEEDS, only=None):
    import pandas as pd
    from multivariate_probit import __version__
    OUT.mkdir(exist_ok=True)
    rows = []
    for s in range(seeds):
        gp = GP(s)
        tau, Z0, pi0 = calibrate(gp, s)
        print(f"seed {s}: best {gp.best:.3f}, tau {tau:.3f}, start q-PI {pi0:.3f}", flush=True)
        for name, make in arms().items():
            if only and name not in only:
                continue
            ev = make()
            if isinstance(ev, list):                                       # staged: each stage starts at the last
                Z, secs, nrows = Z0, 0.0, 0
                for e in ev:
                    Z, s_, n_, r, pi_claimed = optimize(e, gp, Z, tau)
                    secs, nrows = secs + s_, nrows + n_
            else:
                Z, secs, nrows, r, pi_claimed = optimize(ev, gp, Z0, tau)
            m, S, _ = gp.post(Z)
            Pall, se = reference(m, S, tau)
            rows.append(dict(seed=s, arm=name, secs=secs, rows=nrows, iters=r.nit, status=r.status,
                             pi_start=pi0, pi_claimed=pi_claimed, pi_ref=1 - Pall, pi_se=se,
                             x=" ".join(f"{v:.6f}" for v in Z.ravel())))
            print(f"  {name:26s} {secs:7.1f} s  iters {r.nit:3d}  claimed q-PI {pi_claimed:.4f}  true {1 - Pall:.4f}",
                  flush=True)
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    summary(pd.DataFrame(rows), __version__)


def summary(df, ver):
    best = df.groupby("seed", as_index=False)["pi_ref"].max().rename(columns={"pi_ref": "best"})
    df = df.merge(best, on="seed", how="left")
    df["gap"] = df.best - df.pi_ref
    df["overclaim"] = df.pi_claimed - df.pi_ref
    g = df.groupby("arm", sort=False).agg(secs=("secs", "median"), iters=("iters", "median"), pi_ref=("pi_ref", "mean"),
                                          gap=("gap", "mean"), overclaim=("overclaim", "mean"),
                                          overclaim_max=("overclaim", "max")).reset_index()
    lines = [f"# T74 results (multivariate-probit {ver}, {THREADS} threads, Q = {Q}, DIM = {DIM}, {N_OBS} tested)", "",
             "secs = optimizer wall time (median over seeds); true q-PI = reference chance at least one of the batch "
             "beats the bestseller by the margin (mean); gap = best true q-PI over arms (same seed) minus this arm's "
             "(mean); overclaim = the arm's own final q-PI minus the true one (mean, max).", "",
             "| arm | secs | iters | true q-PI | gap | overclaim mean | overclaim max |", "|---|---|---|---|---|---|---|"]
    for _, x in g.iterrows():
        lines.append(f"| {x.arm} | {x.secs:.1f} | {x.iters:.0f} | {x.pi_ref:.4f} | {x.gap:.4f} | {x.overclaim:+.4f} | "
                     f"{x.overclaim_max:+.4f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    if cmd == "check":
        for s in range(2):
            gp = GP(s)
            t = time.perf_counter()
            tau, Z0, pi0 = calibrate(gp, s)
            m, S, _ = gp.post(Z0)
            R = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
            off = R[np.triu_indices(Q, 1)]
            print(f"seed {s}: tau {tau:.3f} (best {gp.best:.3f}), start q-PI {pi0:.3f}, start corr median "
                  f"{np.median(off):.2f} max {off.max():.2f}, {time.perf_counter() - t:.0f} s")
            M, SS = gp.batch_rows(Z0)                                      # row-update check vs direct
            v = Z0.copy()
            v[3, 2] += FD_H
            m2, S2, _ = gp.post(v)
            i = 1 + 3 * DIM + 2
            print(f"   row-update check: |dm| {np.abs(M[i] - m2).max():.1e}, |dS| {np.abs(SS[i] - S2).max():.1e}")
    elif cmd == "tiny":
        MAXITER = 10
        run(seeds=1, only=("engine high", "GHK-256 fixed", "draws 1024 (BoTorch-style)", "engine high > highest"))
    elif cmd == "run":
        run()
