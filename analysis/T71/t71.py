"""T71 (stylized): product-line positioning under a joint "every product stays listed" chance constraint.

A brand places d products (SKUs) at points x_i in a 2-D attribute space (the conjoint preference map).
  mean contribution  mu_i(x) = a(x_i) / (1 + sum_{j != i} exp(-|x_i - x_j|^2 / (2 lc^2)))   (cannibalization)
  demand shocks      e ~ N(0, Sigma(x)),  Sigma_ij = s2 (rho0 + (1 - rho0) exp(-|x_i - x_j|^2 / (2 l^2))) + tau2 [i=j]
  maximize  sum_i mu_i(x)   s.t.   P(mu_i(x) + e_i >= t for all i) >= 1 - ALPHA
The constraint is one d-dim orthant whose covariance moves with the design, so each optimizer step is a new Sigma.
SLSQP with a forward-difference constraint gradient (2d + 1 orthants, one batched call); the same optimizer, start and
settings for every arm. Each final design is scored by a GHK reference (2^15, 8 scramblings).

Arms: engine resolutions; GHK with fixed Sobol points and a fixed variable order (deterministic, smooth: the
common-random-numbers QMC incumbent); plain MC with fixed draws (indicator, sample average approximation).

    python t71.py tiny     # wiring check
    python t71.py run      # -> out/results.csv, out/summary.md
"""
import os
import sys

THREADS = "2"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = THREADS

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

OUT = Path(__file__).parent / "out"
DS = (16, 32, 48)                  # d = 8: the constraint does not bind at the optimum
SEEDS = 3
ALPHA = 0.10
S2, TAU2, RHO0, ELL, LC = 0.2, 0.05, 0.2, 0.25, 0.12      # max corr = S2 / (S2 + TAU2) = 0.8
FD_H = 1e-4
MAXITER = 200
IDEALS = np.array([[0.25, 0.30], [0.70, 0.65], [0.40, 0.80]])   # segment ideal points
WEIGHTS = np.array([3.0, 2.5, 2.0])


def attract(x):
    d2 = ((x[:, None, :] - IDEALS[None]) ** 2).sum(-1)
    return 1.0 + (WEIGHTS * np.exp(-d2 / (2 * 0.2 ** 2))).sum(-1)


def model(x):
    """x (..., d, 2) -> mu (..., d), Sigma (..., d, d)."""
    d2 = ((x[..., :, None, :] - x[..., None, :, :]) ** 2).sum(-1)
    d = x.shape[-2]
    crowd = np.exp(-d2 / (2 * LC ** 2)).sum(-1) - 1.0
    a = attract(x.reshape(-1, 2)).reshape(x.shape[:-1])
    mu = a / (1.0 + crowd)
    Sig = S2 * (RHO0 + (1 - RHO0) * np.exp(-d2 / (2 * ELL ** 2))) + TAU2 * np.eye(d)
    return mu, Sig


T_OF_D = {8: 1.6, 16: 0.7, 32: -0.3, 48: -0.7}   # unconstrained optimum has P(all) ~ 0.4-0.6


def objective_value(x, mu):
    """Total expected contribution (T72 swaps this and `model` for the conjoint version)."""
    return mu.sum()


def threshold(d):
    """Listing hurdle (contribution units), set per d so the constraint binds at the optimum and a P >= 0.9 design exists (max P ~0.95-0.99 by direct maximization)."""
    return T_OF_D[d]


# ---------------------------------------------------------------------------------------------------------------
# Evaluators: P(e <= mu - t), e ~ N(0, Sigma), batched over rows
# ---------------------------------------------------------------------------------------------------------------
class GHKFixed:
    """GHK with fixed scrambled Sobol points and a fixed variable order: a smooth deterministic function."""
    def __init__(self, d, M, seed=0):
        self.U = qmc.Sobol(d, scramble=True, seed=seed).random(M)
        self.order = None

    def __call__(self, up, cov):
        if self.order is None:
            self.order = np.argsort(up[0] / np.sqrt(np.diag(cov[0])))
        o = self.order
        return ghk_ordered(up[:, o], cov[:, o][:, :, o], self.U)


def ghk_ordered(a, S, U, row_chunk=32, draw_chunk=1024):
    n, d = a.shape
    L = np.linalg.cholesky(S)
    M = len(U)
    out = np.empty(n)
    for r0 in range(0, n, row_chunk):
        Lc, ac = L[r0:r0 + row_chunk], a[r0:r0 + row_chunk]
        tot = np.zeros(Lc.shape[0])
        for m0 in range(0, M, draw_chunk):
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
        out[r0:r0 + row_chunk] = tot / M
    return out


def reference(up, cov, M=2 ** 15, k=8):
    reps = []
    for s in range(k):
        U = qmc.Sobol(up.shape[1], scramble=True, seed=7100 + s).random(M // k)
        o = np.argsort(up[0] / np.sqrt(np.diag(cov[0])))
        reps.append(ghk_ordered(up[:, o], cov[:, o][:, :, o], U))
    reps = np.array(reps)
    return reps.mean(0), reps.std(0, ddof=1) / np.sqrt(k)


class MCFixed:
    """Plain Monte Carlo with fixed standard-normal draws, reparameterized through each Sigma's Cholesky."""
    def __init__(self, d, N, seed=0):
        self.Z = np.random.default_rng(seed).standard_normal((N, d))

    def __call__(self, up, cov):
        L = np.linalg.cholesky(cov)
        out = np.empty(len(up))
        for i in range(len(up)):
            e = self.Z @ L[i].T
            out[i] = (e <= up[i]).all(1).mean()
        return out


def engine_arm(res):
    from multivariate_probit import orthant
    return lambda up, cov: np.asarray(orthant.cdf(up, cov, resolution=res), float)


class PlackettGrad:
    """Derivative first, then approximate (Plackett 1954): for F = P(X <= u), X ~ N(0, S),
        dF/du_i  = f_i(u_i) P(X_-i <= u_-i | X_i = u_i)
        dF/dS_ij = f_ij(u_i, u_j) P(X_-ij <= u_-ij | X_i = u_i, X_j = u_j)   (i != j, S_ij = S_ji one parameter)
    every conditional orthant by the engine, all in one batched call (1 + d + d(d-1)/2 rows). The diagonal of S
    does not move with the design here, so no diagonal terms are needed."""
    def __init__(self, res="high"):
        from multivariate_probit import orthant
        self.cdf = lambda up, cov: np.asarray(orthant.cdf(up, cov, resolution=res), float)

    def value_grad(self, u, S, dU, dS):
        d = len(u)
        idx = np.arange(d)
        # singles: condition on X_i = u_i
        oth1 = np.array([np.delete(idx, i) for i in idx])                      # (d, d-1)
        s_ii = S[idx, idx]
        c1 = S[oth1, idx[:, None]]                                             # (d, d-1) cov(X_-i, X_i)
        up1 = u[oth1] - c1 * (u / s_ii)[:, None]
        cov1 = S[oth1[:, :, None], oth1[:, None, :]] - c1[:, :, None] * c1[:, None, :] / s_ii[:, None, None]
        f1 = np.exp(-0.5 * u ** 2 / s_ii) / np.sqrt(2 * np.pi * s_ii)
        # pairs: condition on X_i = u_i, X_j = u_j
        I, J = np.triu_indices(d, 1)
        keep = np.ones((len(I), d), bool)
        keep[np.arange(len(I)), I] = False
        keep[np.arange(len(I)), J] = False
        oth2 = np.broadcast_to(idx, (len(I), d))[keep].reshape(len(I), d - 2)
        B = np.stack([np.stack([S[I, I], S[I, J]], -1), np.stack([S[J, I], S[J, J]], -1)], -2)   # (p, 2, 2)
        Binv = np.linalg.inv(B)
        uij = np.stack([u[I], u[J]], -1)                                       # (p, 2)
        C = np.stack([S[oth2, I[:, None]], S[oth2, J[:, None]]], -1)           # (p, d-2, 2)
        CB = C @ Binv
        up2 = u[oth2] - (CB @ uij[:, :, None])[..., 0]
        cov2 = S[oth2[:, :, None], oth2[:, None, :]] - CB @ C.transpose(0, 2, 1)
        q = np.einsum("pa,pab,pb->p", uij, Binv, uij)
        f2 = np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(B)))
        # one batched engine call per dimension
        F = self.cdf(u[None], S[None])[0]
        g_u = f1 * self.cdf(up1, cov1)
        g_s = f2 * self.cdf(up2, cov2)
        grad = g_u @ dU + g_s @ dS[I, J]                                       # chain rule to the design
        return F, grad, 1 + d + len(I)


# ---------------------------------------------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------------------------------------------
def optimize(evalP, d, x0, t):
    n_calls = [0, 0]                                      # batched calls, orthant rows
    cache = {}

    def objective(v):
        x = v.reshape(d, 2)
        mu, _ = model(x)
        return -objective_value(x, mu)

    def cons_all(v):
        key = v.tobytes()
        if key not in cache:
            V = np.vstack([v, v + FD_H * np.eye(len(v))])     # base + forward steps
            mu, Sig = model(V.reshape(-1, d, 2))
            if hasattr(evalP, "value_grad"):                 # Plackett: model Jacobians by FD, no orthants there
                dU = ((mu[1:] - mu[0]) / FD_H).T                # (d, 2d)
                dS = ((Sig[1:] - Sig[0]) / FD_H).transpose(1, 2, 0)   # (d, d, 2d)
                P0, g, nrows = evalP.value_grad(mu[0] - t, Sig[0], dU, dS)
                n_calls[0] += 1
                n_calls[1] += nrows
                cache.clear()
                cache[key] = (P0, g)
                return cache[key]
            P = evalP(mu - t, Sig)
            n_calls[0] += 1
            n_calls[1] += len(V)
            cache.clear()
            cache[key] = (P[0], (P[1:] - P[0]) / FD_H)
        return cache[key]

    cons = {"type": "ineq", "fun": lambda v: cons_all(v)[0] - (1 - ALPHA), "jac": lambda v: cons_all(v)[1]}
    t0 = time.perf_counter()
    r = minimize(objective, x0.ravel(), method="SLSQP", constraints=[cons], bounds=[(0, 1)] * (2 * d),
                 options=dict(maxiter=MAXITER, ftol=1e-6))
    secs = time.perf_counter() - t0
    return r.x.reshape(d, 2), secs, n_calls, r


def arms(d):
    out = {f"engine {r}": (lambda r=r: engine_arm(r)) for r in ("low", "high", "highest", "smooth", "ovus")}
    for M in (256, 1024):
        out[f"GHK-{M} fixed"] = lambda M=M: GHKFixed(d, M, seed=1)
    out["engine high, Plackett grad"] = lambda: PlackettGrad("high")
    if d <= 32:                                            # fails at d = 16 already (indicator FD), slow
        out["MC 10,000 fixed"] = lambda: MCFixed(d, 10_000, seed=1)
    return out


def run(ds=DS, seeds=SEEDS, only=None):
    import pandas as pd
    from multivariate_probit import __version__, orthant
    if orthant.tier == "free":
        sys.exit("no engine key")
    OUT.mkdir(exist_ok=True)
    rows = []
    for d in ds:
        t = threshold(d)
        for s in range(seeds):
            x0 = np.random.default_rng([71, d, s]).uniform(0.05, 0.95, (d, 2))
            for name, make in arms(d).items():
                if only and name not in only:
                    continue
                x, secs, (calls, nrows), r = optimize(make(), d, x0, t)
                mu, Sig = model(x)
                obj = float(objective_value(x, mu))
                Pref, se = reference((mu - t)[None], Sig[None])
                rows.append(dict(d=d, seed=s, arm=name, secs=secs, calls=calls, rows=nrows, iters=r.nit,
                                 status=r.status, obj=obj, P_ref=float(Pref[0]), P_se=float(se[0]),
                                 feasible=int(Pref[0] >= 1 - ALPHA - 2 * se[0]),
                                 x=" ".join(f"{v:.6f}" for v in x.ravel())))
                print(f"d={d} s={s} {name:18s} {secs:7.1f} s  obj {obj:8.3f}  P_ref {Pref[0]:.4f}  "
                      f"iters {r.nit} status {r.status}", flush=True)
                pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    summary(pd.DataFrame(rows), __version__)


def summary(df, ver):
    best = df[df.feasible == 1].groupby(["d", "seed"], as_index=False)["obj"].max().rename(columns={"obj": "best"})
    df = df.merge(best, on=["d", "seed"], how="left")
    df["gap"] = df.best - df.obj
    g = df.groupby(["d", "arm"], sort=False).agg(secs=("secs", "median"), rows=("rows", "median"),
                                                  gap=("gap", "mean"), P_ref=("P_ref", "mean"),
                                                  P_min=("P_ref", "min"), feasible=("feasible", "mean"),
                                                  iters=("iters", "median")).reset_index()
    lines = [f"# T71 results (multivariate-probit {ver}, {THREADS} threads, target P >= {1 - ALPHA:.2f})", "",
             "secs = optimizer wall time (median over starts); rows = orthants evaluated; gap = best feasible "
             "objective over arms (same start) minus this arm's (mean; negative = above the best feasible, i.e. "
             "infeasible); P_ref = reference P(all listed) of the final design (mean, min); feasible = share with "
             "P_ref >= target - 2 SE.", "",
             "| d | arm | secs | rows | iters | gap | P_ref mean | P_ref min | feasible |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, x in g.iterrows():
        lines.append(f"| {x.d} | {x.arm} | {x.secs:.1f} | {x.rows:.0f} | {x.iters:.0f} | {x.gap:.3f} | "
                     f"{x.P_ref:.4f} | {x.P_min:.4f} | {x.feasible:.2f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    if cmd == "tiny":
        MAXITER = 15
        run(ds=(8,), seeds=1, only=("engine high", "GHK-1024 fixed", "MC 10,000 fixed"))
    elif cmd == "run":
        run()
