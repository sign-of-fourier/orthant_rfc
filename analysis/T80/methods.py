"""T80 estimators of P(A w <= b), w ~ N(0, Sigma), A n x m (n >> m = 23).

All work in z-space: w = C z, z ~ N(0, I_m), constraint rows a_i = (A C)_i.
  genz     Genz-Bretz separation of variables for a rank-deficient constraint set (reference), randomized Sobol
  crn      shared plain-MC draws z (common random numbers): one draw set reused for every row / contingency
  srd      spherical-radial: line through 0 along direction v, feasible t-interval [lo, hi], P = E_v[G(hi)-G(lo)],
           G = CDF of the signed chi_m radius; directions random or Sobol->Gaussian->normalized (antipodes implicit)
  engine   multivariate_probit.orthant.cdf(b, A Sigma A^T) through its public interface
Each returns (P, se) for a single joint event, or arrays for grouped (per-contingency) events via `groups`.
"""
import time

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import chi2, qmc


def zspace(A, Sigma):
    C = np.linalg.cholesky(Sigma)
    return A @ C


def _levels(Az, b, tol=1e-10):
    """Genz-Bretz ordering for singular problems: rows sorted tightest-first (standardized limit), greedy
    Gram-Schmidt picks pivot rows; Q rotates z so row i depends on z'_1..z'_{lev_i} only."""
    sd = np.linalg.norm(Az, axis=1)
    order = np.argsort(b / sd)
    m = Az.shape[1]
    Q = []
    for i in order:
        r = Az[i] - sum((Az[i] @ q) * q for q in Q) if Q else Az[i].copy()
        if np.linalg.norm(r) > 1e-8 * sd[i]:
            Q.append(r / np.linalg.norm(r))
            if len(Q) == m:
                break
    Q = np.array(Q).T  # m x r
    L = Az @ Q  # n x r, lower-trapezoidal in level structure
    absL = np.abs(L) > tol * sd[:, None]
    lev = np.array([np.nonzero(row)[0].max() for row in absL])
    return L, lev


def genz(Az, b, n=2**14, reps=10, seed=0, groups=None):
    L, lev = _levels(Az, b)
    r = L.shape[1]
    gid = np.zeros(len(b), int) if groups is None else groups
    ng = gid.max() + 1
    est = np.zeros((reps, ng))
    for rep in range(reps):
        u = qmc.Sobol(r, scramble=True, seed=seed + rep).random(n)
        # one pass per group (a group's event uses only its rows; levels stay valid on any row subset)
        for gi in range(ng):
            rows = gid == gi
            Lg, bg, lg = L[rows], b[rows], lev[rows]
            z = np.zeros((n, r))
            w = np.ones(n)
            for j in range(r):
                sel = lg == j
                lo = np.full(n, -np.inf)
                hi = np.full(n, np.inf)
                if sel.any():
                    c = Lg[sel, j]
                    rhs = bg[sel][None, :] - z[:, :j] @ Lg[sel, :j].T  # n x k
                    t = rhs / c[None, :]
                    pos = c > 0
                    if pos.any():
                        hi = t[:, pos].min(1)
                    if (~pos).any():
                        lo = t[:, ~pos].max(1)
                pl, ph = ndtr(lo), ndtr(hi)
                d = np.maximum(ph - pl, 0.0)
                w *= d
                z[:, j] = ndtri(np.clip(pl + u[:, j] * d, 1e-300, 1 - 1e-16))
            est[rep, gi] = w.mean()
    P, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(reps)
    return (P[0], se[0]) if groups is None else (P, se)


def crn(Az, b, K=100_000, seed=0, groups=None, Z=None, chunk=20_000):
    m = Az.shape[1]
    rng = np.random.default_rng(seed)
    gid = np.zeros(len(b), int) if groups is None else groups
    ng = gid.max() + 1
    ok = np.zeros(ng)
    for s in range(0, K, chunk):
        z = rng.standard_normal((min(chunk, K - s), m)) if Z is None else Z[s:s + chunk]
        viol = (z @ Az.T) > b  # draws x rows
        # a draw passes group g if no row of g is violated
        vg = np.zeros((viol.shape[0], ng), bool)
        for gi in range(ng):
            vg[:, gi] = viol[:, gid == gi].any(1)
        ok += (~vg).sum(0)
    P = ok / K
    se = np.sqrt(P * (1 - P) / K)
    return (P[0], se[0]) if groups is None else (P, se)


def _signed_chi_cdf(t, m):
    return 0.5 + 0.5 * np.sign(t) * chi2.cdf(t * t, m)


def srd(Az, b, K=4096, qmc_dirs=False, reps=10, seed=0, groups=None):
    m = Az.shape[1]
    gid = np.zeros(len(b), int) if groups is None else groups
    ng = gid.max() + 1
    est = np.zeros((reps, ng))
    for rep in range(reps):
        if qmc_dirs:
            u = qmc.Sobol(m, scramble=True, seed=seed + rep).random(K)
            v = ndtri(np.clip(u, 1e-16, 1 - 1e-16))
        else:
            v = np.random.default_rng(seed + rep).standard_normal((K, m))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        s = v @ Az.T  # K x n : row i along direction v is s t <= b
        with np.errstate(divide="ignore", invalid="ignore"):
            t = b[None, :] / s
        for gi in range(ng):
            rows = gid == gi
            sg, tg = s[:, rows], t[:, rows]
            hi = np.where(sg > 0, tg, np.inf).min(1)
            lo = np.where(sg < 0, tg, -np.inf).max(1)
            bad = ((sg == 0) & (b[rows][None, :] < 0)).any(1)
            p = np.where((lo < hi) & ~bad, _signed_chi_cdf(hi, m) - _signed_chi_cdf(lo, m), 0.0)
            est[rep, gi] = p.mean()
    P, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(reps)
    return (P[0], se[0]) if groups is None else (P, se)


def engine(Az, b, resolution="high", groups=None):
    from multivariate_probit import orthant
    if groups is None:
        cov = Az @ Az.T
        return float(orthant.cdf(b, cov, resolution=resolution)), np.nan
    out = []
    for gi in range(groups.max() + 1):
        rows = groups == gi
        out.append(float(orthant.cdf(b[rows], Az[rows] @ Az[rows].T, resolution=resolution)))
    return np.array(out), np.full(len(out), np.nan)


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0
