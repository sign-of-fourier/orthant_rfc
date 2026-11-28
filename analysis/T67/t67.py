"""T67: fit a multinomial probit by solving (analytic engine score) = 0, vs the GHK MLE, as the problem grows.

Score per observation from the Plackett identity, with the engine on the conditional sub-problems:
    dP/du_i  = phi(u_i) * P_{d-1}(rest | x_i = u_i)
    dP/dS_ij = phi_2(u_i, u_j) * P_{d-2}(rest | x_i = u_i, x_j = u_j)
    dP/dS_ii from scale invariance;  score = dP / P, chain rule to theta = (b, free Cholesky entries).
Both fits are BHHH from the same perturbed start. GHK: torch, randomized QMC, autograd per-observation scores.
Reference: GHK at M_ref polished from the GHK fit; SEs from its outer-product information.

    python t67.py smoke                 # tiny local check (J = 4, N = 200)
    modal run t67.py                    # the grid on Modal CPU, results in out/
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    import modal
except ImportError:
    modal = None

P = 3
ENGINE = dict(order=2, dup_corr=0.0, smooth=True)
HERE = Path(__file__).parent


# ---------------------------------------------------------------- model
class Model:
    """Error covariance on alternatives 2..J: S = R o s s'. R = I + sum_k c_k mask_k (each off-diagonal entry
    belongs to one correlation parameter c_k), s_1 = 1. theta = (b, c_1..c_K[, log s_2..s_d]).
    blocks=None: one common rho plus the (0, 1) pair, free scales (the stylized grid). blocks = list of nest
    sizes: one within-correlation per nest plus one cross-nest correlation, scales fixed at 1 (lumpy)."""

    def __init__(self, J, blocks=None):
        self.J, self.d = J, J - 1
        d = self.d
        if blocks is None:
            off = ~np.eye(d, dtype=bool); off[0, 1] = off[1, 0] = False
            e01 = np.zeros((d, d), dtype=bool); e01[0, 1] = e01[1, 0] = True
            self.masks, self.free_scales = [off, e01], True
        else:
            assert sum(blocks) == d
            lab = np.repeat(np.arange(len(blocks)), blocks)
            same = lab[:, None] == lab[None, :]
            offd = ~np.eye(d, dtype=bool)
            self.masks = [offd & same & (lab[:, None] == g) for g in range(len(blocks))] + [offd & ~same]
            self.free_scales = False
        self.masks = np.array(self.masks, dtype=float)
        self.K = len(self.masks)
        self.p = P + self.K + (d - 1 if self.free_scales else 0)

    def S_of(self, theta):
        R = np.eye(self.d) + np.tensordot(theta[P:P + self.K], self.masks, 1)
        sc = np.r_[1.0, np.exp(theta[P + self.K:])] if self.free_scales else np.ones(self.d)
        return R * np.outer(sc, sc), sc

    def dS(self, theta):
        """(p - P, d, d): derivative of S with respect to c_k (and log s_k)."""
        S, sc = self.S_of(theta)
        ss = np.outer(sc, sc)
        out = [mk * ss for mk in self.masks]
        if self.free_scales:
            for k in range(1, self.d):
                e = np.zeros(self.d); e[k] = 1.0
                out.append(S * (e[:, None] + e[None, :]))
        return np.array(out)

    def pack(self, b, c, sc=None):
        return np.r_[b, c, np.log(sc[1:] / sc[0])] if self.free_scales else np.r_[b, c]

    def Mrows(self, y):
        J, d = self.J, self.d
        M = np.zeros((len(y), d, J))
        for c in range(J):
            idx = np.where(y == c)[0]
            others = [j for j in range(J) if j != c]
            Mc = np.zeros((d, J)); Mc[np.arange(d), others] = 1.0; Mc[:, c] -= 1.0
            M[idx] = Mc
        return M

    def problems(self, theta, X, Mr):
        Om = np.zeros((self.J, self.J)); Om[1:, 1:] = self.S_of(theta)[0]
        V = X @ theta[:P]
        up = -np.einsum("ndj,nj->nd", Mr, V)          # upper limits: V_c - V_j
        cov = Mr @ Om @ Mr.transpose(0, 2, 1)
        return up, cov


def simulate(m, N, r12, seed, corr=None):
    """corr=None: the stylized design (0.4 common, r12 on the (0, 1) pair, scales 1 to 1.4); else the block
    correlations c_k for m's masks, scales 1."""
    rng = np.random.default_rng(seed)
    b = np.array([1.0, -0.5, 0.5])
    if corr is None:
        sc = np.linspace(1.0, 1.4, m.d)
        th = m.pack(b, [0.4, r12], sc)
    else:
        th = m.pack(b, corr)
    S = m.S_of(th)[0]
    X = rng.standard_normal((N, m.J, P))
    e = np.zeros((N, m.J)); e[:, 1:] = rng.multivariate_normal(np.zeros(m.d), S, size=N)
    y = (X @ b + e).argmax(1)
    return X, y, th


# ---------------------------------------------------------------- analytic engine score
def _eng(u, S):
    import orthant
    if u.shape[1] == 0:
        return np.ones(len(u))
    if u.shape[1] == 1:
        from scipy.special import ndtr
        return ndtr(u[:, 0] / np.sqrt(S[:, 0, 0]))
    return orthant.cdf(u, S, **ENGINE)


def orthant_grad(args):
    """(u, S) -> P, g = dP/du (n,d), G = dP/dS symmetric (n,d,d)."""
    u, S = args
    n, d = u.shape
    with np.errstate(all="ignore"):
        p = _eng(u, S)
        g = np.empty((n, d)); G = np.zeros((n, d, d))
        for i in range(d):
            o = [k for k in range(d) if k != i]
            sii = S[:, i, i]
            bb = S[:, o, i] / sii[:, None]
            uc = u[:, o] - bb * u[:, i, None]
            Sc = S[:, o][:, :, o] - S[:, o, i][:, :, None] * S[:, i, o][:, None, :] / sii[:, None, None]
            g[:, i] = np.exp(-0.5 * u[:, i] ** 2 / sii) / np.sqrt(2 * np.pi * sii) * _eng(uc, Sc)
        for i in range(d):
            for j in range(i + 1, d):
                ij = [i, j]; o = [k for k in range(d) if k not in ij]
                B = S[:, ij][:, :, ij]; Bi = np.linalg.inv(B)
                uij = u[:, ij]
                q = np.einsum("ni,nij,nj->n", uij, Bi, uij)
                dens = np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(B)))
                if o:
                    A = S[:, o][:, :, ij] @ Bi
                    uc = u[:, o] - np.einsum("nkl,nl->nk", A, uij)
                    Sc = S[:, o][:, :, o] - A @ S[:, ij][:, :, o]
                    dens = dens * _eng(uc, Sc)
                G[:, i, j] = G[:, j, i] = 0.5 * dens
        for i in range(d):
            off = sum(G[:, i, j] * S[:, i, j] for j in range(d) if j != i)
            G[:, i, i] = -(u[:, i] * g[:, i] + 2 * off) / (2 * S[:, i, i])
    return p, g, G


def analytic_scores(m, theta, X, Mr, pool=None, chunks=1):
    up, cov = m.problems(theta, X, Mr)
    parts = np.array_split(np.arange(len(up)), chunks)
    res = (pool.map if pool else map)(orthant_grad, [(up[ix], cov[ix]) for ix in parts])
    p, g, G = (np.concatenate(z) for z in zip(*res))
    out = np.empty((len(up), m.p))
    out[:, :P] = -np.einsum("nk,nkj,njp->np", g, Mr, X)              # du/db = -M X
    A = np.einsum("nkj,nkl,nlm->njm", Mr, G, Mr)[:, 1:, 1:]          # dP/dOm[1:,1:]
    out[:, P:] = np.einsum("nij,kij->nk", A, m.dS(theta))
    return out / p[:, None]


# ---------------------------------------------------------------- GHK (torch, autograd)
class GHK:
    def __init__(self, m, X, Mr, M, seed=7, chunk=250):
        import torch
        self.t, self.m, self.chunk = torch, m, chunk
        self.X = torch.as_tensor(X); self.Mr = torch.as_tensor(Mr)
        self.base = torch.quasirandom.SobolEngine(m.d, scramble=True, seed=seed).draw(M, dtype=torch.float64)
        g = torch.Generator().manual_seed(seed + 1)
        self.shift = torch.rand((len(X), m.d), generator=g, dtype=torch.float64)
        self.masks = torch.as_tensor(m.masks, dtype=torch.float64)
        self.eye = torch.eye(m.d, dtype=torch.float64)

    def _ll(self, th, r):
        t, m = self.t, self.m
        n = len(r)
        R = self.eye + t.einsum("nk,kij->nij", th[:, P:P + m.K], self.masks)
        Om = t.zeros((n, m.J, m.J), dtype=t.float64)
        if m.free_scales:
            sc = t.cat([t.ones((n, 1), dtype=t.float64), t.exp(th[:, P + m.K:])], 1)
            Om[:, 1:, 1:] = R * sc[:, :, None] * sc[:, None, :]
        else:
            Om[:, 1:, 1:] = R
        Mr = self.Mr[r]
        V = t.einsum("njp,np->nj", self.X[r], th[:, :P])
        up = -t.einsum("ndj,nj->nd", Mr, V)
        cov = Mr @ Om @ Mr.transpose(1, 2)
        C = t.linalg.cholesky(cov)
        w = t.remainder(self.base[None] + self.shift[r][:, None, :], 1.0)          # (n, M, d)
        z = []
        lp = t.zeros(w.shape[:2], dtype=t.float64)
        for i in range(m.d):
            mu = sum(z[k] * C[:, i, k, None] for k in range(i)) if i else 0.0
            lim = (up[:, i, None] - mu) / C[:, i, i, None]
            pi = t.special.ndtr(lim).clamp_min(1e-300)
            lp = lp + t.log(pi)
            if i < m.d - 1:
                z.append(t.special.ndtri((w[:, :, i] * pi).clamp(1e-300, 1 - 1e-16)))
        return t.logsumexp(lp, 1) - math.log(w.shape[1])

    def scores(self, theta, with_ll=False):
        t = self.t
        out, lls = [], 0.0
        for a in range(0, len(self.X), self.chunk):
            r = t.arange(a, min(a + self.chunk, len(self.X)))
            th = t.as_tensor(theta).repeat(len(r), 1).requires_grad_(True)
            ll = self._ll(th, r)
            out.append(t.autograd.grad(ll.sum(), th)[0].numpy())
            lls += float(ll.sum())
        G = np.concatenate(out)
        return (lls, G) if with_ll else G

    def lbfgs(self, th0, gtol=1e-5):
        """MLE on the GHK log-likelihood (autograd gradient), L-BFGS-B."""
        from scipy.optimize import minimize
        t0 = time.time(); n = [0]

        def fg(th):
            n[0] += 1
            try:
                ll, G = self.scores(th, with_ll=True)
            except RuntimeError:
                return 1e12, np.zeros_like(th)
            if not np.isfinite(ll):
                return 1e12, np.zeros_like(th)
            return -ll, -G.sum(0)
        r = minimize(fg, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=1000, gtol=gtol, ftol=1e-13))
        return r.x, r.nit, n[0], time.time() - t0, ("converged" if r.success else str(r.message))


# ---------------------------------------------------------------- BHHH
def bhhh(fn, th, iters=60, tol=1e-3):
    """BHHH with Levenberg-Marquardt damping: step = (G'G + mu diag(G'G))^-1 s. A step is accepted when the
    decrement s'(G'G)^-1 s (about twice the log-likelihood gain left) falls; mu shrinks on acceptance and grows
    on rejection or an invalid point. Needs no likelihood value, so the analytic and GHK fits are treated alike.
    Stops when the decrement is below tol nats."""
    def safe(x):
        try:
            G = fn(x)
            return G if np.isfinite(G).all() else None
        except (ValueError, np.linalg.LinAlgError, RuntimeError):
            return None

    def decrement(G):
        A, s = G.T @ G, G.sum(0)
        return float(s @ np.linalg.solve(A, s)), A, s

    t0 = time.time(); evals = 1
    G = safe(th)
    if G is None:
        return th, 0, evals, time.time() - t0, "invalid start"
    dec, A, s = decrement(G)
    mu = 1e-3
    for it in range(iters):
        if dec < tol:
            return th, it, evals, time.time() - t0, "converged"
        for _ in range(12):
            step = np.linalg.solve(A + mu * np.diag(np.diag(A)), s)
            G2 = safe(th + step); evals += 1
            if G2 is not None:
                dec2, A2, s2 = decrement(G2)
                if dec2 < dec:
                    break
            mu *= 4
        else:
            return th, it, evals, time.time() - t0, "stuck"
        th, G, dec, A, s = th + step, G2, dec2, A2, s2
        mu = max(mu / 4, 1e-6)
        print(f"    it {it}: decrement {dec:.1e}, mu {mu:.0e}, max|step| {np.abs(step).max():.1e}  "
              f"({time.time() - t0:.0f} s)", flush=True)
    return th, iters, evals, time.time() - t0, "converged" if dec < tol else "max iters"


# ---------------------------------------------------------------- one case
def run(J, r12, N, seed=1, M_fit=1024, M_ref=4096, procs=1, blocks=None, corr=None):
    import torch
    torch.set_num_threads(procs)
    m = Model(J, blocks)
    X, y, th_true = simulate(m, N, r12, seed, corr)
    Mr = m.Mrows(y)
    th0 = th_true + 0.1 * np.random.default_rng(seed + 100).standard_normal(m.p)
    out = dict(J=J, d=m.d, r12=r12, blocks=blocks, corr=corr, N=N, params=m.p, seed=seed, M_fit=M_fit, M_ref=M_ref, procs=procs,
               shares=(np.bincount(y, minlength=J) / N).round(3).tolist())
    print(f"J={J} r12={r12} blocks={blocks} corr={corr} N={N} params={m.p}", flush=True)

    pool = None
    if procs > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(procs)
    fa = lambda th: analytic_scores(m, th, X, Mr, pool, procs)
    t = time.time(); fa(th0); out["analytic_eval_s"] = time.time() - t
    g_fit = GHK(m, X, Mr, M_fit)
    t = time.time(); g_fit.scores(th0); out["ghk_eval_s"] = time.time() - t
    print("  GHK fit (L-BFGS)", flush=True)
    th_g, it, ev, sec, st = g_fit.lbfgs(th0.copy())
    out["ghk"] = dict(status=st, iters=it, evals=ev, seconds=sec)

    print("  GHK reference (L-BFGS)", flush=True)
    g_ref = GHK(m, X, Mr, M_ref, seed=11)
    th_r, it, ev, sec, st = g_ref.lbfgs(th_g.copy())
    out["ref"] = dict(status=st, iters=it, evals=ev, seconds=sec)
    Gr = g_ref.scores(th_r)
    Ir = Gr.T @ Gr
    se = np.sqrt(np.diag(np.linalg.inv(Ir)))
    out["ref_mean_score_max"] = float(np.abs(Gr.mean(0)).max())

    # analytic: one-step distance of its root from the reference, then its actual root by damped BHHH from there
    Ga = fa(th_r)
    d1 = np.linalg.solve(Ga.T @ Ga, Ga.sum(0))
    out["analytic_onestep_se"] = dict(max=float(np.abs(d1 / se).max()), mean=float(np.abs(d1 / se).mean()))
    print("  analytic root from the reference", flush=True)
    th_a, it, ev, sec, st = bhhh(fa, th_r.copy(), tol=1e-6)
    out["analytic"] = dict(status=st, iters=it, evals=ev, seconds=sec)
    print("  analytic fit from the start (timing)", flush=True)
    th_a0, it, ev, sec, st = bhhh(fa, th0.copy())
    out["analytic_from_start"] = dict(status=st, iters=it, evals=ev, seconds=sec)
    if pool:
        pool.close()
    for nm, th in (("analytic", th_a), ("analytic_from_start", th_a0), ("ghk", th_g), ("start", th0), ("truth", th_true)):
        z = np.abs((th - th_r) / se)
        out[f"{nm}_vs_ref_se"] = dict(max=float(z.max()), mean=float(z.mean()))
    print(json.dumps({k: out[k] for k in out if k.endswith("_se") or k in ("analytic", "analytic_from_start", "ghk", "ref")}), flush=True)
    return out


# ---------------------------------------------------------------- Modal
GRID = [(5, 0.5, 1000), (8, 0.5, 1000), (12, 0.5, 2000), (20, 0.5, 2000), (12, 0.7, 2000)]

if modal is not None:
    app = modal.App("t67-analytic-score")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1")
             .add_local_file("/home/ubuntu/projects/boaz/modal/orthant.py", "/root/orthant.py"))

    @app.function(image=image, cpu=8, memory=16384, timeout=4 * 3600)
    def case(J, r12, N):
        import sys as _s
        _s.path.insert(0, "/root")
        return run(J, r12, N, procs=8)

    @app.local_entrypoint()
    def main(only: str = ""):
        grid = [GRID[int(i)] for i in only.split(",")] if only else GRID
        (HERE / "out").mkdir(exist_ok=True)
        for res in case.starmap(grid, return_exceptions=True):
            if isinstance(res, Exception):
                print("FAILED:", res)
                continue
            f = HERE / "out" / f"J{res['J']}_r{res['r12']}.json"
            f.write_text(json.dumps(res, indent=1))
            print(f"wrote {f.name}: analytic root vs ref {res['analytic_vs_ref_se']} ({res['analytic']['status']}), "
                  f"one-step {res['analytic_onestep_se']}, ref {res['ref']['status']}; fit from start analytic "
                  f"{res['analytic_from_start']['seconds']:.0f} s ({res['analytic_from_start']['status']}) / GHK "
                  f"{res['ghk']['seconds']:.0f} s; per eval analytic "
                  f"{res['analytic_eval_s']:.1f} s / GHK {res['ghk_eval_s']:.1f} s")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "smoke":
    sys.path.insert(0, "/home/ubuntu/projects/boaz/modal")
    J, N = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (4, 200)
    r = run(J, 0.5, N, M_fit=256, M_ref=1024, procs=2)
    print(json.dumps(r, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "lumpy":
    # python t67.py lumpy J N "3,3" "0.6,0.3,0.05"
    sys.path.insert(0, "/home/ubuntu/projects/boaz/modal")
    J, N = int(sys.argv[2]), int(sys.argv[3])
    blocks = [int(x) for x in sys.argv[4].split(",")]
    corr = [float(x) for x in sys.argv[5].split(",")]
    r = run(J, None, N, M_fit=1024, M_ref=4096, procs=2, blocks=blocks, corr=corr)
    (HERE / "out").mkdir(exist_ok=True)
    f = HERE / "out" / f"lumpy_J{J}_b{sys.argv[4].replace(',', '-')}_c{sys.argv[5].replace(',', '_')}.json"
    f.write_text(json.dumps(r, indent=1))
    print("wrote", f.name)
