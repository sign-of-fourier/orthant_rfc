"""T39 · MBC: panel MVP vs HB incumbents (design in TEST.md). Step 0 only so far: panel-MVP likelihood timing,
an H3 recovery smoke at k = 8, HB-SCX fit time.

Truth: U_ntj = alpha_j + b_price log p_tj + eta_nj + eps_ntj, eta_n ~ N(0, Om) per respondent, eps_nt ~ N(0, R) per
menu (R unit diagonal), bought iff U > 0. A respondent's T k stacked latents are N(mu, J_T (x) Om + I_T (x) R), so the
whole history is one orthant: P(s * U > 0), s = 2y - 1, by GHK (Choson's panel GHK, Genz order held fixed).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, "/home/ubuntu/projects/conjoint/src")
from conjoint.cbc.mnp import genz_order, ghk, permute  # noqa: E402

B_PRICE = -1.5
LOGP = np.log([0.8, 1.0, 1.25])          # 3 price levels around base
T_MENUS = 10


# ---------------------------------------------------------------------------
# Truths
# ---------------------------------------------------------------------------
def _two_cluster(k, within, across):
    c = np.full((k, k), across)
    h = k // 2
    c[:h, :h] = c[h:, h:] = within
    np.fill_diagonal(c, 1.0)
    return c


def _groups(rng, k):
    """Random partition of the items into groups of 2-4."""
    perm, out, i = rng.permutation(k), [], 0
    while i < k:
        s = int(rng.integers(2, 5))
        if k - (i + s) == 1:
            s += 1
        out.append(perm[i:i + s])
        i += s
    return out


def structure(k):
    """Fixed per k (all truths and reps share it): random take rates, taste groups, and separate within-occasion
    groups with group strengths 0.3-0.8, so dependence (not popularity alone) changes the picks."""
    import zlib
    rng = np.random.default_rng([20261028, zlib.crc32(b"structure"), k])
    rate = rng.uniform(0.10, 0.40, k)
    tas = 0.25 * np.ones((k, k)) + 0.30 * np.eye(k)            # common factor + group blocks, unit diagonal
    tg = _groups(rng, k)
    for g in tg:
        tas[np.ix_(g, g)] += 0.45
    occ = np.eye(k)
    og = _groups(rng, k)
    for g in og:
        s = rng.uniform(0.3, 0.8)
        occ[np.ix_(g, g)] = s
        occ[g, g] = 1.0
    return dict(rate=rate, tas=tas, occ=occ, taste_groups=[g.tolist() for g in tg],
                occ_groups=[g.tolist() for g in og])


def truth(kind, k):
    """H0 null, H1 tastes only, H2 within-occasion only, H3 both at half strength."""
    st = structure(k)
    s_eta = {"H0": 0.0, "H1": 0.8, "H2": 0.5, "H3": 0.4}[kind]
    Om = s_eta * (st["tas"] if kind in ("H1", "H3") else np.eye(k))
    R = {"H0": np.eye(k), "H1": np.eye(k), "H2": st["occ"], "H3": 0.5 * st["occ"] + 0.5 * np.eye(k)}[kind]
    alpha = np.sqrt(1 + np.diag(Om)) * _ndtri(st["rate"])
    return dict(kind=kind, k=k, alpha=alpha, b=B_PRICE, Om=Om, R=R)


def _ndtri(p):
    from scipy.special import ndtri
    return ndtri(p)


def simulate(tr, N, T=T_MENUS, seed=0):
    rng = np.random.default_rng(seed)
    k = tr["k"]
    logp = rng.choice(LOGP, size=(N, T, k))
    eta = rng.multivariate_normal(np.zeros(k), tr["Om"], size=N) if tr["Om"].any() else np.zeros((N, k))
    eps = rng.multivariate_normal(np.zeros(k), tr["R"], size=(N, T))
    U = tr["alpha"] + tr["b"] * logp + eta[:, None, :] + eps
    return logp, (U > 0).astype(np.int8)


# ---------------------------------------------------------------------------
# Panel MVP
# ---------------------------------------------------------------------------
class Spec:
    def __init__(self, k, rank=None, M=256, seed=0, device="cpu", dtype="float64", budget_mb=400):
        self.k, self.rank, self.M, self.seed = k, rank, M, seed
        self.device, self.dtype, self.budget_mb = device, dtype, budget_mb
        nO = k * (k + 1) // 2 if rank is None else k * rank + k
        self.sizes = dict(alpha=k, b=1, Om=nO, R=k * (k - 1) // 2)
        self.n = sum(self.sizes.values())


def unpack(th, spec):
    import torch

    k = spec.k
    i = 0
    alpha = th[i:i + k]; i += k
    b = th[i]; i += 1
    nO = spec.sizes["Om"]
    w = th[i:i + nO]; i += nO
    if spec.rank is None:
        r, c = torch.tril_indices(k, k)
        L = torch.zeros(k, k, dtype=th.dtype, device=th.device).index_put((r, c), w)
        dg = torch.diagonal(L)
        L = L - torch.diag(dg) + torch.diag(torch.exp(dg))
        Om = L @ L.T
    else:
        Lam = w[:k * spec.rank].reshape(k, spec.rank)
        Om = Lam @ Lam.T + torch.diag(torch.exp(w[k * spec.rank:]))
    A = torch.eye(k, dtype=th.dtype, device=th.device)
    r, c = torch.tril_indices(k, k, -1)
    A = A.index_put((r, c), th[i:i + spec.sizes["R"]])
    Lr = A / A.norm(dim=1, keepdim=True)
    return alpha, b, Om, Lr @ Lr.T


def pack(tr, spec):
    """theta at the truth."""
    k = spec.k
    out = [tr["alpha"], [tr["b"]]]
    if spec.rank is None:
        L = np.linalg.cholesky(tr["Om"] + 1e-9 * np.eye(k)) if tr["Om"].any() else np.diag(np.full(k, 1e-3))
        L = L.copy(); L[np.diag_indices(k)] = np.log(np.diag(L))
        out.append(L[np.tril_indices(k)])
    else:
        vals, vecs = np.linalg.eigh(tr["Om"])
        Lam = vecs[:, -spec.rank:] * np.sqrt(np.clip(vals[-spec.rank:], 0, None))
        psi = np.clip(np.diag(tr["Om"] - Lam @ Lam.T), 1e-6, None)
        out += [Lam.ravel(), np.log(psi)]
    Lr = np.linalg.cholesky(tr["R"])
    out.append((Lr / np.diag(Lr)[:, None])[np.tril_indices(k, -1)])
    return np.concatenate([np.ravel(x) for x in out])


class PanelMVP:
    """Simulated panel log-likelihood, fixed draws, Genz order fixed per fit."""

    def __init__(self, logp, Y, spec):
        import torch

        self.spec = spec
        self.dt, self.dev = getattr(torch, spec.dtype), torch.device(spec.device)
        N, T, k = Y.shape
        self.N, self.T, self.k, self.d = N, T, k, T * k
        self.logp = torch.as_tensor(logp.reshape(N, -1), dtype=self.dt, device=self.dev)
        self.s = torch.as_tensor(2.0 * Y.reshape(N, -1) - 1.0, dtype=self.dt, device=self.dev)
        self.base = torch.quasirandom.SobolEngine(self.d - 1, scramble=True, seed=spec.seed).draw(
            spec.M, dtype=torch.float64).to(self.dev)
        g = torch.Generator().manual_seed(spec.seed + 1)
        self.shift = torch.rand((N, self.d - 1), generator=g, dtype=torch.float64).to(self.dev)
        self.chunk = max(1, int(spec.budget_mb * 2 ** 20 // (600 * spec.M * self.d)))
        self.perm = None

    def moments(self, th, r):
        import torch

        alpha, b, Om, R = unpack(th, self.spec)
        T = self.T
        C = torch.kron(torch.ones(T, T, dtype=self.dt, device=self.dev), Om) + torch.kron(
            torch.eye(T, dtype=self.dt, device=self.dev), R)
        s = self.s[r]
        mu = (alpha.repeat(T) + b * self.logp[r]) * s
        cov = C[None] * s[:, :, None] * s[:, None, :]
        return mu, cov

    def set_order(self, th):
        import torch

        th = torch.as_tensor(th, dtype=self.dt, device=self.dev)
        with torch.no_grad():
            self.perm = torch.cat([genz_order(*self.moments(th, slice(lo, lo + self.chunk)))
                                   for lo in range(0, self.N, self.chunk)])

    def _chunk_ll(self, th, r):
        import torch

        mu, cov = self.moments(th, r)
        if self.perm is not None:
            mu, cov = permute(mu, cov, self.perm[r])
        L = torch.linalg.cholesky(cov)
        w = torch.remainder(self.base[None] + self.shift[r][:, None], 1.0).to(self.dt)
        return torch.logsumexp(ghk(mu[:, None, :], L, w), 1) - math.log(self.spec.M)

    def __call__(self, th, grad=True):
        import torch

        th = torch.as_tensor(np.asarray(th), dtype=self.dt, device=self.dev).requires_grad_(grad)
        lls, g = [], 0.0
        for lo in range(0, self.N, self.chunk):
            r = slice(lo, lo + self.chunk)
            with torch.set_grad_enabled(grad):
                ll = self._chunk_ll(th, r)
                if grad:
                    g = g + torch.autograd.grad(ll.sum(), th)[0]
            lls.append(ll.detach())
        return torch.cat(lls).double().cpu().numpy(), (g.double().cpu().numpy() if grad else None)


def fit_pmvp(lik, th0, max_iter=300, log=None):
    from scipy.optimize import minimize

    lik.set_order(th0)
    n = [0]
    t0 = time.time()

    n_bad = [0]

    def f(th):
        n[0] += 1
        try:
            ll, g = lik(th)
        except Exception as e:                 # non-PD covariance at a trial point: reject the step
            if "positive-definite" not in str(e) and "LinAlgError" not in type(e).__name__:
                raise
            n_bad[0] += 1
            return 1e10, np.zeros_like(th)
        if log and n[0] % 10 == 0:
            log(f"  eval {n[0]}: ll {ll.sum():.2f}  {time.time() - t0:.0f} s")
        return -ll.sum() / lik.N, -g / lik.N

    r = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=max_iter, gtol=1e-5, ftol=1e-12, maxcor=20))
    return dict(theta=r.x, ll=-r.fun * lik.N, converged=bool(r.success), n_iter=int(r.nit), n_eval=n[0],
                n_nonpd=n_bad[0], seconds=time.time() - t0)


def th_start(Y, spec):
    """Probit margins, Om = 0.1 I, R = I."""
    k = spec.k
    rate = Y.reshape(-1, k).mean(0).clip(0.01, 0.99)
    tr = dict(alpha=_ndtri(rate), b=-1.0, Om=0.1 * np.eye(k), R=np.eye(k))
    return pack(tr, spec)


# ---------------------------------------------------------------------------
# HB serial cross-effects (incumbent): pooled SCX for the fixed terms, then HB on intercept + own price per item
# ---------------------------------------------------------------------------
def scx_design(logp, Y, order):
    """Per item j (in chain order): features = all log prices (k) + picks of earlier items in the order."""
    N, T, k = Y.shape
    P = logp.reshape(-1, k)
    Yf = Y.reshape(-1, k).astype(float)
    feats = []
    for pos, j in enumerate(order):
        feats.append(np.column_stack([P, Yf[:, order[:pos]]]))
    return feats


def fit_scx_pooled(logp, Y, C=100.0):
    from scipy.optimize import minimize
    from scipy.special import expit

    N, T, k = Y.shape
    order = np.argsort(-Y.reshape(-1, k).mean(0))
    feats = scx_design(logp, Y, order)
    Yf = Y.reshape(-1, k).astype(float)
    coefs = []
    for pos, j in enumerate(order):
        X = np.column_stack([np.ones(len(Yf)), feats[pos]])
        y = Yf[:, j]

        def f(w):
            z = X @ w
            p = expit(z)
            pen = 0.5 / C * (w[1:] ** 2).sum()
            ll = (y * z - np.logaddexp(0, z)).sum()
            g = X.T @ (y - p)
            g[1:] -= w[1:] / C
            return -(ll - pen), -g

        coefs.append(minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x)
    return dict(order=order, coefs=coefs)


def fit_hb_scx(logp, Y, pooled, iters=20000, burn=None, keep=10, seed=0, callback=None):
    """beta_n = (intercept_j, own price_j) for every item, full 2k covariance; cross-price and chain terms held at
    the pooled SCX estimates (offsets). Random-walk Metropolis per respondent as Choson's hb.py."""
    import torch

    from conjoint.cbc.hb import wishart

    N, T, k = Y.shape
    order, coefs = pooled["order"], pooled["coefs"]
    feats = scx_design(logp, Y, order)
    off = np.zeros((N * T, k))
    for pos, j in enumerate(order):
        w = coefs[pos].copy()
        w[1 + j] = 0.0                     # own price becomes random
        off[:, j] = feats[pos] @ w[1:]
    dt = torch.float64
    off = torch.as_tensor(off.reshape(N, T, k), dtype=dt)
    lp = torch.as_tensor(logp, dtype=dt)
    y = torch.as_tensor(Y, dtype=dt)
    P = 2 * k
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    burn = iters // 2 if burn is None else burn

    def loglik(B):
        z = off + B[:, None, :k] + B[:, None, k:] * lp
        return (y * z - torch.nn.functional.softplus(z)).sum((1, 2))

    nu = P + 5
    Vp = nu * torch.eye(P, dtype=dt)
    B = torch.zeros(N, P, dtype=dt)
    B[:, :k] = torch.as_tensor([coefs[list(order).index(j)][0] for j in range(k)], dtype=dt)
    B[:, k:] = torch.as_tensor([coefs[list(order).index(j)][1 + j] for j in range(k)], dtype=dt)
    alpha, D = B.mean(0), torch.eye(P, dtype=dt)
    rho, ll = 0.1, loglik(B)
    acc_post, draws = [], []
    t0 = time.time()
    for it in range(iters):
        L = torch.linalg.cholesky(D)
        Di = torch.cholesky_inverse(L)
        prop = B + rho * torch.randn(N, P, dtype=dt, generator=g) @ L.T
        llp = loglik(prop)
        dq = lambda x: (((x - alpha) @ Di) * (x - alpha)).sum(1)  # noqa: E731
        acc = torch.log(torch.rand(N, dtype=dt, generator=g)) < llp - ll - 0.5 * (dq(prop) - dq(B))
        B = torch.where(acc[:, None], prop, B)
        ll = torch.where(acc, llp, ll)
        a = acc.to(dt).mean().item()
        if it < burn:
            rho *= 1.1 if a > 0.3 else 0.9
        else:
            acc_post.append(a)
        alpha = B.mean(0) + torch.linalg.cholesky(D / N) @ torch.randn(P, dtype=dt, generator=g)
        R = B - alpha
        W = wishart(rng, nu + N, np.linalg.inv((Vp + R.T @ R).numpy()))
        D = torch.cholesky_inverse(torch.linalg.cholesky(torch.as_tensor(W, dtype=dt)))
        if it >= burn and it % keep == 0:
            draws.append(B.float().numpy())
        if callback and it % 1000 == 0:
            callback(it, time.time() - t0)
    return dict(draws=np.stack(draws) if draws else None, accept=float(np.mean(acc_post)) if acc_post else None,
                seconds=time.time() - t0, iters=iters)


# ---------------------------------------------------------------------------
# Step 0
# ---------------------------------------------------------------------------
def say(*a):
    print(*a, flush=True)


def step0_timing(ks=(8, 12, 30), n_sub=20, Ms=(256, 512), device="cpu"):
    """Eval + gradient seconds per respondent, and LL stability across M, on H3 at the truth."""
    import resource

    res = {}
    for k in ks:
        tr = truth("H3", k)
        logp, Y = simulate(tr, n_sub, seed=1)
        spec_kw = dict(rank=None if k <= 12 else 2, device=device)
        row = {}
        for M in Ms:
            spec = Spec(k, M=M, **spec_kw)
            lik = PanelMVP(logp, Y, spec)
            th = pack(tr, spec)
            lik.set_order(th)
            t0 = time.time()
            ll, g = lik(th)
            sec = time.time() - t0
            row[M] = dict(ll=float(ll.sum()), sec_per_resp=sec / n_sub, n_theta=spec.n)
            say(f"k {k:2d} d {T_MENUS * k:3d} M {M:4d}: {1e3 * sec / n_sub:7.1f} ms/resp eval+grad, "
                f"LL {ll.sum():.2f} ({spec.n} params), peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
        res[k] = row
    return res


def step0_recovery(k=8, N=1000, M=256, seed=2):
    tr = truth("H3", k)
    logp, Y = simulate(tr, N, seed=seed)
    spec = Spec(k, M=M)
    lik = PanelMVP(logp, Y, spec)
    th_true = pack(tr, spec)
    lik.set_order(th_true)
    ll_true = lik(th_true, grad=False)[0].sum()
    say(f"recovery k {k} N {N} M {M}: take rates {Y.reshape(-1, k).mean(0).round(2).tolist()}; LL(truth) {ll_true:.2f}")
    fit = fit_pmvp(lik, th_start(Y, spec), log=say)
    for rnd in range(3):                   # re-order at the fit and refit until the order stops mattering
        prev = fit
        fit = fit_pmvp(lik, prev["theta"], log=say)
        fit["seconds"] += prev["seconds"]
        say(f"order reset {rnd + 1}: ll {fit['ll']:.2f} (was {prev['ll']:.2f} under the previous order)")
        if abs(fit["ll"] - prev["ll"]) < 1.0:
            break
    lik.set_order(th_true)
    say(f"truth under its own order {lik(th_true, grad=False)[0].sum():.2f}; "
        f"under the final fit's order: {(lik.set_order(fit['theta']), lik(th_true, grad=False)[0].sum())[1]:.2f}")
    np.save(OUT / "step0_th_recovery.npy", fit["theta"])
    import torch
    a, b, Om, R = (x.detach().numpy() if hasattr(x, "detach") else x
                   for x in unpack(torch.as_tensor(fit["theta"]), spec))
    off = ~np.eye(k, dtype=bool)
    say(f"fit: ll {fit['ll']:.2f} (truth {ll_true:.2f}), converged {fit['converged']}, {fit['n_iter']} iters, "
        f"{fit['seconds']:.0f} s")
    say(f"  b {float(b):.3f} (truth {B_PRICE})")
    say(f"  alpha |err| max {np.abs(a - tr['alpha']).max():.3f}")
    say(f"  Om diag est {np.diag(Om).round(2).tolist()} truth {np.diag(tr['Om']).round(2).tolist()}")
    say(f"  Om offdiag |err| mean {np.abs(Om - tr['Om'])[off].mean():.3f} (truth offdiag mean {tr['Om'][off].mean():.3f})")
    say(f"  R offdiag |err| mean {np.abs(R - tr['R'])[off].mean():.3f} (truth offdiag mean {tr['R'][off].mean():.3f})")
    # share of pooled (single-menu) correlation from tastes
    def taste_share(Om_, R_):
        tot = Om_ + R_
        sd = np.sqrt(np.diag(tot))
        rho_tot = (tot / np.outer(sd, sd))[off]
        rho_tas = (Om_ / np.outer(sd, sd))[off]
        return rho_tas.sum() / rho_tot.sum()
    say(f"  taste share of pooled correlation: est {taste_share(Om, R):.3f} truth {taste_share(tr['Om'], tr['R']):.3f}")
    return dict(fit=dict(ll=fit["ll"], converged=fit["converged"], n_iter=fit["n_iter"], seconds=fit["seconds"]),
                ll_true=float(ll_true), b=float(b), Om=Om.tolist(), R=R.tolist(),
                taste_share=float(taste_share(Om, R)), taste_share_true=float(taste_share(tr["Om"], tr["R"])))


def step0_hbscx(ks=(12, 30), N=1000, iters=2000):
    res = {}
    for k in ks:
        tr = truth("H3", k)
        logp, Y = simulate(tr, N, seed=3)
        t0 = time.time()
        pooled = fit_scx_pooled(logp, Y)
        t_pool = time.time() - t0
        hb = fit_hb_scx(logp, Y, pooled, iters=iters)
        per_it = hb["seconds"] / iters
        res[k] = dict(pooled_s=t_pool, hb_s_per_iter=per_it, hb_20k_min=per_it * 20000 / 60, accept=hb["accept"])
        say(f"HB-SCX k {k}: pooled SCX {t_pool:.1f} s; HB {1e3 * per_it:.2f} ms/iter -> 20k iters {per_it * 20000 / 60:.1f} min; "
            f"accept {hb['accept']}")
    return res


# ---------------------------------------------------------------------------
# Full run (first pass: k 8 / 12 / 30, N 300 / 1,000, 5 reps, M = 512)
# ---------------------------------------------------------------------------
TRUTHS = ("H0", "H1", "H2", "H3", "HLC")
KS, NS, REPS = (8, 12, 30), (300, 1000), range(5)
M_RUN = 512
V_VISITS = 4                  # visits for retargeting and period reach
S_TRUTH, S_MODEL = 400_000, 200_000
HLC_SD = 0.7                  # person intercept SD on the logit scale (HLC)
G_IN, G_OUT = 0.9, 0.3        # HLC chain dependencies, as T33's CL
HB_ITERS, HB_KEEP_RETURN = 20_000, 100


def seed_of(*a):
    import zlib
    return [20261028, *[zlib.crc32(x.encode()) if isinstance(x, str) else int(x) for x in a]]


def hlc_truth(k):
    """Serial logit in index order with person intercepts; chain dependence 1.2 within the within-occasion groups."""
    st = structure(k)
    rate = st["rate"]
    G = np.zeros((k, k))
    for g in st["occ_groups"]:
        for j in g:
            for i in g:
                if i < j:
                    G[j, i] = 1.2
    a = np.log(rate / (1 - rate)) - G @ rate                  # centred so margins stay near rate
    return dict(kind="HLC", k=k, order=np.arange(k), a=a, G=G, own=1.6 * B_PRICE, sd=HLC_SD)


def make_data(kind, k, N, rep):
    rng = np.random.default_rng(seed_of(kind, k, N, rep))
    if kind != "HLC":
        tr = truth(kind, k)
        logp, Y = simulate(tr, N, seed=int(rng.integers(2 ** 31)))
        return logp, Y
    tr = hlc_truth(k)
    logp = rng.choice(LOGP, size=(N, T_MENUS, k))
    u = rng.normal(0, tr["sd"], (N, k))
    Y = np.zeros((N, T_MENUS, k), dtype=np.int8)
    U = rng.random((N, T_MENUS, k))
    for j in tr["order"]:
        z = tr["a"][j] + u[:, None, j] + tr["own"] * logp[..., j] + Y.astype(float) @ tr["G"][j]
        Y[..., j] = U[..., j] < 1 / (1 + np.exp(-z))
    return logp, Y


# --- samplers: (S, V, k) bool at base prices -------------------------------------------------------------------
def sample_probit(alpha, Om, R, S, V, rng, chunk=50_000):
    alpha, Om, R = (np.asarray(x, float) for x in (alpha, Om, R))
    k = len(alpha)
    out = np.empty((S, V, k), dtype=bool)
    def root(A):                               # PSD square root (fitted matrices can be singular)
        w, v = np.linalg.eigh((A + A.T) / 2)
        return v * np.sqrt(np.clip(w, 0, None))
    Lr = root(R)
    Lo = root(Om) if np.any(Om) else None
    for lo in range(0, S, chunk):
        n = min(chunk, S - lo)
        eta = 0.0 if Lo is None else (rng.standard_normal((n, k)) @ Lo.T)[:, None, :]
        eps = rng.standard_normal((n, V, k)) @ Lr.T
        out[lo:lo + n] = alpha + eta + eps > 0
    return out


def sample_serial(order, A, G, S, V, rng, chunk=50_000):
    """Serial logit at base prices. A: (k,) pooled or (S, k) per simulated person intercepts; G[j, i] coefficient of
    y_i in item j's logit (i earlier in order)."""
    k = G.shape[0]
    out = np.empty((S, V, k), dtype=bool)
    for lo in range(0, S, chunk):
        n = min(chunk, S - lo)
        a = A if A.ndim == 1 else A[lo:lo + n]
        Yc = np.zeros((n, V, k))
        U = rng.random((n, V, k))
        for j in order:
            z = (a[j] if A.ndim == 1 else a[:, None, j]) + Yc @ G[j]
            Yc[..., j] = U[..., j] < 1 / (1 + np.exp(-z))
        out[lo:lo + n] = Yc > 0
    return out


def serial_from_coefs(order, coefs, k):
    a, G = np.zeros(k), np.zeros((k, k))
    for pos, j in enumerate(order):
        w = coefs[pos]
        a[j] = w[0]
        G[j, order[:pos]] = w[1 + k:]
    return a, G


# --- decisions -------------------------------------------------------------------------------------------------
def _packed(Yb):
    """(S, k) bool -> (k, W) uint64 bitsets."""
    S, k = Yb.shape
    pad = (-S) % 64
    b = np.packbits(np.vstack([Yb, np.zeros((pad, k), bool)]).T, axis=1, bitorder="little")
    return np.ascontiguousarray(b).view(np.uint64)


def _cnt(x):
    return np.bitwise_count(x).sum(-1)


def decisions(Y, anchor):
    import itertools

    S, V, k = Y.shape
    b0, b1 = _packed(Y[:, 0]), _packed(Y[:, 1])
    bany = _packed(Y.any(1))
    pairs = list(itertools.combinations(range(k), 2))
    triples = list(itertools.combinations(range(k), 3))
    sets4 = np.array(list(itertools.combinations(range(k), 4)))
    marg = _cnt(b0) / S
    joint2 = np.array([_cnt(b0[i] & b0[j]) for i, j in pairs]) / S
    joint3 = np.array([_cnt(b0[i] & b0[j] & b0[l]) for i, j, l in triples]) / S
    reach4, reach4p = np.empty(len(sets4)), np.empty(len(sets4))
    for lo in range(0, len(sets4), 256):
        s = sets4[lo:lo + 256]
        for src, dst in ((b0, reach4), (bany, reach4p)):
            dst[lo:lo + 256] = _cnt(src[s[:, 0]] | src[s[:, 1]] | src[s[:, 2]] | src[s[:, 3]]) / S
    others = [j for j in range(k) if j != anchor]
    addon = np.array([_cnt(b0[anchor] & b0[j]) for j in others]) / S / max(marg[anchor], 1e-12)
    retarget = np.array([_cnt(b0[anchor] & b1[j]) for j in others]) / S / max(marg[anchor], 1e-12)
    xjoint = np.array([[_cnt(b0[i] & b1[j]) for j in range(k)] for i in range(k)]) / S
    return dict(marg=marg, joint2=joint2, joint3=joint3, reach4=reach4, reach4_period=reach4p, addon=addon,
                retarget=retarget, xjoint=xjoint)


DECISIONS = (("bundle2", "joint2"), ("bundle3", "joint3"), ("turf4", "reach4"), ("addon", "addon"),
             ("retarget", "retarget"), ("turf4_period", "reach4_period"))


def score(dec, tdec):
    out = {}
    for name, key in DECISIONS:
        v, tv = np.asarray(dec[key]), np.asarray(tdec[key])
        c = int(np.argmax(v))
        out[f"{name}_flip"] = bool(c != int(np.argmax(tv)))
        out[f"{name}_regret_pct"] = float(100 * (tv.max() - tv[c]) / tv.max())
    for key in ("marg", "joint2", "joint3", "xjoint"):
        out[f"{key}_mae_pts"] = float(100 * np.abs(np.asarray(dec[key]) - np.asarray(tdec[key])).mean())
    return out


def truth_sample(kind, k, S, V, rng):
    if kind == "HLC":
        tr = hlc_truth(k)
        A = tr["a"] + rng.normal(0, tr["sd"], (S, k))
        return sample_serial(tr["order"], A, tr["G"], S, V, rng)
    tr = truth(kind, k)
    return sample_probit(tr["alpha"], tr["Om"], tr["R"], S, V, rng)


def truth_decisions(kind, k):
    f = OUT / "truths" / f"{kind}_{k}.npz"
    if f.exists():
        return {key: v for key, v in np.load(f).items()}
    f.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_of("truth", kind, k))
    Y = truth_sample(kind, k, S_TRUTH, V_VISITS, rng)
    anchor = int(np.argmax(Y[:, 0].mean(0)))
    dec = decisions(Y, anchor)
    dec["anchor"] = np.array(anchor)
    np.savez(f, **dec)
    return dec


# --- arms ------------------------------------------------------------------------------------------------------
def fit_il(logp, Y):
    """Pooled independent logits on own log price, in the SCX coefficient layout (cross terms zero)."""
    from scipy.optimize import minimize
    from scipy.special import expit

    N, T, k = Y.shape
    order = np.argsort(-Y.reshape(-1, k).mean(0))
    P, Yf = logp.reshape(-1, k), Y.reshape(-1, k).astype(float)
    coefs = []
    for pos, j in enumerate(order):
        X = np.column_stack([np.ones(len(P)), P[:, j]])
        y = Yf[:, j]

        def f(w):
            z = X @ w
            return -(y * z - np.logaddexp(0, z)).sum(), -X.T @ (y - expit(z))

        w = minimize(f, np.zeros(2), jac=True, method="L-BFGS-B").x
        full = np.zeros(1 + k + pos)
        full[0], full[1 + j] = w
        coefs.append(full)
    return dict(order=order, coefs=coefs)


def fit_ifm(logp, Y):
    from multivariate_probit import MultivariateProbit
    from multivariate_probit._corr import nearest_correlation

    N, T, k = Y.shape
    mp = MultivariateProbit(inner="linear", dependence="pairwise", cv=5, random_state=0,
                            project_correlation=True).fit(logp.reshape(-1, k), Y.reshape(-1, k).astype(int))
    R = nearest_correlation(mp.correlation_)
    R = (R + R.T) / 2
    np.fill_diagonal(R, 1.0)
    alpha = mp.decision_function(np.zeros((1, k)))[0]
    return dict(alpha=alpha, R=R)


PPL_LAGS = (1, 2, 3)


def _psd(A, floor=0.0):
    w, v = np.linalg.eigh((A + A.T) / 2)
    return (v * np.clip(w, floor, None)) @ v.T


def fit_ppl(logp, Y, lags=PPL_LAGS, tol=1e-5):
    """Panel pairwise likelihood: the PMVP model fit from exact bivariate probabilities (no simulation).
    Step 1: per-item probit (intercept + own log price) on all menus. Step 2: each latent correlation by 1-D
    bivariate-probit ML with the margins fixed. Same-menu pairs identify corr(eta + eps) (taste + occasion); pairs
    across menus at the given lags identify corr(eta) (taste only), the same item across menus included."""
    from multivariate_probit.ifm import _fit_pair
    from scipy.optimize import minimize
    from scipy.stats import norm

    t0 = time.time()
    N, T, k = Y.shape
    Yf = Y.astype(float)
    a, c = np.empty(k), np.empty(k)
    for j in range(k):
        x, sg = logp[:, :, j].ravel(), 2 * Yf[:, :, j].ravel() - 1

        def nll(p):
            z = sg * (p[0] + p[1] * x)
            lam = np.exp(norm.logpdf(z) - norm.logcdf(z))
            return -norm.logcdf(z).sum(), -np.array([(sg * lam).sum(), (sg * lam * x).sum()])
        r = minimize(nll, [_ndtri(np.clip(Yf[:, :, j].mean(), 0.01, 0.99)), 0.0], jac=True, method="L-BFGS-B")
        a[j], c[j] = r.x
    eta = a + c * logp                                                  # (N, T, k), unit total latent variance
    Cs = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            Cs[i, j] = Cs[j, i] = _fit_pair(eta[:, :, i].ravel(), eta[:, :, j].ravel(), Yf[:, :, i].ravel(),
                                            Yf[:, :, j].ravel(), None, tol)
    ta = np.array([t for l in lags for t in range(T - l)])
    tb = np.array([t + l for l in lags for t in range(T - l)])
    Ot = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ea, eb = eta[:, ta, i].ravel(), eta[:, tb, j].ravel()
            ya, yb = Yf[:, ta, i].ravel(), Yf[:, tb, j].ravel()
            if i != j:                                                  # both orders: i earlier and j earlier
                ea, eb = np.r_[ea, eta[:, tb, i].ravel()], np.r_[eb, eta[:, ta, j].ravel()]
                ya, yb = np.r_[ya, Yf[:, tb, i].ravel()], np.r_[yb, Yf[:, ta, j].ravel()]
            Ot[i, j] = Ot[j, i] = _fit_pair(ea, eb, ya, yb, None, tol)
    raw = dict(a=a.tolist(), c=c.tolist(), Cs=Cs.tolist(), Ot=Ot.tolist(), lags=list(lags))
    Ot = Ot.copy()
    np.fill_diagonal(Ot, np.clip(np.diag(Ot), 0.0, 0.95))
    Om_s = _psd(Ot)                                                     # taste part, scaled units
    Rs = Cs - Om_s
    np.fill_diagonal(Rs, 1.0 - np.diag(Om_s))
    Rs = _psd(Rs, floor=1e-6)                                           # occasion part, scaled units
    d = 1 / np.sqrt(np.diag(Rs))                                        # rescale so R has a unit diagonal
    return dict(alpha=(a * d).tolist(), b_items=(c * d).tolist(), Om=(Om_s * np.outer(d, d)).tolist(),
                R=(Rs * np.outer(d, d)).tolist(), seconds=time.time() - t0, raw=raw)


def _bvn_pdf(h, k, r):
    q = 1 - r * r
    return np.exp(-(h * h - 2 * r * h * k + k * k) / (2 * q)) / (2 * np.pi * np.sqrt(q))


def _pair_index(cross, i, j, ta, tb, N, T):
    """Respondent and menu indices of the observations entering one pair likelihood (as in fit_ppl)."""
    if not cross:
        return np.repeat(np.arange(N), T), np.tile(np.arange(T), N), np.tile(np.arange(T), N)
    n, t_a, t_b = np.repeat(np.arange(N), len(ta)), np.tile(ta, N), np.tile(tb, N)
    if i != j:
        n, t_a, t_b = np.r_[n, n], np.r_[t_a, t_b], np.r_[t_b, t_a]
    return n, t_a, t_b


def _pair_scores(rho, ea, eb, ya, yb, n, N):
    """Per-respondent d/d rho of the pair log-likelihood."""
    from multivariate_probit._mvn import bvn_cdf

    sa, sb = 2 * ya - 1, 2 * yb - 1
    h, kk, r = sa * ea, sb * eb, sa * sb * rho
    P = np.clip(bvn_cdf(h, kk, r), 1e-12, None)
    return np.bincount(n, sa * sb * _bvn_pdf(h, kk, r) / P, minlength=N)


def ppl_entries(Cs, Ot, k):
    """Unprojected map from the pair correlations to the PMVP-scale entries (Om off, R off, Om diag), torch."""
    import torch

    otd = torch.diagonal(Ot)
    d = 1 / torch.sqrt(1 - otd)
    D = torch.outer(d, d)
    Om, R = Ot * D, (Cs - Ot) * D
    r, c = torch.tril_indices(k, k, -1)
    return torch.cat([Om[r, c], R[r, c], otd / (1 - otd)])


def ppl_se(logp, Y, raw, h=1e-5):
    """Two-step sandwich SEs for PPL: stacked estimating equations (per-item probit scores, then one score per
    pair correlation), clustered by respondent; delta method to the PMVP-scale entries."""
    import torch
    from scipy.stats import norm

    t0 = time.time()
    N, T, k = Y.shape
    Yf = Y.astype(float)
    a, c = np.asarray(raw["a"]), np.asarray(raw["c"])
    Cs, Ot = np.asarray(raw["Cs"]), np.asarray(raw["Ot"])
    lags = raw["lags"]
    ta = np.array([t for l in lags for t in range(T - l)])
    tb = np.array([t + l for l in lags for t in range(T - l)])
    pairs = [(False, i, j) for i in range(k) for j in range(i + 1, k)] + \
            [(True, i, j) for i in range(k) for j in range(i, k)]
    rho = np.array([Ot[i, j] if cr else Cs[i, j] for cr, i, j in pairs])
    n1, n2 = 2 * k, len(pairs)
    Psi = np.zeros((N, n1 + n2))
    A = np.zeros((n1 + n2, n1 + n2))
    # step 1: probit scores and Hessians per item
    for j in range(k):
        x, sg = logp[:, :, j], 2 * Yf[:, :, j] - 1
        z = sg * (a[j] + c[j] * x)
        lam = np.exp(norm.logpdf(z) - norm.logcdf(z))
        Psi[:, 2 * j] = (sg * lam).sum(1)
        Psi[:, 2 * j + 1] = (sg * lam * x).sum(1)
        w = lam * (z + lam)
        A[2 * j:2 * j + 2, 2 * j:2 * j + 2] = [[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]]

    def eta_of(aa, cc):
        return aa + cc * logp

    def score(p, eta, r=None):
        cr, i, j = pairs[p]
        n, t_a, t_b = _pair_index(cr, i, j, ta, tb, N, T)          # built per call: all pairs at once is ~1 GB at k = 30
        return _pair_scores(rho[p] if r is None else r, eta[n, t_a, i], eta[n, t_b, j], Yf[n, t_a, i], Yf[n, t_b, j], n, N)

    eta = eta_of(a, c)
    for p in range(n2):
        Psi[:, n1 + p] = score(p, eta)
        A[n1 + p, n1 + p] = -(score(p, eta, rho[p] + h).sum() - score(p, eta, rho[p] - h).sum()) / (2 * h)
    # cross block: d(pair score)/d(margin parameters), by central differences on the items in the pair
    for m in range(k):
        mine = [p for p, (_, i, j) in enumerate(pairs) if m in (i, j)]
        for q, (da, dc) in enumerate(((h, 0.0), (0.0, h))):
            ap, cp, am, cm = a.copy(), c.copy(), a.copy(), c.copy()
            ap[m] += da; cp[m] += dc; am[m] -= da; cm[m] -= dc
            ep, em = eta_of(ap, cp), eta_of(am, cm)
            for p in mine:
                A[n1 + p, 2 * m + q] = -(score(p, ep).sum() - score(p, em).sum()) / (2 * h)
    B = Psi.T @ Psi
    Ai = np.linalg.inv(A)
    V = Ai @ B @ Ai.T
    Vr = V[n1:, n1:]
    t = torch.as_tensor(rho, dtype=torch.float64)

    def ent(v):
        Cs_t = torch.eye(k, dtype=v.dtype)
        Ot_t = torch.zeros(k, k, dtype=v.dtype)
        for p, (cr, i, j) in enumerate(pairs):
            if cr:
                Ot_t = Ot_t.index_put((torch.tensor([i, j]), torch.tensor([j, i])), v[p].repeat(2))
            else:
                Cs_t = Cs_t.index_put((torch.tensor([i, j]), torch.tensor([j, i])), v[p].repeat(2))
        return ppl_entries(Cs_t, Ot_t, k)

    J = torch.autograd.functional.jacobian(ent, t).numpy()
    return dict(entries=ent(t).numpy().tolist(), entries_se=np.sqrt(np.clip(np.diag(J @ Vr @ J.T), 0, None)).tolist(),
                rho_se=np.sqrt(np.diag(Vr)).tolist(), seconds=time.time() - t0)


def ppl_coverage(kinds=("H3", "H1"), ks=KS):
    """SE coverage of the PPL entries against the truth (95% CIs), per dataset; refits when the cache lacks raw."""
    import itertools
    import pickle

    pdir, out = OUT / "local_ppl", OUT / "ppl_se.json"
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["kind"], r["k"], r["N"], r["rep"]) for r in rows}
    for kind, k, N, rep in itertools.product(kinds, ks, NS, REPS):
        if (kind, k, N, rep) in done:
            continue
        logp, Y = make_data(kind, k, N, rep)
        pf = pdir / f"{kind}_{k}_{N}_{rep}.pkl"
        res = pickle.loads(pf.read_bytes()) if pf.exists() else {}
        if "raw" not in res:
            res = fit_ppl(logp, Y)
            pf.write_bytes(pickle.dumps(res))
        se = ppl_se(logp, Y, res["raw"])
        tr = truth(kind, k)
        r_, c_ = np.tril_indices(k, -1)
        true = np.r_[tr["Om"][r_, c_], tr["R"][r_, c_], np.diag(tr["Om"])]
        est, s_ = np.asarray(se["entries"]), np.asarray(se["entries_se"])
        z = (est - true) / np.where(s_ > 0, s_, np.nan)
        nO = len(r_)
        row = dict(kind=kind, k=k, N=N, rep=rep, seconds=se["seconds"],
                   coverage=float(np.nanmean(np.abs(z) <= 1.96)),
                   cov_om=float(np.nanmean(np.abs(z[:nO]) <= 1.96)), cov_r=float(np.nanmean(np.abs(z[nO:2 * nO]) <= 1.96)),
                   cov_omdiag=float(np.nanmean(np.abs(z[2 * nO:]) <= 1.96)), z_sd=float(np.nanstd(z)))
        rows.append(row)
        out.write_text(json.dumps(rows, indent=1))
        say(f"{kind} k {k} N {N} rep {rep}: coverage {row['coverage']:.3f} (Om {row['cov_om']:.2f}, R {row['cov_r']:.2f}, "
            f"Om diag {row['cov_omdiag']:.2f}), z sd {row['z_sd']:.2f}, {se['seconds']:.0f} s")


def score_ppl():
    """Fit PPL on every scored dataset (cached in out/local_ppl) and add it to the score files."""
    import pickle

    pdir = OUT / "local_ppl"
    pdir.mkdir(exist_ok=True)
    for sf in sorted((OUT / "scores").glob("*.json")):
        sc = json.loads(sf.read_text())
        if "PPL" in sc:
            continue
        kind, k, N, rep = sf.stem.split("_")
        k, N, rep = int(k), int(N), int(rep)
        pf = pdir / f"{sf.stem}.pkl"
        if pf.exists():
            res = pickle.loads(pf.read_bytes())
        else:
            res = fit_ppl(*make_data(kind, k, N, rep))
            pf.write_bytes(pickle.dumps(res))
        sc["PPL"] = score_dataset(kind, k, N, rep, {"PPL": res})["PPL"]
        sc["_meta"]["ppl_seconds"] = res["seconds"]
        sf.write_text(json.dumps(sc))
        say(f"{kind} k {k} N {N} rep {rep}: PPL fit {res['seconds']:.0f} s")


def hb_job_local(logp, Y, cross, iters=HB_ITERS, seed=0):
    pooled = fit_scx_pooled(logp, Y) if cross else fit_il(logp, Y)
    hb = fit_hb_scx(logp, Y, pooled, iters=iters, seed=seed)
    k = Y.shape[2]
    d = hb["draws"]
    idx = np.linspace(0, len(d) - 1, min(HB_KEEP_RETURN, len(d))).astype(int)
    return dict(order=pooled["order"].tolist(), coefs=[c.tolist() for c in pooled["coefs"]],
                a_draws=d[idx, :, :k].astype(np.float32), accept=hb["accept"], seconds=hb["seconds"])


def pmvp_job_local(logp, Y, k, se=False, device="cpu", M=M_RUN, max_rounds=4, log=None, rank="auto"):
    import torch

    spec = Spec(k, rank=(None if k <= 12 else 2) if rank == "auto" else rank, M=M, device=device,
                budget_mb=30000 if device == "cuda" else 400)
    lik = PanelMVP(logp, Y, spec)
    fit = fit_pmvp(lik, th_start(Y, spec), log=log)
    rounds, total = 1, fit["seconds"]
    while rounds < max_rounds:
        prev = fit
        fit = fit_pmvp(lik, prev["theta"], log=log)
        rounds += 1
        total += fit["seconds"]
        if abs(fit["ll"] - prev["ll"]) < 1.0:
            break
    th = fit["theta"]
    out = dict(theta=th.tolist(), ll=fit["ll"], converged=fit["converged"], rounds=rounds, seconds=total,
               rank=spec.rank)
    if se:
        t0 = time.time()
        n, h = len(th), 1e-4
        H = np.empty((n, n))
        Gs = np.empty((n, lik.N))
        for i, e in enumerate(np.eye(n)):
            llp, gp = lik(th + h * e)
            llm, gm = lik(th - h * e)
            H[i] = -(gp - gm) / (2 * h)
            Gs[i] = (llp - llm) / (2 * h)
        H = (H + H.T) / 2
        Hi = np.linalg.inv(H)
        V = Hi @ (Gs @ Gs.T) @ Hi

        def entries(t):
            _, _, Om, R = unpack(t, spec)
            r, c = torch.tril_indices(k, k, -1)
            return torch.cat([Om[r, c], R[r, c], torch.diagonal(Om)])

        tt = torch.as_tensor(th, dtype=torch.float64)
        J = torch.autograd.functional.jacobian(entries, tt).numpy()
        out.update(entries=entries(tt).numpy().tolist(), entries_se=np.sqrt(np.diag(J @ V @ J.T)).tolist(),
                   seconds_se=time.time() - t0)
    return out


def model_sample(arm, res, k, S, V, rng):
    import torch

    if arm == "PMVP":
        spec = Spec(k, rank=res["rank"])
        alpha, b, Om, R = (x.detach().numpy() for x in unpack(torch.as_tensor(res["theta"]), spec))
        return sample_probit(alpha, Om, R, S, V, rng)
    if arm == "IFM":
        return sample_probit(res["alpha"], np.zeros((k, k)), res["R"], S, V, rng)
    if arm == "PPL":
        return sample_probit(res["alpha"], res["Om"], res["R"], S, V, rng)
    if arm in ("IL", "SCX"):
        a, G = serial_from_coefs(list(res["order"]), [np.asarray(c) for c in res["coefs"]], k)
        return sample_serial(list(res["order"]), a, G, S, V, rng)
    if arm in ("HB-IL", "HB-SCX"):
        _, G = serial_from_coefs(list(res["order"]), [np.asarray(c) for c in res["coefs"]], k)
        d = res["a_draws"]                                      # (D, N, k)
        pick = rng.integers(0, d.shape[0] * d.shape[1], S)
        A = d.reshape(-1, k)[pick].astype(float)
        return sample_serial(list(res["order"]), A, G, S, V, rng)
    raise ValueError(arm)


def share_recovery(Om, R, kind, k):
    """Taste share of pooled latent correlation (fit and truth), mean |err| of Om and R off-diagonals."""
    tr = truth(kind, k)
    off = ~np.eye(k, dtype=bool)

    def share(Om_, R_):
        sd = np.sqrt(np.diag(Om_ + R_))
        rt = ((Om_ + R_) / np.outer(sd, sd))[off].sum()
        return float((Om_ / np.outer(sd, sd))[off].sum() / rt) if rt > 0 else float("nan")

    return dict(taste_share=share(Om, R), taste_share_true=share(tr["Om"], tr["R"]),
                om_off_mae=float(np.abs(Om - tr["Om"])[off].mean()), r_off_mae=float(np.abs(R - tr["R"])[off].mean()))


def pmvp_recovery(res, kind, k):
    """Recovery numbers for one PMVP fit (taste share, mean |err|, CI coverage if SEs)."""
    import torch

    spec = Spec(k, rank=res["rank"])
    _, _, Om, R = (x.detach().numpy() for x in unpack(torch.as_tensor(res["theta"]), spec))
    tr = truth(kind, k)
    out = share_recovery(Om, R, kind, k)
    if "entries_se" in res:
        r, c = np.tril_indices(k, -1)
        true = np.r_[tr["Om"][r, c], tr["R"][r, c], np.diag(tr["Om"])]
        est, se = np.asarray(res["entries"]), np.asarray(res["entries_se"])
        out["coverage"] = float((np.abs(est - true) <= 1.96 * se).mean())
    return out


def score_dataset(kind, k, N, rep, fits):
    """fits: arm -> fit result. Returns arm -> score dict."""
    tdec = truth_decisions(kind, k)
    anchor = int(tdec["anchor"])
    out = {}
    for arm, res in fits.items():
        rng = np.random.default_rng(seed_of("model", kind, k, N, rep))       # common random numbers across arms
        Y = model_sample(arm, res, k, S_MODEL, V_VISITS, rng)
        out[arm] = score(decisions(Y, anchor), tdec)
        if arm == "PMVP" and kind != "HLC":
            out[arm].update(pmvp_recovery(res, kind, k))
        if arm == "PPL" and kind != "HLC":
            out[arm].update(share_recovery(np.asarray(res["Om"]), np.asarray(res["R"]), kind, k))
    return out


def local_arms(logp, Y):
    t0 = time.time()
    out = dict(IL=fit_il(logp, Y))
    out["SCX"] = fit_scx_pooled(logp, Y)
    out["IFM"] = fit_ifm(logp, Y)
    for a in ("IL", "SCX"):
        out[a] = dict(order=out[a]["order"].tolist(), coefs=[c.tolist() for c in out[a]["coefs"]])
    out["IFM"] = dict(alpha=out["IFM"]["alpha"].tolist(), R=out["IFM"]["R"].tolist())
    return out, time.time() - t0


def to_np(res):
    return {k: (np.asarray(v) if isinstance(v, list) and k in ("a_draws",) else v) for k, v in res.items()}


def smoke(k=8, N=300, hb_iters=3000):
    """One dataset per truth, every arm on local CPU (PMVP M = 256, short HB)."""
    for kind in TRUTHS:
        t0 = time.time()
        import pickle
        cache = OUT / "smoke" / f"{kind}_{k}_{N}.pkl"
        cache.parent.mkdir(exist_ok=True)
        logp, Y = make_data(kind, k, N, 0)
        if cache.exists():
            fits, t_loc = pickle.loads(cache.read_bytes()), 0.0
        else:
            fits, t_loc = local_arms(logp, Y)
            for cross, arm in ((False, "HB-IL"), (True, "HB-SCX")):
                fits[arm] = hb_job_local(logp, Y, cross, iters=hb_iters)
            fits["PMVP"] = pmvp_job_local(logp, Y, k, se=(kind == "H3"), M=256)
            cache.write_bytes(pickle.dumps(fits))
        sc = score_dataset(kind, k, N, 0, fits)
        say(f"\n{kind} k {k} N {N}: take {Y.reshape(-1, k).mean(0).round(2).tolist()}  "
            f"local arms {t_loc:.0f} s, PMVP {fits['PMVP']['seconds']:.0f} s ({fits['PMVP']['rounds']} rounds), "
            f"total {time.time() - t0:.0f} s")
        for arm, s in sc.items():
            flips = "".join("x" if s[f"{d}_flip"] else "." for d, _ in DECISIONS)
            reg = " ".join(f"{s[f'{d}_regret_pct']:.1f}" for d, _ in DECISIONS)
            extra = ""
            if "taste_share" in s:
                extra = f"  taste share {s['taste_share']:.2f} (truth {s['taste_share_true']:.2f})"
                if "coverage" in s:
                    extra += f" coverage {s['coverage']:.2f}"
            say(f"  {arm:7s} flips {flips}  regret% {reg}  joint2 mae {s['joint2_mae_pts']:.2f}  "
                f"xjoint mae {s['xjoint_mae_pts']:.2f}{extra}")


def score_all():
    """Local arms (cached) + scoring for every cell whose remote fits are in out/fits."""
    import itertools
    import pickle

    fdir, ldir, sdir = OUT / "fits", OUT / "local", OUT / "scores"
    ldir.mkdir(exist_ok=True)
    sdir.mkdir(exist_ok=True)
    for kind, k, N, rep in itertools.product(TRUTHS, KS, NS, REPS):
        sf = sdir / f"{kind}_{k}_{N}_{rep}.json"
        remote = {a: fdir / f"{a}_{kind}_{k}_{N}_{rep}.pkl" for a in ("PMVP", "HB-IL", "HB-SCX")}
        if sf.exists() or not all(f.exists() for f in remote.values()):
            continue
        t0 = time.time()
        lf = ldir / f"{kind}_{k}_{N}_{rep}.pkl"
        if lf.exists():
            fits = pickle.loads(lf.read_bytes())
        else:
            fits, _ = local_arms(*make_data(kind, k, N, rep))
            lf.write_bytes(pickle.dumps(fits))
        for a, f in remote.items():
            fits[a] = pickle.loads(f.read_bytes())
        sc = score_dataset(kind, k, N, rep, fits)
        sc["_meta"] = dict(pmvp_seconds=fits["PMVP"]["seconds"], pmvp_rounds=fits["PMVP"]["rounds"],
                           pmvp_converged=fits["PMVP"]["converged"])
        sf.write_text(json.dumps(sc))
        say(f"{kind} k {k} N {N} rep {rep}: scored in {time.time() - t0:.0f} s")


ARMS = ("IL", "SCX", "IFM", "HB-IL", "HB-SCX", "PMVP", "PPL")
DEC_NAMES = [d for d, _ in DECISIONS]
MATERIAL = 0.5            # regret % above which a flip is material


def _load_scores():
    rows = []
    for f in sorted((OUT / "scores").glob("*.json")):
        kind, k, N, rep = f.stem.split("_")
        sc = json.loads(f.read_text())
        for arm in ARMS:
            for d in DEC_NAMES:
                rows.append(dict(kind=kind, k=int(k), N=int(N), rep=int(rep), arm=arm, dec=d,
                                 regret=sc[arm][f"{d}_regret_pct"], flip=sc[arm][f"{d}_flip"]))
        for arm in ARMS:
            for key in ("joint2_mae_pts", "xjoint_mae_pts", "taste_share", "taste_share_true", "coverage"):
                if key in sc[arm]:
                    rows.append(dict(kind=kind, k=int(k), N=int(N), rep=int(rep), arm=arm, dec=key, value=sc[arm][key]))
    import pandas as pd
    return pd.DataFrame(rows)


def _paired(diff):
    """mean, 95% CI, two-sided p of a paired difference vector (t)."""
    from scipy import stats
    diff = np.asarray(diff, float)
    m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
    t = m / se if se > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), len(diff) - 1) if se > 0 else 1.0
    q = stats.t.ppf(0.975, len(diff) - 1)
    return m, m - q * se, m + q * se, p


def _holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def summary():
    df = _load_scores()
    dec = df[df.dec.isin(DEC_NAMES)].copy()
    n_sets = dec[["kind", "k", "N", "rep"]].drop_duplicates().shape[0]
    say(f"datasets scored: {n_sets}")
    lines = []

    # 1. ladder: mean regret % (material flips) by truth x arm, all decisions
    lines.append("## Mean regret % by truth (material flips / decisions)\n")
    lines.append("| truth | " + " | ".join(ARMS) + " |")
    lines.append("|---|" + "---|" * len(ARMS))
    for kind in TRUTHS:
        cells = []
        for arm in ARMS:
            x = dec[(dec.kind == kind) & (dec.arm == arm)]
            cells.append(f"{x.regret.mean():.2f} ({int((x.regret > MATERIAL).sum())}/{len(x)})")
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")

    # 2. by decision, pool H1-H3
    pool = dec[dec.kind.isin(["H1", "H2", "H3"])]
    lines.append("\n## Pool H1-H3: mean regret % by decision\n")
    lines.append("| decision | " + " | ".join(ARMS) + " |")
    lines.append("|---|" + "---|" * len(ARMS))
    for d in DEC_NAMES:
        lines.append(f"| {d} | " + " | ".join(f"{pool[(pool.dec == d) & (pool.arm == a)].regret.mean():.2f}" for a in ARMS) + " |")

    # 3. main call: PMVP vs the better HB incumbent per decision type
    key = ["kind", "k", "N", "rep"]
    wide = pool.pivot_table(index=key + ["dec"], columns="arm", values="regret").reset_index()
    best_inc = {d: min(("HB-IL", "HB-SCX"), key=lambda a: wide[wide.dec == d][a].mean()) for d in DEC_NAMES}
    wide["inc"] = [r[best_inc[r["dec"]]] for _, r in wide.iterrows()]
    wide["diff"] = wide["inc"] - wide["PMVP"]                       # > 0: PMVP better
    per_set = wide.groupby(key)["diff"].mean()
    m, lo, hi, p = _paired(per_set.values)
    lines.append("\n## Main call (pool H1-H3, all k and N, all decisions): incumbent − PMVP regret, pts\n")
    lines.append(f"Better incumbent per decision: {best_inc}\n")
    lines.append(f"- Pooled: {m:+.2f} [{lo:+.2f}, {hi:+.2f}], p {p:.3g} (paired over {len(per_set)} datasets)")
    mat_pm = int((wide.PMVP > MATERIAL).sum())
    mat_in = int((wide.inc > MATERIAL).sum())
    lines.append(f"- Material flips: PMVP {mat_pm}, incumbent {mat_in} of {len(wide)}")
    res = []
    for d in DEC_NAMES:
        x = wide[wide.dec == d]
        res.append((d, *_paired(x["diff"].values)))
    adj = _holm([r[4] for r in res])
    lines.append("\n| decision | incumbent | incumbent − PMVP | 95% CI | p | Holm p |")
    lines.append("|---|---|---|---|---|---|")
    for (d, m_, lo_, hi_, p_), a in zip(res, adj):
        lines.append(f"| {d} | {best_inc[d]} | {m_:+.2f} | [{lo_:+.2f}, {hi_:+.2f}] | {p_:.3g} | {a:.3g} |")

    # 4. by k and N (pooled diff)
    lines.append("\n## Main gap by k and N (incumbent − PMVP, pts)\n")
    lines.append("| k | N | gap | 95% CI | p |")
    lines.append("|---|---|---|---|---|")
    for (k, N), g in per_set.groupby(level=["k", "N"]):
        m_, lo_, hi_, p_ = _paired(g.values)
        lines.append(f"| {k} | {N} | {m_:+.2f} | [{lo_:+.2f}, {hi_:+.2f}] | {p_:.3g} |")

    # 5. PMVP vs IFM, and guards
    def gap(kinds, a, b, decs=DEC_NAMES):
        x = dec[dec.kind.isin(kinds) & dec.dec.isin(decs)].pivot_table(index=key + ["dec"], columns="arm",
                                                                       values="regret").reset_index()
        return _paired((x[a] - x[b]).groupby([x[c] for c in key]).mean().values)
    m_, lo_, hi_, p_ = gap(["H1", "H2", "H3"], "IFM", "PMVP")
    lines.append(f"\n- PMVP vs IFM (pool H1-H3, all decisions): IFM − PMVP {m_:+.2f} [{lo_:+.2f}, {hi_:+.2f}], p {p_:.3g}")
    m_, lo_, hi_, p_ = gap(["H1", "H2", "H3"], "IFM", "PMVP", ["retarget", "turf4_period"])
    lines.append(f"- PMVP vs IFM, next-visit + period decisions: {m_:+.2f} [{lo_:+.2f}, {hi_:+.2f}], p {p_:.3g}")
    fl = dec.groupby(["kind", "arm"]).flip.sum()
    lines.append(f"- Guard H0: flips PMVP {fl['H0', 'PMVP']} vs IL {fl['H0', 'IL']} (limit +24)")
    lines.append(f"- Guard HLC: flips PMVP {fl['HLC', 'PMVP']} vs HB-SCX {fl['HLC', 'HB-SCX']} (limit +24)")

    # 6. recovery
    val = df[df.dec.isin(["taste_share", "taste_share_true", "coverage"]) & (df.arm == "PMVP")]
    lines.append("\n## Recovery (PMVP)\n")
    lines.append("| truth | k | taste share est (mean) | truth | mean abs err | coverage (H3, k <= 12) |")
    lines.append("|---|---|---|---|---|---|")
    for (kind, k), g in val.groupby(["kind", "k"]):
        est = g[g.dec == "taste_share"].set_index(key).value
        tru = g[g.dec == "taste_share_true"].set_index(key).value
        cov = g[g.dec == "coverage"].value
        lines.append(f"| {kind} | {k} | {est.mean():.3f} | {tru.mean():.3f} | {(est - tru).abs().mean():.3f} | "
                     f"{cov.mean():.3f} |" if len(cov) else
                     f"| {kind} | {k} | {est.mean():.3f} | {tru.mean():.3f} | {(est - tru).abs().mean():.3f} | |")

    # 7. probability error
    mae = df[df.dec.isin(["joint2_mae_pts", "xjoint_mae_pts"])]
    lines.append("\n## Probability error, |dP| in pts (pool H1-H3)\n")
    lines.append("| metric | " + " | ".join(ARMS) + " |")
    lines.append("|---|" + "---|" * len(ARMS))
    mp = mae[mae.kind.isin(["H1", "H2", "H3"])]
    for d in ("joint2_mae_pts", "xjoint_mae_pts"):
        lines.append(f"| {d} | " + " | ".join(f"{mp[(mp.dec == d) & (mp.arm == a)].value.mean():.3f}" for a in ARMS) + " |")
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text)
    say(text)


MAE_KEYS = ("marg_mae_pts", "joint2_mae_pts", "joint3_mae_pts", "xjoint_mae_pts")


def summary_dp(ours="PPL"):
    """Probability error |dP| (pts) as the primary readout: ours vs every arm, paired over datasets."""
    import pandas as pd

    rows = []
    for f in sorted((OUT / "scores").glob("*.json")):
        kind, k, N, rep = f.stem.split("_")
        sc = json.loads(f.read_text())
        for arm in ARMS:
            for m in MAE_KEYS + tuple(f"{d}_regret_pct" for d in DEC_NAMES):
                rows.append(dict(kind=kind, k=int(k), N=int(N), rep=int(rep), arm=arm, m=m, v=sc[arm][m]))
            for m in ("taste_share", "taste_share_true"):
                if m in sc[arm]:
                    rows.append(dict(kind=kind, k=int(k), N=int(N), rep=int(rep), arm=arm, m=m, v=sc[arm][m]))
    df = pd.DataFrame(rows)
    key = ["kind", "k", "N", "rep"]
    w = df.pivot_table(index=key + ["m"], columns="arm", values="v").reset_index()
    L = [f"# T39 |dP| readout ({ours})\n", "## |dP| pts by truth (mean over datasets)\n"]
    for m in MAE_KEYS:
        L.append(f"\n**{m}**\n\n| truth | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
        for kind in TRUTHS:
            x = w[(w.m == m) & (w.kind == kind)]
            L.append(f"| {kind} | " + " | ".join(f"{x[a].mean():.3f}" for a in ARMS) + " |")
    pool = w[w.kind.isin(["H1", "H2", "H3"])]
    L.append(f"\n## Pool H1-H3: arm − {ours} |dP| pts (positive: {ours} better), Holm over the 4 metrics per arm\n")
    L.append("| arm | metric | gap | 95% CI | p | Holm p |\n|---|---|---|---|---|---|")
    for arm in [a for a in ARMS if a != ours]:
        res = [(m, *_paired((pool[pool.m == m][arm] - pool[pool.m == m][ours]).values)) for m in MAE_KEYS]
        for (m, g, lo, hi, p), a in zip(res, _holm([r[4] for r in res])):
            L.append(f"| {arm} | {m} | {g:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.2g} | {a:.2g} |")
    L.append(f"\n## By k (pool H1-H3, N both): mean |dP| pts\n")
    L.append("| metric | k | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
    for m in MAE_KEYS:
        for k in KS:
            x = pool[(pool.m == m) & (pool.k == k)]
            L.append(f"| {m} | {k} | " + " | ".join(f"{x[a].mean():.3f}" for a in ARMS) + " |")
    L.append("\n## Guards: H0 and HLC, arm − " + ours + " |dP| pts, mean over the 4 metrics\n")
    for kind in ("H0", "HLC"):
        x = w[(w.kind == kind) & w.m.isin(MAE_KEYS)].groupby(key)[list(ARMS)].mean()
        L.append(f"- {kind}: " + "; ".join(f"{a} {(x[a] - x[ours]).mean():+.3f} (p {_paired((x[a] - x[ours]).values)[3]:.2g})"
                                          for a in ARMS if a != ours))
    L.append("\n## Regret % (secondary), mean over decisions, by truth\n")
    L.append("| truth | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
    for kind in TRUTHS:
        x = w[(w.kind == kind) & w.m.str.endswith("_regret_pct")]
        L.append(f"| {kind} | " + " | ".join(f"{x[a].mean():.2f}" for a in ARMS) + " |")
    L.append(f"\n## Taste share ({ours}), estimate vs truth\n\n| truth | k | est | truth | mean abs err |\n|---|---|---|---|---|")
    for kind in ("H1", "H2", "H3"):
        for k in KS:
            e = w[(w.kind == kind) & (w.k == k) & (w.m == "taste_share")].set_index(key)[ours]
            t = w[(w.kind == kind) & (w.k == k) & (w.m == "taste_share_true")].set_index(key)[ours]
            L.append(f"| {kind} | {k} | {e.mean():.3f} | {t.mean():.3f} | {(e - t).abs().mean():.3f} |")
    text = "\n".join(L)
    (OUT / f"summary_dp_{ours}.md").write_text(text)
    say(text)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    what = sys.argv[1]
    if what == "smoke":
        smoke()
    elif what == "score":
        score_all()
    elif what == "ppl":
        score_ppl()
    elif what == "ppl_se":
        ppl_coverage()
    elif what == "summary":
        summary()
    elif what == "summary_dp":
        summary_dp(*sys.argv[2:])
    else:
        r = dict(timing=step0_timing, recovery=step0_recovery, hbscx=step0_hbscx)[what]()
        (OUT / f"step0_{what}.json").write_text(json.dumps(r, default=float, indent=1))
