"""T80 · GP taste kernel on price vs linear tastes (panel MNP). A small comparison, not an accuracy study.

Model L (today's CBC fit): beta_n ~ N(b, diag), variance-share errors (brand, flavor, pack).
Model K: L plus a per-respondent price curve g_n(price) ~ GP(0, s^2 exp(-(p - p')^2 / (2 l^2))), constant across the
respondent's tasks (a taste, so it links tasks like Omega). Two extra parameters: log s, log l. "none" has no price
and gets no g. Both integrate tastes and errors by GHK on one orthant per respondent (conjoint.cbc.mnp).

Truths: "lin" = the tutorial truth (Model L is right; K should cost nothing); "gp" = the same plus a GP price curve
per respondent (s = 0.8, l = 0.4 dollars). Price on 6 levels 1.49..2.99 so a curve has room.
Metrics: held-out panel log-likelihood on fresh respondents (paired, per respondent), in-sample LL, fitted s and l,
share of one product across its 6 prices vs the truth's (scenario below).

    python analysis/T80/t80.py check            # box: tiny wiring check (seconds)
    python analysis/T80/t80.py run --seeds 0,1,2  # Modal CPU: 2 truths x 3 seeds, both models each
Max cost: 6 calls x 30 min timeout x 4 CPU = 12 CPU-h, about $1 on Modal CPU; enforced by the timeout.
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
CONJ = Path.home() / "projects" / "conjoint" / "src"
if CONJ.exists():
    sys.path.insert(0, str(CONJ))

import modal  # noqa: E402

PRICES = [1.49, 1.79, 2.09, 2.39, 2.69, 2.99]
GP_TRUTH = dict(s=0.8, l=0.4)
SHARES = ("brand", "flavor", "pack")
TIMEOUT = 30 * 60

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy", "scipy", "pandas")
         .add_local_dir(str(CONJ / "conjoint"), "/root/conjoint"))
app = modal.App("orthant-rfc-t80")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def design():
    from conjoint.cbc.design import Attribute, Design
    from conjoint.cbc.simulate import tutorial_design

    d = tutorial_design()
    att = [a if a.name != "price" else Attribute("price", PRICES, kind="linear") for a in d.attributes]
    return Design(attributes=att, none=True, price="price", meta=d.meta)


def rbf(p, s, l):
    return s ** 2 * np.exp(-(p[..., :, None] - p[..., None, :]) ** 2 / (2 * l ** 2))


def make_data(rng, truth_kind, N, T, J=3):
    """-> CbcData. truth_kind "lin": tutorial truth; "gp": plus a GP price curve per respondent."""
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.simulate import error_cov, random_tasks, tutorial_truth

    d, t = design(), tutorial_truth()
    prof = random_tasks(rng, d, N, T, J)
    X = d.code(prof)
    beta = np.asarray(t.b) + np.asarray(t.sd) * rng.standard_normal((N, d.n_params))
    Lc = np.linalg.cholesky(error_cov(d, t, prof))
    U = np.einsum("ntjp,np->ntj", X, beta) + (Lc @ rng.standard_normal(Lc.shape[:-1] + (1,)))[..., 0]
    if truth_kind == "gp":
        K6 = rbf(np.asarray(PRICES), **GP_TRUTH) + 1e-9 * np.eye(len(PRICES))
        g = rng.standard_normal((N, len(PRICES))) @ np.linalg.cholesky(K6).T          # (N, 6) curve per person
        lv = prof[..., [a.name for a in d.attributes].index("price")]                  # (N, T, J)
        U[..., :J] += np.take_along_axis(g[:, None, :].repeat(T, 1), lv, 2)
    return CbcData(d, prof, U.argmax(-1), np.arange(N))


# ---------------------------------------------------------------------------
# Likelihood with the price kernel
# ---------------------------------------------------------------------------
def diff_mats(data):
    """Stacked differencing (N, T K, T J'), price of each alternative (N, T J') and product mask (N, T J')."""
    X = data.X
    N, T, J1, _ = X.shape
    K, J = J1 - 1, J1 - 1 if data.design.none else J1
    y = data.y_fit
    oth = np.array([[k for k in range(J1) if k != c] for c in range(J1)])[y]
    Md = np.zeros((N, T, K, J1))
    np.put_along_axis(Md, oth[..., None], -1.0, axis=3)
    np.put_along_axis(Md, np.broadcast_to(y[:, :, None, None], (N, T, K, 1)), 1.0, axis=3)
    D = np.zeros((N, T, K, T, J1))
    for t in range(T):
        D[:, t, :, t, :] = Md[:, t]
    names = [a.name for a in data.design.attributes]
    lv = data.profiles[..., names.index("price")]
    pv = np.zeros((N, T, J1))
    pv[..., :J] = np.asarray(PRICES)[lv]
    pm = np.zeros((N, T, J1))
    pm[..., :J] = 1.0
    return D.reshape(N, T * K, T * J1), pv.reshape(N, -1), pm.reshape(N, -1)


def make_lik(data, spec, kernel):
    from conjoint.cbc import mnp

    Xd, G, pad = mnp.panel_arrays(data, spec.shares, with_pad=True)
    if not kernel:
        return mnp.PanelLik(Xd, G, spec, pad=pad)
    return KernLik(Xd, G, spec, pad, *diff_mats(data))


def _kernel_cls():
    from conjoint.cbc import mnp

    class KernLik(mnp.PanelLik):
        def __init__(self, Xd, G, spec, pad, D, pv, pm):
            import torch

            super().__init__(Xd, G, spec, pad=pad)
            self.D = torch.as_tensor(D, dtype=self.dt)
            self.pv = torch.as_tensor(pv, dtype=self.dt)
            self.pm = torch.as_tensor(pm, dtype=self.dt)
            self.nc = len(mnp.theta_start(self.P, spec))

        def moments(self, th, r):
            import torch

            eta, cov = mnp.panel_moments(th[:self.nc], self.Xd[r], self.G[:, r], self.spec)
            s2, l = torch.exp(2 * th[self.nc]), torch.exp(th[self.nc + 1])
            p, m = self.pv[r], self.pm[r]
            Kp = s2 * torch.exp(-(p[:, :, None] - p[:, None, :]) ** 2 / (2 * l ** 2)) * m[:, :, None] * m[:, None, :]
            D = self.D[r]
            return eta, cov + D @ Kp @ D.transpose(1, 2)

        def set_order(self, th):
            import torch

            th = torch.as_tensor(np.asarray(th), dtype=self.dt)
            with torch.no_grad():
                self.perm = torch.cat([mnp.genz_order(*self.moments(th, slice(lo, lo + self.chunk)))
                                       for lo in range(0, self.N, self.chunk)])

        def _chunk_ll(self, th, r):
            import torch

            eta, cov = self.moments(th, r)
            if self.perm is not None:
                eta, cov = mnp.permute(eta, cov, self.perm[r])
            L = torch.linalg.cholesky(cov)
            w = torch.remainder(self.base[None] + self.shift[r][:, None], 1.0).to(self.dt)
            lw = mnp.ghk(eta[:, None, :], L, w[..., :self.d - 1])
            return torch.logsumexp(lw, 1) - math.log(self.spec.M)

    return KernLik


def KernLik(*a, **k):
    return _kernel_cls()(*a, **k)


KBOUNDS = [(math.log(0.02), math.log(3.0)), (math.log(0.1), math.log(3.0))]


def fit_both(train, spec):
    from conjoint.cbc import mnp

    P = train.design.n_params
    out = {}
    lik = make_lik(train, spec, False)
    r = mnp.fit(lik, mnp.theta_start(P, spec))
    out["L"] = dict(theta=r["theta"], ll=float(r["ll"]), sec=r["seconds"], conv=r["converged"])
    log(f"L: ll {r['ll']:.1f} ({r['seconds']:.0f} s)")
    likk = make_lik(train, spec, True)
    th0 = np.r_[r["theta"], math.log(0.3), math.log(0.5)]
    rk = mnp.fit(likk, th0, bounds=mnp.theta_bounds(P, spec) + KBOUNDS)
    out["K"] = dict(theta=rk["theta"], ll=float(rk["ll"]), sec=rk["seconds"], conv=rk["converged"],
                    s=math.exp(rk["theta"][-2]), l=math.exp(rk["theta"][-1]))
    log(f"K: ll {rk['ll']:.1f} s {out['K']['s']:.3f} l {out['K']['l']:.3f} ({rk['seconds']:.0f} s)")
    return out


def holdout_ll(test, spec, fits):
    res = {}
    for name, f in fits.items():
        lik = make_lik(test, spec, name == "K")
        lik.set_order(f["theta"])
        res[name] = lik(f["theta"], grad=False)[0]
    return res


# ---------------------------------------------------------------------------
# Scenario: product A's share at each of its 6 prices (B, C fixed at 2.09, plus none)
# ---------------------------------------------------------------------------
SCEN = np.array([[0, 1, 0, 0], [1, 2, 1, 2], [2, 0, 0, 2]])   # brand, flavor, pack, price level (A, B, C)


def scen_profiles(k):
    p = SCEN.copy()
    p[0, 3] = k
    p[1, 3] = p[2, 3] = 2
    return p[None, None]


def shares_model(d, theta, spec, kern, rng, R=200_000):
    """Share of product A at each price under fitted (or true) parameters, by simulating R shoppers."""
    import torch

    from conjoint.cbc import mnp
    from conjoint.cbc.simulate import TVAR

    P = d.n_params
    nc = len(mnp.theta_start(P, spec))
    b, L, s2 = mnp.unpack(torch.as_tensor(theta[:nc]), P, spec)
    b, L, s2 = b.numpy(), L.numpy(), s2.numpy()
    beta = b + rng.standard_normal((R, P)) @ L.T
    if kern is not None:
        K6 = rbf(np.asarray(PRICES), *kern) + 1e-9 * np.eye(6)
        g = rng.standard_normal((R, 6)) @ np.linalg.cholesky(K6).T
    out = []
    for k in range(6):
        prof = scen_profiles(k)
        X = d.code(prof)[0, 0]                                           # (J', P)
        S = np.einsum("a,aij->ij", s2, mnp.share_mats(d, prof, spec.shares)[:, 0, 0])
        S[-1, -1] = TVAR
        e = rng.standard_normal((R, X.shape[0])) @ np.linalg.cholesky(S).T
        U = beta @ X.T + e
        if kern is not None:
            U[:, :3] += g[:, prof[0, 0, :, 3]]
        out.append(float((U.argmax(1) == 0).mean()))
    return out


def true_theta(spec):
    from conjoint.cbc import mnp
    from conjoint.cbc.simulate import tutorial_truth

    return mnp.theta_from_truth(tutorial_truth(), 9, spec)


# ---------------------------------------------------------------------------
# One replicate
# ---------------------------------------------------------------------------
def replicate(truth_kind, seed, N=300, T=10, M=256, threads=4):
    import torch

    from conjoint.cbc import mnp

    torch.set_num_threads(threads)
    rng = np.random.default_rng(80_000 + seed + (0 if truth_kind == "lin" else 1000))
    train, test = make_data(rng, truth_kind, N, T), make_data(rng, truth_kind, N, T)
    spec = mnp.MnpSpec(taste="diagonal", shares=SHARES, M=M, seed=seed)
    fits = fit_both(train, spec)
    ho = holdout_ll(test, spec, fits)
    diff = ho["K"] - ho["L"]
    d = train.design
    tk = (GP_TRUTH["s"], GP_TRUTH["l"]) if truth_kind == "gp" else None
    srng = np.random.default_rng(seed)
    sh = dict(truth=shares_model(d, true_theta(spec), spec, tk, srng),
              L=shares_model(d, fits["L"]["theta"], spec, None, srng),
              K=shares_model(d, fits["K"]["theta"], spec, (fits["K"]["s"], fits["K"]["l"]), srng))
    res = dict(truth=truth_kind, seed=seed, N=N, T=T, M=M,
               ll_in=dict(L=fits["L"]["ll"], K=fits["K"]["ll"]),
               ll_out=dict(L=float(ho["L"].sum()), K=float(ho["K"].sum())),
               ll_out_diff=dict(sum=float(diff.sum()), mean=float(diff.mean()), se=float(diff.std(ddof=1) / math.sqrt(N))),
               s=fits["K"]["s"], l=fits["K"]["l"],
               conv=dict(L=fits["L"]["conv"], K=fits["K"]["conv"]),
               sec=dict(L=fits["L"]["sec"], K=fits["K"]["sec"]),
               shares=sh,
               share_mae=dict(L=float(np.mean(np.abs(np.subtract(sh["L"], sh["truth"])))),
                              K=float(np.mean(np.abs(np.subtract(sh["K"], sh["truth"]))))))
    return res


@app.function(image=image, cpu=4, memory=4096, timeout=TIMEOUT)
def remote(truth_kind, seed):
    return replicate(truth_kind, seed)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def check():
    """Tiny: K with s -> 0 matches L; gradient of the kernel terms by finite differences; one small replicate."""
    import torch

    from conjoint.cbc import mnp

    rng = np.random.default_rng(1)
    data = make_data(rng, "gp", 8, 3)
    spec = mnp.MnpSpec(taste="diagonal", shares=SHARES, M=128)
    th = true_theta(spec)
    a, b = make_lik(data, spec, False), make_lik(data, spec, True)
    a.set_order(th)
    thk = np.r_[th, math.log(1e-6), 0.0]
    b.set_order(thk)
    la, lb = a(th, grad=False)[0], b(thk, grad=False)[0]
    log(f"s->0: max |ll_K - ll_L| = {np.abs(la - lb).max():.2e}")
    thk = np.r_[th, math.log(0.5), math.log(0.4)]
    b.set_order(thk)
    _, g = b(thk)
    h, fd = 1e-5, []
    for i in (-2, -1):
        e = np.zeros_like(thk)
        e[i] = h
        fd.append((b(thk + e, grad=False)[0].sum() - b(thk - e, grad=False)[0].sum()) / (2 * h))
    log(f"grad kernel terms: autograd {g[-2:]}, finite diff {np.array(fd)}")
    t0 = time.time()
    res = replicate("gp", 0, N=40, T=4, M=64, threads=1)
    log(f"small replicate {time.time() - t0:.0f} s: s {res['s']:.2f} l {res['l']:.2f}, "
        f"held-out diff {res['ll_out_diff']['mean']:.3f} (SE {res['ll_out_diff']['se']:.3f})")
    del torch


def run(seeds):
    OUT.mkdir(exist_ok=True)
    jobs = [(k, s) for k in ("lin", "gp") for s in seeds]
    results = []
    with modal.enable_output(), app.run():
        for (k, s), r in zip(jobs, remote.starmap(jobs, return_exceptions=True)):
            if isinstance(r, Exception):
                log(f"{k} seed {s}: FAILED {r!r}")
                continue
            log(f"{k} seed {s}: held-out K - L {r['ll_out_diff']['sum']:+.1f} nats "
                f"(per resp {r['ll_out_diff']['mean']:+.3f}, SE {r['ll_out_diff']['se']:.3f}); "
                f"s {r['s']:.2f} l {r['l']:.2f}; share MAE L {r['share_mae']['L']:.4f} K {r['share_mae']['K']:.4f}")
            results.append(r)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        check()
    elif cmd == "run":
        seeds = [int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split(",")] if "--seeds" in sys.argv else [0, 1, 2]
        run(seeds)
