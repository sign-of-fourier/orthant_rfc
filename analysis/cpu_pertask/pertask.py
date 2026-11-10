"""CPU per-task CBC fit (docs/TIERS.md "Basic's value"): one (J-1)-dim orthant per task instead of one T(J-1)-dim
orthant per respondent; tastes folded into each task's covariance (composite likelihood, sandwich clustered by
respondent). Same parameters and spec as the product's panel fit.

    python pertask.py bench      # per-row accuracy and time at d = 12: GHK vs the engine vs OVUS (at the GPU fit)
    python pertask.py fit N      # per-task GHK fit on N showcase respondents, CPU; compare with the GPU panel fit
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/projects/boaz/modal")
from conjoint.cbc import mnp  # noqa: E402
from conjoint.cbc.data import CbcData  # noqa: E402
from conjoint.cbc.simulator import Simulator  # noqa: E402

HERE = Path(__file__).parent
INP = HERE / "inputs"
SHOW = INP


def data(N=None):
    D = CbcData.from_files(SHOW / "responses.csv", SHOW / "design.json")
    if N:
        D = D.subset(np.arange(N)) if hasattr(D, "subset") else D
    Df, _, _ = D.split_last()
    return D, Df


class TaskLik:
    """PanelLik's interface (ll per respondent, gradient of the total), per-task orthants."""

    def __init__(self, Df, spec, n_resp=None):
        Xd, G, pad = mnp.panel_arrays(Df, spec.shares, with_pad=True)
        if n_resp:
            Xd, G, pad = Xd[:n_resp], G[:, :n_resp], pad[:n_resp]
        if pad.any():
            raise SystemExit("padding not handled in this probe")
        self.spec, self.dt = spec, getattr(torch, spec.dtype)
        N, T, K, P = Xd.shape
        self.N, self.T, self.K, self.P, self.d = N, T, K, P, K
        self.Xd = torch.as_tensor(Xd, dtype=self.dt)
        self.G = torch.as_tensor(G, dtype=self.dt)
        self.base = torch.quasirandom.SobolEngine(K - 1, scramble=True, seed=spec.seed).draw(spec.M, dtype=torch.float64)
        g = torch.Generator().manual_seed(spec.seed + 1)
        self.shift = torch.rand((N, T, K - 1), generator=g, dtype=torch.float64)
        self.perm = None
        self.chunk = max(1, int(spec.budget_mb * 2 ** 20 // (600 * spec.M * K * T)))

    def moments(self, th, r):
        n = self.Xd[r].shape[0]
        b, L, s2 = mnp.unpack(th.expand(n, -1) if th.dim() == 1 else th, self.P, self.spec)
        Z = self.Xd[r]                                                     # (n, T, K, P)
        eta = (Z * b[:, None, None]).sum(-1)                               # (n, T, K)
        cov = torch.einsum("na,antij->ntij", s2, self.G[:, r])
        if L is not None:
            ZL = Z @ L[:, None]
            cov = cov + ZL @ ZL.transpose(-1, -2)
        return eta.reshape(-1, self.K), cov.reshape(-1, self.K, self.K)

    def set_order(self, th):
        th = torch.as_tensor(th, dtype=self.dt)
        with torch.no_grad():
            ps = [mnp.genz_order(*self.moments(th, slice(lo, lo + self.chunk))) for lo in range(0, self.N, self.chunk)]
        self.perm = torch.cat(ps)

    def _ll(self, th, r):
        eta, cov = self.moments(th, r)
        n = eta.shape[0]
        if self.perm is not None:
            lo = r.start * self.T
            eta, cov = mnp.permute(eta, cov, self.perm[lo:lo + n])
        L = torch.linalg.cholesky(cov)
        w = torch.remainder(self.base[None] + self.shift[r].reshape(n, 1, -1), 1.0).to(self.dt)
        lw = mnp.ghk(eta[:, None, :], L, w)
        return (torch.logsumexp(lw, 1) - math.log(self.spec.M)).reshape(-1, self.T).sum(1)   # per respondent

    def __call__(self, th, grad=True):
        th = torch.as_tensor(np.asarray(th), dtype=self.dt).requires_grad_(grad)
        lls, g = [], 0.0
        for lo in range(0, self.N, self.chunk):
            r = slice(lo, min(lo + self.chunk, self.N))
            with torch.set_grad_enabled(grad):
                ll = self._ll(th, r)
                if grad:
                    g = g + torch.autograd.grad(ll.sum(), th)[0]
            lls.append(ll.detach())
        return torch.cat(lls).numpy(), (g.numpy() if grad else None)

    def per_respondent_grad(self, th):
        th = torch.as_tensor(np.asarray(th), dtype=self.dt)
        out = []
        for lo in range(0, self.N, self.chunk):
            r = slice(lo, min(lo + self.chunk, self.N))
            n = r.stop - r.start
            thr = th.detach().repeat(n, 1).requires_grad_(True)
            out.append(torch.autograd.grad(self._ll(thr, r).sum(), thr)[0].detach())
        return torch.cat(out).numpy()


def loose_fit(lik, th0, ftol, t0, max_rounds=2):
    """mnp.fit with a looser relative stop: ftol 3e-6 ~ 0.05 nats in total at N = 1,000."""
    from scipy.optimize import minimize
    n = [0]

    def f(th):
        ll, g = lik(th)
        n[0] += 1
        if n[0] % 20 == 0:
            print(f"  eval {n[0]} ll {ll.sum():.2f} {time.time() - t0:.0f}s", flush=True)
        return -ll.sum() / lik.N, -g / lik.N
    th, prev, nit = np.asarray(th0, float), None, 0
    for rounds in range(1, max_rounds + 1):
        lik.set_order(th)
        r = minimize(f, th, jac=True, method="L-BFGS-B", bounds=mnp.theta_bounds(lik.P, lik.spec),
                     options=dict(maxiter=500, gtol=1e-5, ftol=ftol, maxcor=20))
        th, ll, nit = r.x, -r.fun * lik.N, nit + int(r.nit)
        if prev is not None and abs(ll - prev) < 1.0:
            break
        prev = ll
    return dict(theta=th, ll=ll, n_iter=nit, n_eval=n[0], rounds=rounds)


def gpu_result():
    return json.loads((INP / "gpu_result.json").read_text())


def bench():
    """Per-row probabilities at the GPU fit's estimate: GHK at M = 256 / 1024 vs the engine vs OVUS, ref GHK 16384."""
    import orthant
    res = gpu_result()
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=256)
    _, Df = data()
    lik = TaskLik(Df, spec, n_resp=200)
    th = torch.as_tensor(res["params"]["theta"]["est"], dtype=torch.float64)
    eta, cov = lik.moments(th, slice(0, 200))
    eta_n, cov_n = eta.numpy(), cov.numpy()
    out = {}

    def ghk_p(M, seed=3):
        e, c = mnp.permute(eta, cov, mnp.genz_order(eta, cov))
        w = torch.quasirandom.SobolEngine(lik.K - 1, scramble=True, seed=seed).draw(M, dtype=torch.float64)
        L, out, step = torch.linalg.cholesky(c), [], max(1, 2_000_000 // (M * lik.K))
        for lo in range(0, len(e), step):
            s = slice(lo, lo + step)
            lw = mnp.ghk(e[s, None, :], L[s], w[None].expand(len(e[s]), -1, -1))
            out.append((torch.logsumexp(lw, 1) - math.log(M)).exp())
        return torch.cat(out).numpy()
    t = time.time(); ref = ghk_p(16384); out["ref_s"] = time.time() - t
    arms = {"ghk256": lambda: ghk_p(256, 5), "ghk1024": lambda: ghk_p(1024, 5),
            "engine_o1": lambda: orthant.cdf(eta_n, cov_n, order=1),
            "engine_o2": lambda: orthant.cdf(eta_n, cov_n, order=2),
            "engine_smooth": lambda: orthant.cdf(eta_n, cov_n, order=2, smooth=True),
            "ovus": lambda: orthant.cdf(eta_n, cov_n, ovus=True)}
    for a, f in arms.items():
        t = time.time(); p = f(); s = time.time() - t
        lr = np.log(np.clip(p, 1e-300, None)) - np.log(ref)
        out[a] = dict(ms_per_row=1000 * s / len(p), median_abs_dlogp=float(np.median(np.abs(lr))),
                      p99_abs_dlogp=float(np.percentile(np.abs(lr), 99)), sum_dlogp=float(lr.sum()),
                      nonpositive=int((p <= 0).sum()))
        print(a, {k: round(v, 5) for k, v in out[a].items()}, flush=True)
    out["rows"] = len(ref)
    (HERE / "bench.json").write_text(json.dumps(out, indent=1))


def fit(n_resp, ftol=3e-6):
    res = gpu_result()
    spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=256)
    _, Df = data()
    lik = TaskLik(Df, spec, n_resp=n_resp)
    th0 = np.array(res["params"]["theta"]["est"]) * 0 + mnp.theta_start(Df.design.n_params, spec)
    t = time.time(); lik(th0); one = time.time() - t
    print(f"N={n_resp}: one eval {one:.2f} s", flush=True)
    t0 = time.time()
    f = loose_fit(lik, th0, ftol, t0)
    t_fit = time.time() - t0
    t = time.time(); V, H = mnp.sandwich(lik, f["theta"]); t_se = time.time() - t
    out = dict(N=n_resp, eval_s=one, fit_s=t_fit, se_s=t_se, n_iter=f["n_iter"], n_eval=f["n_eval"], ll=f["ll"],
               theta=f["theta"].tolist(), se=np.sqrt(np.clip(np.diag(V), 0, None)).tolist(),
               gpu_theta=res["params"]["theta"]["est"], gpu_se=np.sqrt(np.diag(np.array(res["params"]["theta"]["cov"]))).tolist(),
               names=mnp.theta_names(Df.design.names, spec))
    (HERE / f"fit_N{n_resp}.json").write_text(json.dumps(out, indent=1))
    return out
    print(f"fit {t_fit:.0f} s ({f['n_iter']} it, {f['n_eval']} evals), SEs {t_se:.0f} s", flush=True)


if __name__ == "__main__":
    {"bench": lambda: bench(), "fit": lambda: fit(int(sys.argv[2]))}[sys.argv[1]]()
