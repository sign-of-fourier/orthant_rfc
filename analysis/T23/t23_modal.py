"""T23 GPU fits on Modal: mixed logit (simulated ML) and MVP (mixed MNP with crossed error components, GHK).

    python analysis/T23/t23_modal.py smoke      # 1,000 training shelves, M = 1,024 (cost quoted first)
    python analysis/T23/t23_modal.py full       # all 9,056 training shelves; holdout log P per shelf

Both models: utility = X (b + w * z), z ~ N(0, I) on the RANDOM features (sd fixed at 0 on the others).
MVP adds normal errors: for each band (star level, chain status, location tertile, price tertile within the shelf)
a component shared by the shelf's hotels at the same level, plus an iid component; total error variance fixed at
pi^2 / 6 (logit scale), the shares free. Shelves have 5-38 hotels; a shelf's booking is one orthant of the
differences chosen - other (up to 37 dims), padded to 37 with independent certain constraints.
Mixed logit: R = 500 scrambled-Sobol normal draws per shelf.
"""
import json
import math
import sys
import time
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy", "scipy")
app = modal.App("orthant-rfc-t23")
T_VAR = math.pi ** 2 / 6
PAD_MU = 30.0


def _setup(X, mask, band, y, rnd, dev):
    import torch
    f64 = torch.float64
    X = torch.as_tensor(X, dtype=f64, device=dev)
    mask = torch.as_tensor(mask, device=dev)
    band = torch.as_tensor(band.astype(np.int64), device=dev)
    y = torch.as_tensor(y.astype(np.int64), device=dev)
    n, J, P = X.shape
    # D (n, J-1, J): +1 on the chosen slot, -1 on each other slot; rows for padded slots are zero
    others = torch.stack([torch.cat([torch.arange(J, device=dev)[:c], torch.arange(J, device=dev)[c + 1:]])
                          for c in y.tolist()])                                           # (n, J-1)
    D = torch.zeros(n, J - 1, J, dtype=f64, device=dev)
    D.scatter_(2, others[..., None], -1.0)
    D[torch.arange(n), :, y] = 1.0
    real = torch.gather(mask, 1, others)                                                   # (n, J-1)
    D = D * real[..., None]
    S = torch.stack([(band[:, :, a, None] == band[:, None, :, a]) & mask[:, :, None] & mask[:, None, :]
                     for a in range(band.shape[2])], 1).to(f64)                            # (n, A, J, J)
    return dict(X=X, mask=mask, D=D, real=real, S=S, y=y, rnd=torch.as_tensor(rnd, device=dev))


def _err_shares(u):
    import torch
    p = torch.softmax(torch.cat([u, torch.zeros_like(u[:1])]), 0)
    return T_VAR * (p * (1 - 1e-5) + 1e-5 / len(p))


def mvp_logp(th, d, lo, hi, wdraw, P, nr, A):
    """log P(booking) per shelf in [lo, hi) by GHK; wdraw (hi - lo, M, J - 2) uniforms."""
    import torch
    from torch.special import log_ndtr, ndtri
    X, D, real, S = d["X"][lo:hi], d["D"][lo:hi], d["real"][lo:hi], d["S"][lo:hi]
    b = th[:P]
    sd = torch.zeros(P, dtype=th.dtype, device=th.device)
    sd = sd.index_put((d["rnd"],), th[P:P + nr].exp())
    s2 = _err_shares(th[P + nr:])                                                          # (A + 1,)
    V = X @ b                                                                              # (n, J)
    Xs = X * sd                                                                            # taste cov X W X'
    Sig = Xs @ Xs.transpose(1, 2) + torch.einsum("a,najk->njk", s2[:A], S)
    Sig = Sig + s2[A] * torch.diag_embed(d["mask"][lo:hi].to(th.dtype))
    mu = torch.einsum("nkj,nj->nk", D, V)
    C = D @ Sig @ D.transpose(1, 2)
    eye = torch.eye(C.shape[1], dtype=th.dtype, device=th.device)
    pad = (~real).to(th.dtype)
    C = C + torch.diag_embed(pad)                                                          # padded: N(0, 1)
    mu = mu + PAD_MU * pad
    # GHK on P(mu + e >= 0) = P(-e <= mu): lower orthant of N(0, C) at mu
    L = torch.linalg.cholesky(C + 1e-9 * eye)
    n, K = mu.shape
    M = wdraw.shape[1]
    logp = mu.new_zeros(n, M)
    us = []
    tiny, one = torch.finfo(th.dtype).tiny, 1 - torch.finfo(th.dtype).eps
    for j in range(K):
        c = mu[:, j, None]
        for k in range(j):
            c = c + L[:, j, k, None] * us[k]
        lp = log_ndtr(c / L[:, j, j, None])
        logp = logp + lp
        if j < K - 1:
            us.append(-ndtri((wdraw[:, :, j] * lp.exp()).clamp(tiny, one)))
    return torch.logsumexp(logp, 1) - math.log(M)


def mxl_logp(th, d, lo, hi, z, P, nr):
    """log P(booking) per shelf by simulated mixed logit; z (R, nr) normal draws shared by all shelves."""
    import torch
    X, mask, y = d["X"][lo:hi], d["mask"][lo:hi], d["y"][lo:hi]
    b = th[:P]
    sd = th[P:P + nr].exp()
    V = X @ b                                                                              # (n, J)
    dV = torch.einsum("njr,mr->nmj", X[:, :, d["rnd"]] * sd, z)                            # (n, R, J)
    U = (V[:, None, :] + dV).masked_fill(~mask[:, None, :], -torch.inf)
    lp = U.log_softmax(-1).gather(2, y[:, None, None].expand(-1, z.shape[0], 1))[..., 0]   # (n, R)
    return torch.logsumexp(lp, 1) - math.log(z.shape[0])


def _draws(n, K, M, seed, dev):
    import torch
    sob = torch.quasirandom.SobolEngine(K, scramble=True, seed=seed).draw(M, dtype=torch.float64).to(dev)
    shift = torch.rand(n, 1, K, generator=torch.Generator(device=dev).manual_seed(seed + 1), dtype=torch.float64,
                       device=dev)
    return lambda lo, hi: torch.remainder(sob[None] + shift[lo:hi], 1.0)


@app.function(image=image, gpu="L4", timeout=3 * 3600, retries=0)
def fit(model, tr, ho, th0, M, seed, chunk, max_iter=300):
    """model 'mvp' or 'mxl'. tr / ho: dicts of numpy arrays (X, mask, band, y, rnd). Returns theta, nll, time and
    the holdout log P per shelf."""
    import torch
    dev = torch.device("cuda")
    P = tr["X"].shape[2]
    nr = len(tr["rnd"])
    A = tr["band"].shape[2]
    d = _setup(tr["X"], tr["mask"], tr["band"], tr["y"], tr["rnd"], dev)
    n = len(tr["y"])
    if model == "mvp":
        w = _draws(n, tr["X"].shape[1] - 2, M, seed, dev)
        f = lambda th, lo, hi: mvp_logp(th, d, lo, hi, w(lo, hi), P, nr, A)  # noqa: E731
    else:
        z = torch.distributions.Normal(0, 1).icdf(
            torch.quasirandom.SobolEngine(nr, scramble=True, seed=seed).draw(M, dtype=torch.float64).clamp(1e-10, 1 - 1e-10)).to(dev)
        f = lambda th, lo, hi: mxl_logp(th, d, lo, hi, z, P, nr)  # noqa: E731
    theta = torch.as_tensor(th0, dtype=torch.float64, device=dev).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=max_iter, history_size=20, tolerance_grad=1e-6,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")
    nev = [0]

    def closure():
        opt.zero_grad()
        tot = 0.0
        for lo in range(0, n, chunk):
            l = -f(theta, lo, min(n, lo + chunk)).sum() / n
            l.backward()
            tot += l.item()
        nev[0] += 1
        return torch.tensor(tot)
    t0 = time.time()
    opt.step(closure)
    nll = closure().item() * n
    t_fit = time.time() - t0
    out = dict(model=model, theta=theta.detach().cpu().numpy().tolist(), nll=nll, n=n, M=M, n_evals=nev[0],
               n_iter=int(opt.state[opt._params[0]]["n_iter"]), grad_max=float(theta.grad.abs().max() * n),
               seconds_fit=t_fit, gpu=torch.cuda.get_device_name())
    if ho is not None:
        t0 = time.time()
        dh = _setup(ho["X"], ho["mask"], ho["band"], ho["y"], ho["rnd"], dev)
        nh = len(ho["y"])
        with torch.no_grad():
            th = theta.detach()
            if model == "mvp":
                wh = _draws(nh, ho["X"].shape[1] - 2, 4 * M, seed + 7, dev)
                lp = torch.cat([mvp_logp(th, dh, lo, min(nh, lo + chunk // 4), wh(lo, min(nh, lo + chunk // 4)), P, nr, A)
                                for lo in range(0, nh, chunk // 4)])
            else:
                lp = torch.cat([mxl_logp(th, dh, lo, min(nh, lo + chunk), z, P, nr) for lo in range(0, nh, chunk)])
        out["holdout_logp"] = lp.cpu().numpy().tolist()
        out["seconds_holdout"] = time.time() - t0
    return out


def arrays(split, n=None, seed=23):
    sys.path.insert(0, str(HERE))
    import t23
    A = t23.load()
    idx = np.where(A["split"] == split)[0]
    if n is not None:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))
    rnd = np.array([t23.FEAT.index(f) for f in t23.RANDOM])
    return {k: A[k][idx] for k in ("X", "mask", "band", "y")} | {"rnd": rnd}, t23


def main():
    mode = sys.argv[1]
    tr, t23 = arrays(0, 1000 if mode == "smoke" else None)
    ho, _ = arrays(2, 500 if mode == "smoke" else None)
    loc = json.loads((t23.OUT / "local.json").read_text())
    nr, A = len(tr["rnd"]), tr["band"].shape[2]
    th_mxl = np.r_[loc["mnl"], np.full(nr, np.log(.3))]
    th_mvp = np.r_[loc["mnl"], np.full(nr, np.log(.3)), np.zeros(A)]
    M = 1024 if mode == "smoke" else 2048
    jobs = [("mxl", tr, ho, th_mxl, 500, 2301, 2048), ("mvp", tr, ho, th_mvp, M, 2302, 256)]
    with app.run():
        for r in fit.starmap(jobs, order_outputs=False, return_exceptions=True, wrap_returned_exceptions=False):
            if isinstance(r, Exception):
                print(f"FAILED: {r!r}"[:800], flush=True)
                continue
            (t23.OUT / f"{r['model']}_{mode}.json").write_text(json.dumps(r))
            print(f"{r['model']}: nll {r['nll']:.1f} (n {r['n']}), {r['n_iter']} iters / {r['n_evals']} evals, "
                  f"fit {r['seconds_fit']:.0f} s, holdout {r.get('seconds_holdout', 0):.0f} s, grad {r['grad_max']:.2e}, "
                  f"{r['gpu']}", flush=True)


if __name__ == "__main__":
    main()
