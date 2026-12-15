"""T81 · Price kernel on near-twin diversion: T79's world, 20 of 60 shown, probit vs probit + kernel vs HB logit.

    python analysis/T81/t81.py check                  # box: kernel off = T79 moments; gradient; seconds
    python analysis/T81/t81.py fit --reps 0,1,2       # Modal: H100 fits (kernel; and L on the gp truth), T4 HB
    python analysis/T81/t81.py score --reps 0,1,2     # local: near-twin and all-pair diversion vs truth

World, design, fit and metric as T79 at k = 20 (TEST.md there). Arms:
  L  = T79's per-task probit (asc + price tastes, variance shares mfr / sub / cell / product).
  K  = L + s^2 exp(-(p - p')^2 / 2 l^2) over the shown SKUs' prices in each task's covariance (2 parameters).
  HB = T79's HB logit sampler.
Truths: stress = T79's (L's family; reuses T79's k = 20 data, L and HB fits); stress+gp = the same draws plus a
per-respondent price curve g_n ~ GP(0, s^2 RBF(l)), s = 0.8, l = $0.30, the same across the respondent's tasks.
Prices sit in size bands, so the curve links same-band SKUs across manufacturers: substitution the shares lack.
Max cost: 9 H100 fits x 10 min cap ($5.93) + 3 T4 HB x 20 min cap ($0.59) = $6.52, enforced by the timeouts.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
for t in ("T29", "T31", "T79"):
    sys.path.insert(0, str(ROOT / "analysis" / t))
try:
    import t29 as T  # noqa: E402
    import t31 as T31  # noqa: E402
    import t79 as T79  # noqa: E402
except ModuleNotFoundError:      # inside Modal containers
    T = T31 = T79 = None
TVAR = np.pi ** 2 / 6
GHK_M = 1024
K_SHOWN = 20
GP = dict(s=0.8, l=0.30)
FIT_TIMEOUT = 10 * 60
HB_TIMEOUT = 20 * 60
KB0 = [math.log(0.3), math.log(0.5)]                 # kernel start: s, l

gpu_image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy")
             .add_local_file(ROOT / "analysis" / "T18" / "t18.py", "/root/t18.py"))
app = modal.App("orthant-rfc-t81")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rbf(p, q, s, l):
    return s ** 2 * np.exp(-(p[..., :, None] - q[..., None, :]) ** 2 / (2 * l ** 2))


# ---------------------------------------------------------------------------
# Data: T79's k = 20 draws; the gp truth adds g_n(price) to the same utilities
# ---------------------------------------------------------------------------
def make_data(truth, rep):
    if truth == "stress":
        return T79.make_data(rep, K_SHOWN)
    w = T79.world()
    b, sd = T79.load_truth()
    J, k = w["J"], K_SHOWN
    shares = T.TRUTHS["stress"]
    r_data, r_hb = [np.random.default_rng(s) for s in np.random.SeedSequence([T.SEED, 79, rep, k]).spawn(2)]
    beta = b + sd * r_data.standard_normal((T.N, J + 1))                  # same draws, same order as T79
    sh = np.argsort(r_data.random((T.N, T.T, J)), 2)[..., :k]
    sh.sort(2)
    prices_full = w["price"] * T.MULT[r_data.integers(0, 5, (T.N, T.T, J))]
    V = beta[:, None, :J] + beta[:, None, J:] * prices_full
    sdv = np.sqrt(TVAR * np.asarray(shares))
    e = sdv[3] * r_data.standard_normal((T.N, T.T, J))
    for a in range(3):
        e += sdv[a] * r_data.standard_normal((T.N, T.T, w["levels"][:, a].max() + 1))[..., w["levels"][:, a]]
    U = np.take_along_axis(V + e, sh, 2)
    pr = np.take_along_axis(prices_full, sh, 2)
    r_gp = np.random.default_rng([T.SEED, 81, rep])
    grid, inv = np.unique(np.round(pr, 6), return_inverse=True)            # every price shown to anyone
    Lg = np.linalg.cholesky(rbf(grid, grid, **GP) + 1e-6 * np.eye(len(grid)))
    g = r_gp.standard_normal((T.N, len(grid))) @ Lg.T                       # (N, n_prices) one curve per person
    U = U + np.take_along_axis(g, inv.reshape(T.N, -1), 1).reshape(U.shape)
    U = np.concatenate([U, np.sqrt(TVAR) * r_data.standard_normal((T.N, T.T, 1))], 2)
    return dict(sh=sh.astype(np.int64), prices=pr.astype(np.float32), y=U.argmax(2).astype(np.int64),
                levels=w["levels"], hb_seed=int(r_hb.integers(2 ** 31)) + 81, J=J)


# ---------------------------------------------------------------------------
# Moments: T79's moments_sub plus the price kernel (theta = T31 layout + [log s, log l])
# ---------------------------------------------------------------------------
def moments_k(th, pr, sh, y, S_lv, J):
    import torch

    n, k = pr.shape
    K1 = J + 1
    base = 2 * K1 + 3
    b, sd = th[:K1], th[K1:2 * K1].exp()
    u = th[2 * K1:base]
    p = torch.softmax(torch.cat([u, torch.zeros_like(u[:1])]), 0)
    s2 = TVAR * (p * (1 - 4e-6) + 1e-6)
    Om0 = torch.einsum("a,aij->ij", s2, S_lv)
    Om0[J, J] = TVAR
    idx = torch.cat([sh, torch.full((n, 1), J, device=sh.device, dtype=sh.dtype)], 1)
    Om = Om0[idx[:, :, None], idx[:, None, :]]
    z1 = torch.zeros(n, 1, dtype=th.dtype, device=th.device)
    q = torch.cat([pr, z1], 1)
    mu = torch.cat([b[sh] + b[J] * pr, z1], 1)
    Om = Om + torch.diag_embed(torch.cat([sd[sh] ** 2, z1], 1)) + (sd[J] ** 2) * q[:, :, None] * q[:, None, :]
    if th.shape[0] > base:                                                 # price kernel over the shown SKUs
        ks2, kl = (2 * th[base]).exp(), th[base + 1].exp()
        m = torch.cat([torch.ones_like(pr), z1], 1)
        Om = Om + ks2 * torch.exp(-(q[:, :, None] - q[:, None, :]) ** 2 / (2 * kl ** 2)) * m[:, :, None] * m[:, None, :]
    k1 = k + 1
    ar = torch.arange(k1, device=pr.device)
    oth = torch.stack([torch.cat([ar[:c], ar[c + 1:]]) for c in range(k1)])[y]
    rows = torch.arange(n, device=pr.device)
    Oco = Om[rows, y].gather(1, oth)
    Ooo = Om.gather(1, oth[:, :, None].expand(-1, -1, k1)).gather(2, oth[:, None, :].expand(-1, k, -1))
    cov = Ooo - Oco[:, :, None] - Oco[:, None, :] + Om[rows, y, y][:, None, None]
    eta = mu[rows, y][:, None] - mu.gather(1, oth)
    return eta, cov


def nll_fn(th0, pr, sh, y, S_lv, J, M, dev):
    """-> (nll_grad(theta) for the mean, n). T79's fit_sub internals with moments_k."""
    import torch

    sys.path.insert(0, "/root")
    import t18

    pr_t = torch.as_tensor(pr, dtype=torch.float64, device=dev)
    sh_t = torch.as_tensor(sh, device=dev)
    y_t = torch.as_tensor(y, device=dev)
    S_t = torch.as_tensor(S_lv, dtype=torch.float64, device=dev)
    n, k = pr.shape
    with torch.no_grad():
        e0, c0 = moments_k(torch.as_tensor(th0, dtype=torch.float64, device=dev), pr_t, sh_t, y_t, S_t, J)
        perm = t18.genz_order(e0, c0)
    base = torch.quasirandom.SobolEngine(k - 1, scramble=True, seed=7).draw(M, dtype=torch.float64).to(dev)
    shf = torch.rand((n, k - 1), generator=torch.Generator().manual_seed(8), dtype=torch.float64).to(dev)
    ch = max(1, int(2 ** 33 // (M * k * 8 * 8)))

    def nll_grad(th, grad=True):
        th = th.detach().clone().requires_grad_(grad)
        tot, g = 0.0, torch.zeros_like(th)
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            with torch.set_grad_enabled(grad):
                e, c = moments_k(th, pr_t[lo:hi], sh_t[lo:hi], y_t[lo:hi], S_t, J)
                e, c = t18.permute(e, c, perm[lo:hi])
                w = torch.remainder(base[None] + shf[lo:hi, None], 1.0)
                lp = t18.ghk(e[:, None, :], torch.linalg.cholesky(c), w)
                ll = (torch.logsumexp(lp, 1) - np.log(M)).sum()
                if grad:
                    g += torch.autograd.grad(ll, th)[0]
            tot += ll.item()
        return -tot, -g

    return nll_grad, n


@app.function(image=gpu_image, gpu="H100", timeout=FIT_TIMEOUT)
def fit_k(th0, pr, sh, y, S_lv, J, M=GHK_M, max_iter=1000, tol_change=1e-8):
    import torch

    dev = torch.device("cuda")
    nll_grad, n = nll_fn(th0, pr, sh, y, S_lv, J, M, dev)
    theta = torch.tensor(th0, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=max_iter, history_size=20, tolerance_grad=1e-7,
                            tolerance_change=tol_change, line_search_fn="strong_wolfe")
    nev = [0]

    def closure():
        f, g = nll_grad(theta)
        theta.grad = g / n
        nev[0] += 1
        return torch.tensor(f / n, dtype=torch.float64)

    t0 = time.time()
    opt.step(closure)
    torch.cuda.synchronize()
    f, g = nll_grad(theta)
    return dict(theta=theta.detach().cpu().numpy().tolist(), nll=f, grad_max=float(g.abs().max()),
                seconds=time.time() - t0, n_evals=nev[0], n_iter=int(opt.state[opt._params[0]]["n_iter"]))


@app.function(image=gpu_image, gpu="H100", timeout=5 * 60)
def eval_nll(thetas, pr, sh, y, S_lv, J, M=GHK_M):
    """nll at each theta (fixed Genz order from the first)."""
    import torch

    dev = torch.device("cuda")
    f, _ = nll_fn(thetas[0], pr, sh, y, S_lv, J, M, dev)
    return [f(torch.as_tensor(th, dtype=torch.float64, device=dev), False)[0] for th in thetas]


@app.function(image=gpu_image, gpu="T4", timeout=HB_TIMEOUT)
def hb_k(prices, sh, y, J, seed):
    return T79_hb(prices, sh, y, J, seed)


def T79_hb(prices, sh, y, J, seed, iters=20000, keep=10):
    """T79's hb_sub, verbatim (T29's sampler, shown SKUs + none per task)."""
    import torch

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    n, t, k = prices.shape
    P = J + 1
    pr = torch.as_tensor(prices, dtype=torch.float32, device=dev)
    shi = torch.as_tensor(sh, device=dev)
    yy = torch.as_tensor(y, device=dev)

    def loglik(B):
        asc = B[:, None, :J].expand(n, t, J).gather(2, shi)
        V = torch.cat([asc + B[:, None, J:] * pr, torch.zeros(n, t, 1, device=dev)], 2)
        return (V.gather(2, yy[..., None])[..., 0] - torch.logsumexp(V, 2)).sum(1)

    nu = P + 5
    Vp = nu * torch.eye(P, device=dev)
    B = torch.zeros(n, P, device=dev)
    alpha = torch.zeros(P, device=dev)
    D = torch.eye(P, device=dev)
    rho = 0.1
    ll = loglik(B)
    t0 = time.time()
    acc_hist, Bsum, nk = [], torch.zeros(n, P, device=dev), 0
    for it in range(iters):
        L = torch.linalg.cholesky(D)
        Di = torch.cholesky_inverse(L)
        prop = B + rho * torch.randn(n, P, device=dev, generator=g) @ L.T
        llp = loglik(prop)
        dq = lambda x: (((x - alpha) @ Di) * (x - alpha)).sum(1)  # noqa: E731
        logr = llp - ll - 0.5 * (dq(prop) - dq(B))
        acc = torch.log(torch.rand(n, device=dev, generator=g)) < logr
        B = torch.where(acc[:, None], prop, B)
        ll = torch.where(acc, llp, ll)
        a = acc.float().mean().item()
        rho *= 1.1 if a > 0.3 else 0.9
        acc_hist.append(a)
        alpha = B.mean(0) + torch.linalg.cholesky(D / n) @ torch.randn(P, device=dev, generator=g)
        R = B - alpha
        S = Vp + R.T @ R
        W = torch.distributions.Wishart(df=torch.tensor(float(nu + n), device=dev), precision_matrix=S).sample()
        D = torch.cholesky_inverse(torch.linalg.cholesky(W))
        if it % keep == 0 and it >= iters // 2:
            Bsum += B
            nk += 1
    return dict(B=(Bsum / nk).cpu().numpy(), accept=float(np.mean(acc_hist[iters // 2:])),
                seconds=time.time() - t0)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def fpath(truth, arm, rep):
    """L and HB on the stress truth are T79's k = 20 files."""
    if truth == "stress" and arm == "L":
        return T79.OUT / f"fit_k{K_SHOWN}_r{rep}.json"
    if truth == "stress" and arm == "HB":
        return T79.OUT / f"hb_k{K_SHOWN}_r{rep}.npz"
    return OUT / (f"{arm}_{truth}_r{rep}" + (".npz" if arm == "HB" else ".json"))


def run_fit(reps):
    OUT.mkdir(exist_ok=True)
    with modal.enable_output(), app.run():
        calls = {}
        for truth in ("stress", "gp"):
            for rep in reps:
                d = make_data(truth, rep)
                J, n = d["J"], T.N * T.T
                args = (d["prices"].reshape(n, K_SHOWN).astype(np.float64), d["sh"].reshape(n, K_SHOWN),
                        d["y"].reshape(n), T31.level_mats(d["levels"], J), J)
                th0 = T31.theta_start(J, False)
                if not fpath(truth, "L", rep).exists():
                    calls[(truth, "L", rep)] = fit_k.spawn(th0, *args)
                if not fpath(truth, "K", rep).exists():
                    calls[(truth, "K", rep)] = fit_k.spawn(np.r_[th0, KB0], *args)
                if not fpath(truth, "HB", rep).exists():
                    calls[(truth, "HB", rep)] = hb_k.spawn(d["prices"], d["sh"], d["y"], J, d["hb_seed"])
        for (truth, arm, rep), c in calls.items():
            try:
                r = c.get()
            except Exception as ex:
                log(f"{truth} {arm} r{rep} failed: {type(ex).__name__}: {ex}")
                continue
            if arm == "HB":
                np.savez_compressed(fpath(truth, arm, rep), B=r["B"], accept=r["accept"], seconds=r["seconds"])
                log(f"{truth} HB r{rep}: {r['seconds'] / 60:.1f} min, accept {r['accept']:.2f}")
            else:
                fpath(truth, arm, rep).write_text(json.dumps(r))
                extra = ""
                if arm == "K":
                    extra = f", s {math.exp(r['theta'][-2]):.3f} l {math.exp(r['theta'][-1]):.3f}"
                log(f"{truth} {arm} r{rep}: {r['seconds'] / 60:.1f} min, {r['n_iter']} iter, nll {r['nll']:.1f}{extra}")


# ---------------------------------------------------------------------------
# Score: T79's diversion metric; simulator with the price curve for the gp truth and K
# ---------------------------------------------------------------------------
class SimK(T.Sim if T else object):
    def __init__(self, b, sd, shares, levels, price, n, seed, kern=None):
        super().__init__(b, sd, shares, levels, price, n, seed)
        if kern is not None:
            rng = np.random.default_rng(list(seed) + [81])
            Lg = np.linalg.cholesky(rbf(price, price, *kern) + 1e-6 * np.eye(len(price)))
            for lo in range(0, n, 50_000):
                hi = min(lo + 50_000, n)
                self.U[lo:hi, :len(price)] += (rng.standard_normal((hi - lo, len(price))) @ Lg.T).astype(np.float32)


def score(reps, n=200_000):
    w = T79.world()
    J, lv, price = w["J"], w["levels"], w["price"]
    b, sd = T79.load_truth()
    cell = lv[:, 2][:, None] == lv[None, :, 2]
    np.fill_diagonal(cell, False)
    has = cell.any(1)
    band = np.abs(price[:, None] - price[None, :]) < 0.15                  # same price band, other manufacturer
    band &= lv[:, 0][:, None] != lv[None, :, 0]
    hasb = band.any(1)
    rows = {}
    for truth in ("stress", "gp"):
        Dt, _ = T79.div_sim(SimK(b, sd, T.TRUTHS["stress"], lv, price, n, [T.SEED, 79, 0],
                                 kern=(GP["s"], GP["l"]) if truth == "gp" else None), J)
        res = {a: dict(twin=[], band=[], pair=[]) for a in ("L", "K", "HB")}
        for rep in reps:
            try:
                fits = {a: json.loads(fpath(truth, a, rep).read_text()) for a in ("L", "K")}
                B = np.load(fpath(truth, "HB", rep))["B"]
            except FileNotFoundError:
                continue
            Ds = {}
            for a, f in fits.items():
                th = np.array(f["theta"])
                kern = (math.exp(th[-2]), math.exp(th[-1])) if a == "K" else None
                bb, ss, vs = T31.unpack(th[:2 * (J + 1) + 3], J)
                Ds[a], sm = T79.div_sim(SimK(bb, ss, vs, lv, price, n, [T.SEED, 79, 1, rep], kern=kern), J)
                if a == "K":
                    log(f"{truth} r{rep}: K s {kern[0]:.3f} l {kern[1]:.3f}; nll L {fits['L']['nll']:.1f} K {f['nll']:.1f}")
            Ds["HB"], _ = T79.div_logit(B, price, J)
            for a, D in Ds.items():
                res[a]["twin"].append(100 * np.abs((D[:, :J] * cell).sum(1) - (Dt[:, :J] * cell).sum(1))[has])
                res[a]["band"].append(100 * np.abs((D[:, :J] * band).sum(1) - (Dt[:, :J] * band).sum(1))[hasb])
                res[a]["pair"].append((100 * np.abs(D - Dt)).mean(1))
        if not res["L"]["twin"]:
            continue
        rng = np.random.default_rng(0)

        def ci(x):
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
            return [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]

        out = {}
        for m in ("twin", "band", "pair"):
            v = {a: np.concatenate(res[a][m]) for a in res}
            out[m] = {a: round(float(v[a].mean()), 2) for a in v}
            out[m]["L-K"] = [round(float((v["L"] - v["K"]).mean()), 2), ci(v["L"] - v["K"])]
            out[m]["HB-K"] = [round(float((v["HB"] - v["K"]).mean()), 2), ci(v["HB"] - v["K"])]
            log(f"{truth} {m}: error L {out[m]['L']} K {out[m]['K']} HB {out[m]['HB']} pts; "
                f"L - K {out[m]['L-K']}; HB - K {out[m]['HB-K']}")
        out["truth_twin_mean"] = round(float(100 * (Dt[:, :J] * cell).sum(1)[has].mean()), 1)
        out["truth_band_mean"] = round(float(100 * (Dt[:, :J] * band).sum(1)[hasb].mean()), 1)
        rows[truth] = out
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))


def diag(rep):
    """Does the likelihood prefer the true kernel? nll at truth / L fit, kernel on and off (gp truth). Max $0.33."""
    d = make_data("gp", rep)
    J, n = d["J"], T.N * T.T
    args = (d["prices"].reshape(n, K_SHOWN).astype(np.float64), d["sh"].reshape(n, K_SHOWN), d["y"].reshape(n),
            T31.level_mats(d["levels"], J), J)
    thT = T.theta_true("stress")
    L = np.array(json.loads(fpath("gp", "L", rep).read_text())["theta"])
    K = np.array(json.loads(fpath("gp", "K", rep).read_text())["theta"])
    kt, off = [math.log(GP["s"]), math.log(GP["l"])], [math.log(1e-4), 0.0]
    rows = [("truth + true kernel", np.r_[thT, kt]), ("truth, kernel off", np.r_[thT, off]),
            ("L fit", np.r_[L, off]), ("L fit + true kernel", np.r_[L, kt]), ("K fit", K)]
    with modal.enable_output(), app.run():
        v = eval_nll.remote([r[1] for r in rows], *args)
    for (name, _), x in zip(rows, v):
        log(f"r{rep} {name:22s} nll {x:.1f}")


def check():
    """Kernel off reproduces T79's moments; kernel gradient vs finite differences (CPU, 50 tasks)."""
    import torch

    d = make_data("gp", 0)
    J, n = d["J"], 50
    pr = torch.as_tensor(d["prices"].reshape(-1, K_SHOWN)[:n], dtype=torch.float64)
    sh = torch.as_tensor(d["sh"].reshape(-1, K_SHOWN)[:n])
    y = torch.as_tensor(d["y"].reshape(-1)[:n])
    S = torch.as_tensor(T31.level_mats(d["levels"], J), dtype=torch.float64)
    th0 = T31.theta_start(J, False)
    e1, c1 = T79.moments_sub(torch.as_tensor(th0), pr, sh, y, S, J)
    e2, c2 = moments_k(torch.as_tensor(th0), pr, sh, y, S, J)
    log(f"kernel off vs T79: max diff eta {float((e1 - e2).abs().max()):.1e}, cov {float((c1 - c2).abs().max()):.1e}")
    import t18  # noqa: F401  (local path)
    thk = np.r_[th0, KB0]
    f, g = nll_fn(thk, pr.numpy(), sh.numpy(), y.numpy(), S.numpy(), J, 64, torch.device("cpu"))
    _, gr = f(torch.as_tensor(thk))
    h, fd = 1e-5, []
    for i in (-2, -1):
        e = np.zeros_like(thk)
        e[i] = h
        fd.append((f(torch.as_tensor(thk + e), False)[0] - f(torch.as_tensor(thk - e), False)[0]) / (2 * h))
    log(f"kernel grad autograd {gr[-2:].numpy()} finite diff {np.array(fd)}")
    log(f"gp data: none share {(d['y'] == K_SHOWN).mean():.3f}; stress data: "
        f"{(make_data('stress', 0)['y'] == K_SHOWN).mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "fit", "score", "diag"])
    ap.add_argument("--reps", default="0,1,2")
    a = ap.parse_args()
    reps = [int(x) for x in a.reps.split(",")]
    if a.cmd == "check":
        sys.path.insert(0, str(ROOT / "analysis" / "T18"))
        check()
    elif a.cmd == "diag":
        diag(reps[0])
    elif a.cmd == "fit":
        run_fit(reps)
    else:
        score(reps)
