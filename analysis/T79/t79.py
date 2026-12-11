"""T79. Shown-set size at fixed sample: 10 or 20 of 60 SKUs per task; probit vs HB-MNL on diversion (TEST.md).

    python analysis/T79/t79.py fit --k 10,20 --reps 0,1,2     # Modal: per-task probit (H100) + HB-MNL (T4)
    python analysis/T79/t79.py score --k 10,20,60 --reps 0,1,2   # local: diversion vs truth (60 = saved T31 fits)

World: T29/T31's 60 dunnhumby soft-drink SKUs + none, stress truth (variance shares mfr .25 / sub .02 /
cell .23 / product .50; cell = mfr x sub-commodity x size band, the near-twins). N = 1,000, T = 12. Each task shows
k SKUs drawn at random (without replacement, per task) plus none, prices base x {0.8 ... 1.2}. k = 60 is T31's
full-shelf survey (fits reused). Fit: T31's per-task composite likelihood with each choice an orthant over the
k shown others (dimension k). HB-MNL: T29's sampler (20,000 iterations, shared jump size) with unshown SKUs out
of the choice set. Score: full 60-SKU shelf at base prices; for each SKU j, remove it and measure where its share
goes (diversion to each other SKU and none), against the truth (200k-draw first-choice simulation, fixed draws).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
sys.path.insert(0, str(ROOT / "analysis" / "T29"))
sys.path.insert(0, str(ROOT / "analysis" / "T31"))
try:
    import t29 as T  # noqa: E402
    import t31 as T31  # noqa: E402
except ModuleNotFoundError:      # inside Modal containers
    T = T31 = None
TVAR = np.pi ** 2 / 6
GHK_M = 1024
TAG = "stress"
FIT_TIMEOUT = 10 * 60            # per H100 fit (w100 k=10,20: 6 x 10 min x $3.95/h = $3.95; HB 6 x 20 min T4 $1.18; max $5.13)
HB_TIMEOUT = 20 * 60             # per T4 HB: 6 x 20 min x $0.59/h = $1.20

gpu_image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy")
             .add_local_file(ROOT / "analysis" / "T18" / "t18.py", "/root/t18.py"))
app = modal.App("orthant-rfc-t79")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


WORLD = "w60"                     # w60: T29's 60-SKU world; w100: top 100 SKUs (w100.py), same construction
W100 = OUT / "w100"
W100_CLUSTER = None               # set in world(): the decision-1 cluster with the most stores (T29 uses c1, 53)


def world():
    if WORLD == "w60":
        return T.world()
    z = np.load(W100 / "prep.npz", allow_pickle=True)
    mfr, sub, band = z["mfr"].astype(str), z["sub"].astype(str), z["band"]
    lv = np.stack([np.unique(mfr, return_inverse=True)[1], np.unique(sub, return_inverse=True)[1],
                   np.unique(np.char.add(np.char.add(mfr, sub), band.astype(str)), return_inverse=True)[1]], 1)
    return dict(price=z["price"].astype(float), levels=lv, J=len(mfr))


def big_cluster():
    z = np.load(W100 / "prep.npz", allow_pickle=True)
    return int(np.argmax([len(z[f"c{c}_stores"]) for c in range(int(z["k"]))]))


def truth100():
    """T29.truth on the 100-SKU world: LC segment mean / spread of the big cluster, none calibrated to 15%."""
    w = world()
    lc = json.loads((W100 / f"lc_c{big_cluster()}.json").read_text())
    a, wt = np.array(lc["a"]), np.array(lc["w"])
    m = wt @ a
    s = np.sqrt(wt @ (a - m) ** 2)
    asc = m - T.PRICE_B * w["price"]
    rng = np.random.default_rng([T.SEED, 0])
    n = 20000
    zb = rng.standard_normal((n, w["J"] + 1))
    pr = np.broadcast_to(w["price"], (n, 1, w["J"]))

    def none_share(c):
        beta = np.c_[asc + c + s * zb[:, :-1], T.PRICE_B + T.PRICE_W * zb[:, -1]]
        return (T.simulate(np.random.default_rng([T.SEED, 1]), pr, beta, T.TRUTHS["est"], w["levels"])
                == w["J"]).mean()

    lo, hi = -10.0, 10.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if none_share(mid) > T.NONE_SHARE else (lo, mid)
    shift = (lo + hi) / 2
    out = dict(b=np.r_[asc + shift, T.PRICE_B].tolist(), w=np.r_[s, T.PRICE_W].tolist(),
               none_share=float(none_share(shift)), cluster=big_cluster())
    (W100 / "truth.json").write_text(json.dumps(out, indent=1))
    log(f"w100 truth: cluster {out['cluster']}, none {out['none_share']:.3f}, taste sd median {np.median(s):.2f}")


def load_truth():
    if WORLD == "w60":
        return T.load_truth()
    if not (W100 / "truth.json").exists():
        truth100()
    t = json.loads((W100 / "truth.json").read_text())
    return np.array(t["b"]), np.array(t["w"])


def pfx():
    return "" if WORLD == "w60" else "w100_"


def make_data(rep, k):
    w = world()
    b, sd = load_truth()
    J = w["J"]
    shares = T.TRUTHS[TAG]
    r_data, r_hb = [np.random.default_rng(s) for s in np.random.SeedSequence([T.SEED, 79, rep, k] + ([100] if WORLD == "w100" else [])).spawn(2)]
    beta = b + sd * r_data.standard_normal((T.N, J + 1))
    sh = np.argsort(r_data.random((T.N, T.T, J)), 2)[..., :k]                 # shown SKUs per task
    sh.sort(2)
    prices_full = w["price"] * T.MULT[r_data.integers(0, 5, (T.N, T.T, J))]
    V = beta[:, None, :J] + beta[:, None, J:] * prices_full
    sdv = np.sqrt(TVAR * np.asarray(shares))
    e = sdv[3] * r_data.standard_normal((T.N, T.T, J))
    for a in range(3):
        e += sdv[a] * r_data.standard_normal((T.N, T.T, w["levels"][:, a].max() + 1))[..., w["levels"][:, a]]
    U = np.take_along_axis(V + e, sh, 2)
    U = np.concatenate([U, np.sqrt(TVAR) * r_data.standard_normal((T.N, T.T, 1))], 2)
    y = U.argmax(2)                                                           # position in shown (k = none)
    pr = np.take_along_axis(prices_full, sh, 2)
    return dict(sh=sh.astype(np.int64), prices=pr.astype(np.float32), y=y.astype(np.int64), levels=w["levels"],
                hb_seed=int(r_hb.integers(2 ** 31)), J=J)


def moments_sub(th, pr, sh, y, S_lv, J):
    """th (P,), pr (n, k) shown prices, sh (n, k) shown SKU indices, y (n,) chosen position (k = none)
    -> eta (n, k), cov (n, k, k) of U_chosen - U_other over the shown set."""
    import torch

    n, k = pr.shape
    K1 = J + 1
    b, sd = th[:K1], th[K1:2 * K1].exp()
    u = th[2 * K1:]
    p = torch.softmax(torch.cat([u, torch.zeros_like(u[:1])]), 0)
    s2 = TVAR * (p * (1 - 4e-6) + 1e-6)
    Om0 = torch.einsum("a,aij->ij", s2, S_lv)
    Om0[J, J] = TVAR
    idx = torch.cat([sh, torch.full((n, 1), J, device=sh.device, dtype=sh.dtype)], 1)        # (n, k+1)
    Om = Om0[idx[:, :, None], idx[:, None, :]]
    z1 = torch.zeros(n, 1, dtype=th.dtype, device=th.device)
    q = torch.cat([pr, z1], 1)
    mu = torch.cat([b[sh] + b[J] * pr, z1], 1)
    Om = Om + torch.diag_embed(torch.cat([sd[sh] ** 2, z1], 1)) + (sd[J] ** 2) * q[:, :, None] * q[:, None, :]
    k1 = k + 1
    ar = torch.arange(k1, device=pr.device)
    oth = torch.stack([torch.cat([ar[:c], ar[c + 1:]]) for c in range(k1)])[y]
    rows = torch.arange(n, device=pr.device)
    Oco = Om[rows, y].gather(1, oth)
    Ooo = Om.gather(1, oth[:, :, None].expand(-1, -1, k1)).gather(2, oth[:, None, :].expand(-1, k, -1))
    cov = Ooo - Oco[:, :, None] - Oco[:, None, :] + Om[rows, y, y][:, None, None]
    eta = mu[rows, y][:, None] - mu.gather(1, oth)
    return eta, cov


@app.function(image=gpu_image, gpu="H100", timeout=FIT_TIMEOUT)
def fit_sub(th0, pr, sh, y, S_lv, J, M=GHK_M, max_iter=1000, tol_change=1e-8):
    import torch

    sys.path.insert(0, "/root")
    import t18

    dev = torch.device("cuda")
    pr_t = torch.as_tensor(pr, dtype=torch.float64, device=dev)
    sh_t = torch.as_tensor(sh, device=dev)
    y_t = torch.as_tensor(y, device=dev)
    S_t = torch.as_tensor(S_lv, dtype=torch.float64, device=dev)
    n, k = pr.shape
    with torch.no_grad():
        e0, c0 = moments_sub(torch.as_tensor(th0, dtype=torch.float64, device=dev), pr_t, sh_t, y_t, S_t, J)
        perm = t18.genz_order(e0, c0)
    del e0, c0
    base = torch.quasirandom.SobolEngine(k - 1, scramble=True, seed=7).draw(M, dtype=torch.float64).to(dev)
    shf = torch.rand((n, k - 1), generator=torch.Generator().manual_seed(8), dtype=torch.float64).to(dev)
    ch = max(1, int(2 ** 33 // (M * k * 8 * 8)))

    def nll_grad(th):
        th = th.detach().clone().requires_grad_(True)
        tot, g = 0.0, torch.zeros_like(th)
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            e, c = moments_sub(th, pr_t[lo:hi], sh_t[lo:hi], y_t[lo:hi], S_t, J)
            e, c = t18.permute(e, c, perm[lo:hi])
            w = torch.remainder(base[None] + shf[lo:hi, None], 1.0)
            lp = t18.ghk(e[:, None, :], torch.linalg.cholesky(c), w)
            ll = (torch.logsumexp(lp, 1) - np.log(M)).sum()
            g += torch.autograd.grad(ll, th)[0]
            tot += ll.item()
        return -tot, -g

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


@app.function(image=gpu_image, gpu="T4", timeout=HB_TIMEOUT)
def hb_sub(prices, sh, y, J, seed, iters=20000, keep=10):
    """T29's HB-MNL sampler (shared jump size, Wishart D) with each task's choice set = its shown SKUs + none."""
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


def run_refit60(reps, max_iter=300, tol=1e-12):
    """Continue T31's stress J = 60 fits from their saved theta with a tighter stop (same likelihood, sh = all)."""
    with modal.enable_output(), app.run():
        calls = {}
        for rep in reps:
            f = OUT / f"fit_k60t_r{rep}.json"
            if f.exists():
                continue
            d = T31.make_data(TAG, rep, 60)
            n = T.N * T.T
            th0 = np.array(json.loads((T31.OUT / f"fit_{TAG}_J60_r{rep}.json").read_text())["theta"])
            sh = np.broadcast_to(np.arange(60), (n, 60)).copy()
            calls[rep] = fit_sub.spawn(th0, d["prices"].reshape(n, 60).astype(np.float64), sh,
                                       d["y"].reshape(n).astype(np.int64), T31.level_mats(d["levels"], 60), 60,
                                       max_iter=max_iter, tol_change=tol)
        for rep, c in calls.items():
            try:
                r = c.get()
            except Exception as ex:
                log(f"refit60 r{rep} failed: {type(ex).__name__}: {ex}")
                continue
            (OUT / f"fit_k60t_r{rep}.json").write_text(json.dumps(r))
            log(f"refit60 r{rep}: {r['seconds'] / 60:.1f} min, {r['n_iter']} more iter, nll {r['nll']:.2f}, "
                f"grad max {r['grad_max']:.1e}")


def run_fit(ks, reps):
    with modal.enable_output(), app.run():
        calls = {}
        for k in ks:
            for rep in reps:
                d = make_data(rep, k)
                J = d["J"]
                n = T.N * T.T
                if not (OUT / f"{pfx()}fit_k{k}_r{rep}.json").exists():
                    calls[("fit", k, rep)] = fit_sub.spawn(T31.theta_start(J, False), d["prices"].reshape(n, k)
                                                           .astype(np.float64), d["sh"].reshape(n, k),
                                                           d["y"].reshape(n), T31.level_mats(d["levels"], J), J)
                if not (OUT / f"{pfx()}hb_k{k}_r{rep}.npz").exists():
                    calls[("hb", k, rep)] = hb_sub.spawn(d["prices"], d["sh"], d["y"], J, d["hb_seed"])
        for (kind, k, rep), c in calls.items():
            try:
                r = c.get()
            except Exception as ex:                                   # timeout or failure: record, keep going
                log(f"{kind} k={k} r{rep} failed: {type(ex).__name__}: {ex}")
                continue
            if kind == "fit":
                (OUT / f"{pfx()}fit_k{k}_r{rep}.json").write_text(json.dumps(r))
                log(f"fit k={k} r{rep}: {r['seconds'] / 60:.1f} min, {r['n_iter']} iter, grad max {r['grad_max']:.1e}")
            else:
                np.savez_compressed(OUT / f"{pfx()}hb_k{k}_r{rep}.npz", B=r["B"], accept=r["accept"], seconds=r["seconds"])
                log(f"hb k={k} r{rep}: {r['seconds'] / 60:.1f} min, accept {r['accept']:.2f}")


# ---------------------------------------------------------------------------
# Score (local): diversion on the full 60-SKU shelf at base prices
# ---------------------------------------------------------------------------
def div_sim(sim, J):
    full = np.arange(J)
    s0 = np.r_[sim.shares(full, full), 0.0]
    s0[J] = 1 - s0[:J].sum()
    D = np.zeros((J, J + 1))
    for j in range(J):
        rest = np.delete(full, j)
        s1 = np.zeros(J + 1)
        s1[rest] = sim.shares(rest, rest)
        s1[J] = 1 - s1[:J].sum()
        D[j] = (s1 - s0) / s0[j]
        D[j, j] = 0.0
    return D, s0


def div_logit(B, price, J):
    V = np.c_[B[:, :J] + B[:, J:] * price, np.zeros(len(B))]

    def sh(cols):
        Vc = V[:, cols]
        P = np.exp(Vc - Vc.max(1, keepdims=True))
        return (P / P.sum(1, keepdims=True)).mean(0)

    full = np.r_[np.arange(J), J]
    s0 = sh(full)
    D = np.zeros((J, J + 1))
    for j in range(J):
        cols = np.delete(full, j)
        s1 = np.zeros(J + 1)
        s1[cols] = sh(cols)
        D[j] = (s1 - s0) / s0[j]
        D[j, j] = 0.0
    return D, s0


def load_fit(k, rep):
    if k == 600 and WORLD == "w60":                                                  # 60 shown, T31 fits continued with a tight stop
        return (json.loads((OUT / f"fit_k60t_r{rep}.json").read_text()),
                np.load(T31.OUT / f"hb_{TAG}_J60_r{rep}.npz")["B"])
    if k == 60 and WORLD == "w60":
        return (json.loads((T31.OUT / f"fit_{TAG}_J60_r{rep}.json").read_text()),
                np.load(T31.OUT / f"hb_{TAG}_J60_r{rep}.npz")["B"])
    return json.loads((OUT / f"{pfx()}fit_k{k}_r{rep}.json").read_text()), np.load(OUT / f"{pfx()}hb_k{k}_r{rep}.npz")["B"]


def score(ks, reps, n=200_000):
    w = world()
    J, lv, price = w["J"], w["levels"], w["price"]
    b, sd = load_truth()
    cache = OUT / f"{pfx()}truth_div.npz"
    if cache.exists():
        z = np.load(cache)
        Dt, st = z["D"], z["s"]
    else:
        Dt, st = div_sim(T.Sim(b, sd, T.TRUTHS[TAG], lv, price, n, [T.SEED, 79, 0]), J)
        np.savez(cache, D=Dt, s=st)
    cell = lv[:, 2][:, None] == lv[None, :, 2]
    np.fill_diagonal(cell, False)
    has = cell.any(1)
    res = {}
    for k in ks:
        for rep in reps:
            try:
                fit, B = load_fit(k, rep)
            except FileNotFoundError:
                continue
            bb, ss, vs = T31.unpack(np.array(fit["theta"]), J)
            Dm, sm = div_sim(T.Sim(bb, ss, vs, lv, price, n, [T.SEED, 79, 1, rep]), J)
            Dh, _ = div_logit(B, price, J)
            ok = sm[:J] > 0                                    # SKUs our fit gives no share: diversion undefined
            if not ok.all():
                log(f"k={k} r{rep}: {int((~ok).sum())} SKUs with zero fitted share (ours), excluded for both models")
            Dm = np.where(ok[:, None], Dm, 0.0)
            out = {}
            for name, D in (("probit", Dm), ("hb", Dh)):
                tw_err = 100 * np.abs((D[:, :J] * cell).sum(1) - (Dt[:, :J] * cell).sum(1))[has & ok]
                all_err = 100 * np.abs(D - Dt)
                out[name] = dict(twin=tw_err, pair=all_err.mean(1)[ok])
            res[(k, rep)] = out
    rows = {}
    for k in ks:
        reps_k = [r for r in reps if (k, r) in res]
        if not reps_k:
            continue
        tp = np.concatenate([res[(k, r)]["probit"]["twin"] for r in reps_k])
        th = np.concatenate([res[(k, r)]["hb"]["twin"] for r in reps_k])
        pp = np.concatenate([res[(k, r)]["probit"]["pair"] for r in reps_k])
        ph = np.concatenate([res[(k, r)]["hb"]["pair"] for r in reps_k])
        rng = np.random.default_rng(0)

        def ci(x):
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
            return [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]

        rows[k] = dict(reps=reps_k, twin_probit=round(float(tp.mean()), 2), twin_hb=round(float(th.mean()), 2),
                       twin_diff=round(float((th - tp).mean()), 2), twin_diff_ci=ci(th - tp),
                       pair_probit=round(float(pp.mean()), 3), pair_hb=round(float(ph.mean()), 3),
                       pair_diff_ci=ci(ph - pp))
        log(f"k={k} reps {reps_k}: near-twin diversion error probit {rows[k]['twin_probit']} vs HB "
            f"{rows[k]['twin_hb']} pts, HB - probit {rows[k]['twin_diff']} {rows[k]['twin_diff_ci']}; "
            f"all-pair mean error probit {rows[k]['pair_probit']} vs HB {rows[k]['pair_hb']} "
            f"(HB - probit {rows[k]['pair_diff_ci']})")
    (OUT / f"{pfx()}summary.json").write_text(json.dumps({str(k): v for k, v in rows.items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "score", "refit60"])
    ap.add_argument("--k", default="10,20")
    ap.add_argument("--reps", default="0,1,2")
    ap.add_argument("--world", default="w60", choices=["w60", "w100"])
    a = ap.parse_args()
    WORLD = a.world
    ks = [int(x) for x in a.k.split(",")]
    reps = [int(x) for x in a.reps.split(",")]
    if a.cmd == "refit60":
        run_refit60(reps)
    else:
        run_fit(ks, reps) if a.cmd == "fit" else score(ks, reps)
