"""T83 · Cost of the price kernel when there is no person-level curve (panel likelihood, T79 world at 20 of 60).

    python analysis/T83/t83.py check                  # box: wiring (seconds)
    python analysis/T83/t83.py fit --reps 0,1,2       # Modal: 15 H100 fits, each with a held-out evaluation
    python analysis/T83/t83.py score --reps 0,1,2     # local: diversion metrics + held-out LL

Truths (same draws as T79 / T81):
  stress   T79's truth: no curve.
  cmean    stress + one price curve shared by everyone: f(p) = -1.5 * 0.2 * softplus((p - 2) / 0.2), i.e. utility
           falls 1.5 per dollar faster above about $2. Entered as f(p) - f(base price of the SKU), so utilities at
           base prices, and the true diversion there, equal stress's; only the response to price changes differs.
Arms (panel likelihood, one 240-dim orthant per respondent; T82):
  LP  tastes diagonal, variance shares, linear price.      KP  LP + price kernel (s, l).
  SP  LP + piecewise-linear price in the mean, hinges max(0, p - knot) at the shown prices' quartiles (cmean only).
Metrics: T81's diversion errors (near-twin, same-band other-manufacturer, all-pair) and held-out panel
log-likelihood on 1,000 fresh respondents (paired per respondent), fitted s and l.
Max cost: 15 H100 fits x 10 min cap x $3.95/h = $9.90; each fit stops itself at 8 min and returns its theta.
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
for t in ("T29", "T31", "T79", "T81", "T82"):
    sys.path.insert(0, str(ROOT / "analysis" / t))
try:
    import t29 as T  # noqa: E402
    import t31 as T31  # noqa: E402
    import t79 as T79  # noqa: E402
    import t81 as T81  # noqa: E402
except ModuleNotFoundError:      # inside Modal containers
    T = T31 = T79 = T81 = None
TVAR = np.pi ** 2 / 6
GHK_M = 1024
K_SHOWN = 20
CURVE = dict(c=1.5, kink=2.0, w=0.2)
FIT_TIMEOUT = 10 * 60
BUDGET = 8 * 60
HOLD = 100                      # holdout data = rep + HOLD (fresh respondents, same world and truth)

gpu_image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy")
             .add_local_file(ROOT / "analysis" / "T18" / "t18.py", "/root/t18.py"))
app = modal.App("orthant-rfc-t83")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def curve(p):
    z = (p - CURVE["kink"]) / CURVE["w"]
    return -CURVE["c"] * CURVE["w"] * np.logaddexp(0.0, z)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def make_data(truth, rep):
    if truth == "stress":
        return T79.make_data(rep, K_SHOWN)
    w = T79.world()
    b, sd = T79.load_truth()
    J, k = w["J"], K_SHOWN
    shares = T.TRUTHS["stress"]
    r_data, r_hb = [np.random.default_rng(s) for s in np.random.SeedSequence([T.SEED, 79, rep, k]).spawn(2)]
    beta = b + sd * r_data.standard_normal((T.N, J + 1))
    sh = np.argsort(r_data.random((T.N, T.T, J)), 2)[..., :k]
    sh.sort(2)
    prices_full = w["price"] * T.MULT[r_data.integers(0, 5, (T.N, T.T, J))]
    V = beta[:, None, :J] + beta[:, None, J:] * prices_full + curve(prices_full) - curve(w["price"])
    sdv = np.sqrt(TVAR * np.asarray(shares))
    e = sdv[3] * r_data.standard_normal((T.N, T.T, J))
    for a in range(3):
        e += sdv[a] * r_data.standard_normal((T.N, T.T, w["levels"][:, a].max() + 1))[..., w["levels"][:, a]]
    U = np.take_along_axis(V + e, sh, 2)
    U = np.concatenate([U, np.sqrt(TVAR) * r_data.standard_normal((T.N, T.T, 1))], 2)
    return dict(sh=sh.astype(np.int64), prices=np.take_along_axis(prices_full, sh, 2).astype(np.float32),
                y=U.argmax(2).astype(np.int64), levels=w["levels"], hb_seed=int(r_hb.integers(2 ** 31)), J=J)


def knots():
    d = make_data("stress", 0)
    return np.quantile(d["prices"], [0.25, 0.5, 0.75]).round(3).tolist()


# ---------------------------------------------------------------------------
# Panel moments: T82's, plus hinge terms in the mean (mode S)
# theta = [b (J+1), log sd (J+1), u (3)] + [log s, log l] (K) or + [c_1..c_q] (S)
# ---------------------------------------------------------------------------
def panel_moments(th, pr, sh, y, S_lv, J, mode, kn):
    import torch

    n, Tt, k = pr.shape
    K1 = J + 1
    base = 2 * K1 + 3
    b, sd = th[:K1], th[K1:2 * K1].exp()
    u = th[2 * K1:base]
    p = torch.softmax(torch.cat([u, torch.zeros_like(u[:1])]), 0)
    s2 = TVAR * (p * (1 - 4e-6) + 1e-6)
    Om0 = torch.einsum("a,aij->ij", s2, S_lv).clone()
    Om0[J, J] = TVAR
    k1 = k + 1
    idx = torch.cat([sh, torch.full((n, Tt, 1), J, device=sh.device, dtype=sh.dtype)], 2)
    z1 = torch.zeros(n, Tt, 1, dtype=th.dtype, device=th.device)
    q = torch.cat([pr, z1], 2).reshape(n, -1)
    m = torch.cat([torch.ones_like(pr), z1], 2).reshape(n, -1)
    v = b[sh] + b[J] * pr
    if mode == "S":
        kt = torch.as_tensor(kn, dtype=th.dtype, device=th.device)
        v = v + (torch.relu(pr[..., None] - kt) * th[base:base + len(kn)]).sum(-1)
    mu = torch.cat([v, z1], 2).reshape(n, -1)
    ia = idx.reshape(n, -1)
    A = ia.shape[1]
    same = (ia[:, :, None] == ia[:, None, :]) & (m[:, :, None] > 0) & (m[:, None, :] > 0)
    Om = same * (sd[ia] ** 2)[:, :, None] + (sd[J] ** 2) * q[:, :, None] * q[:, None, :]
    tk = torch.arange(Tt, device=pr.device).repeat_interleave(k1)
    Om = Om + Om0[ia[:, :, None], ia[:, None, :]] * (tk[:, None] == tk[None, :])
    if mode == "K":
        ks2, kl = (2 * th[base]).exp(), th[base + 1].exp()
        Om = Om + ks2 * torch.exp(-(q[:, :, None] - q[:, None, :]) ** 2 / (2 * kl ** 2)) * m[:, :, None] * m[:, None, :]
    ar = torch.arange(k1, device=pr.device)
    oth = torch.stack([torch.cat([ar[:c], ar[c + 1:]]) for c in range(k1)])[y]
    off = (torch.arange(Tt, device=pr.device) * k1)[None, :, None]
    O = (oth + off).reshape(n, -1)
    C = (y[:, :, None] + off).expand(-1, -1, k).reshape(n, -1)
    d = O.shape[1]

    def G(a, c):
        return Om.gather(1, a[:, :, None].expand(-1, -1, A)).gather(2, c[:, None, :].expand(-1, d, -1))

    return mu.gather(1, C) - mu.gather(1, O), G(O, O) - G(O, C) - G(C, O) + G(C, C)


def chol(c):
    """Cholesky; rows that fail get 1e-3 added to the diagonal (safeguard for line-search excursions)."""
    import torch

    L, info = torch.linalg.cholesky_ex(c)
    bad = info > 0
    if bad.any():
        c = c + bad[:, None, None] * 1e-3 * torch.eye(c.shape[-1], dtype=c.dtype, device=c.device)
        L = torch.linalg.cholesky(c)
    return L


def lik_fn(th0, data, S_lv, J, mode, kn, M, dev, ch=None):
    """-> f(theta, grad) returning (per-respondent ll (n,) tensor, gradient of the total)."""
    import torch

    sys.path.insert(0, "/root")
    import t18

    pr, sh, y = data
    pr_t = torch.as_tensor(pr, dtype=torch.float64, device=dev)
    sh_t = torch.as_tensor(sh, device=dev)
    y_t = torch.as_tensor(y, device=dev)
    S_t = torch.as_tensor(S_lv, dtype=torch.float64, device=dev)
    n, Tt, k = pr.shape
    d = Tt * k
    ch = ch or max(1, int(2 ** 33 // (M * d * 8 * 8)))
    th0_t = torch.as_tensor(th0, dtype=torch.float64, device=dev)
    with torch.no_grad():
        perm = torch.cat([t18.genz_order(*panel_moments(th0_t, pr_t[lo:lo + ch], sh_t[lo:lo + ch], y_t[lo:lo + ch],
                                                         S_t, J, mode, kn)) for lo in range(0, n, ch)])
    base = torch.quasirandom.SobolEngine(d - 1, scramble=True, seed=7).draw(M, dtype=torch.float64).to(dev)
    shf = torch.rand((n, d - 1), generator=torch.Generator().manual_seed(8), dtype=torch.float64).to(dev)

    def f(th, grad=True):
        th = th.detach().clone().requires_grad_(grad)
        lls, g = [], torch.zeros_like(th)
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            with torch.set_grad_enabled(grad):
                e, c = panel_moments(th, pr_t[lo:hi], sh_t[lo:hi], y_t[lo:hi], S_t, J, mode, kn)
                e, c = t18.permute(e, c, perm[lo:hi])
                w = torch.remainder(base[None] + shf[lo:hi, None], 1.0)
                ll = torch.logsumexp(t18.ghk(e[:, None, :], chol(c), w), 1) - np.log(M)
                if grad:
                    g += torch.autograd.grad(ll.sum(), th)[0]
            lls.append(ll.detach())
        return torch.cat(lls), g

    return f, n


@app.function(image=gpu_image, gpu="H100", timeout=FIT_TIMEOUT)
def fit_panel(th0, data, hold, S_lv, J, mode, kn, M=GHK_M, step_iter=25, budget=BUDGET):
    import torch

    t0 = time.time()
    dev = torch.device("cuda")
    f, n = lik_fn(th0, data, S_lv, J, mode, kn, M, dev)
    theta = torch.tensor(th0, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=step_iter, history_size=20, tolerance_grad=1e-6,
                            tolerance_change=1e-9, line_search_fn="strong_wolfe")
    te = [1.0]

    def closure():
        t1 = time.time()
        ll, g = f(theta)
        theta.grad = -g / n
        te[0] = time.time() - t1
        return -ll.sum() / n

    converged, prev = False, None
    while time.time() - t0 < budget - 1.5 * te[0] * step_iter:
        it0 = opt.state[opt._params[0]].get("n_iter", 0)
        fv = float(opt.step(closure))
        if opt.state[opt._params[0]]["n_iter"] - it0 < step_iter or (prev is not None and abs(prev - fv) * n < 0.01):
            converged = True
            break
        prev = fv
    th = theta.detach().cpu().numpy()
    ll, g = f(theta)
    fh, _ = lik_fn(th, hold, S_lv, J, mode, kn, M, dev)                 # held-out: Genz order at the fit
    llh, _ = fh(torch.as_tensor(th, dtype=torch.float64, device=dev), False)
    return dict(theta=th.tolist(), nll=-float(ll.sum()), grad_max=float(g.abs().max()), seconds=time.time() - t0,
                n_iter=int(opt.state[opt._params[0]]["n_iter"]), converged=converged, sec_per_eval=te[0],
                hold_ll=llh.cpu().numpy().tolist())


@app.function(image=gpu_image, gpu="H100", timeout=7 * 60)
def refit_panel(th0, data, hold, S_lv, J, mode, kn, M=GHK_M, step_iter=25, budget=5.5 * 60):
    """From LP's optimum (nested start): L-BFGS restarted fresh whenever it stalls; stop when a fresh run gains
    < 0.05 nats or at budget."""
    import torch

    t0 = time.time()
    dev = torch.device("cuda")
    f, n = lik_fn(th0, data, S_lv, J, mode, kn, M, dev)
    theta = torch.tensor(th0, dtype=torch.float64, device=dev, requires_grad=True)
    te, iters, restarts = [1.0], 0, 0

    def closure():
        t1 = time.time()
        ll, g = f(theta)
        theta.grad = -g / n
        te[0] = time.time() - t1
        return -ll.sum() / n

    best = float(closure()) * n
    converged = False
    while time.time() - t0 < budget - 1.5 * te[0] * step_iter and not converged:
        opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=step_iter, history_size=20, tolerance_grad=1e-6,
                                tolerance_change=1e-9, line_search_fn="strong_wolfe")
        restarts += 1
        start_run = best
        while time.time() - t0 < budget - 1.5 * te[0] * step_iter:
            fv = float(opt.step(closure)) * n
            k = opt.state[opt._params[0]]["n_iter"]
            iters += k - opt.state[opt._params[0]].get("_last", 0)
            opt.state[opt._params[0]]["_last"] = k
            best = min(best, fv)
            if k % step_iter:                       # stalled or converged inside the step
                break
        converged = start_run - best < 0.05
    th = theta.detach().cpu().numpy()
    ll, g = f(theta)
    fh, _ = lik_fn(th, hold, S_lv, J, mode, kn, M, dev)
    llh, _ = fh(torch.as_tensor(th, dtype=torch.float64, device=dev), False)
    return dict(theta=th.tolist(), nll=-float(ll.sum()), grad_max=float(g.abs().max()), seconds=time.time() - t0,
                n_iter=iters, restarts=restarts, converged=converged, sec_per_eval=te[0],
                hold_ll=llh.cpu().numpy().tolist())


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
ARMS = {"stress": ("LP", "KP"), "cmean": ("LP", "KP", "SP")}


def fpath(truth, arm, rep):
    return OUT / f"{arm}_{truth}_r{rep}.json"


def start(rep):
    """T79's per-task L fit (stress, k = 20) with taste SDs >= 0.05 and shares clipped (T82's r1 failure)."""
    J = 60
    th = np.array(json.loads((T79.OUT / f"fit_k{K_SHOWN}_r{rep}.json").read_text())["theta"])
    th[J + 1:2 * (J + 1)] = np.maximum(th[J + 1:2 * (J + 1)], math.log(0.05))
    th[2 * (J + 1):] = np.clip(th[2 * (J + 1):], -4, 4)
    return th


def arrays(truth, rep):
    d = make_data(truth, rep)
    return (d["prices"].astype(np.float64), d["sh"], d["y"]), T31.level_mats(d["levels"], d["J"]), d["J"]


def run_fit(reps):
    OUT.mkdir(exist_ok=True)
    kn = knots()
    log(f"knots {kn}")
    with modal.enable_output(), app.run():
        calls = {}
        for truth, arms in ARMS.items():
            for rep in reps:
                data, S, J = arrays(truth, rep)
                hold, _, _ = arrays(truth, rep + HOLD)
                th = start(rep)
                for arm in arms:
                    if fpath(truth, arm, rep).exists():
                        continue
                    th0 = {"LP": th, "KP": np.r_[th, T81.KB0], "SP": np.r_[th, np.zeros(len(kn))]}[arm]
                    calls[(truth, arm, rep)] = fit_panel.spawn(th0, data, hold, S, J, arm[0], kn)
        for (truth, arm, rep), c in calls.items():
            try:
                r = c.get()
            except Exception as ex:
                log(f"{truth} {arm} r{rep} failed: {type(ex).__name__}: {ex}")
                continue
            r["knots"] = kn
            fpath(truth, arm, rep).write_text(json.dumps(r))
            th = r["theta"]
            extra = (f", s {math.exp(th[-2]):.3f} l {math.exp(th[-1]):.3f}" if arm == "KP" else
                     f", hinges {np.round(th[-len(kn):], 2).tolist()}" if arm == "SP" else "")
            log(f"{truth} {arm} r{rep}: {r['seconds'] / 60:.1f} min, {r['n_iter']} iter, converged {r['converged']}, "
                f"nll {r['nll']:.1f}, held-out ll {sum(r['hold_ll']):.1f}{extra}")


def run_refit(reps):
    """KP and SP again from each LP optimum (first round's files kept as *_first.json)."""
    kn = knots()
    with modal.enable_output(), app.run():
        calls = {}
        for truth, arms in ARMS.items():
            for rep in reps:
                data, S, J = arrays(truth, rep)
                hold, _, _ = arrays(truth, rep + HOLD)
                lp = np.array(json.loads(fpath(truth, "LP", rep).read_text())["theta"])
                for arm in arms[1:]:
                    p = fpath(truth, arm, rep)
                    first = p.with_name(p.stem + "_first.json")
                    if not first.exists():
                        p.rename(first)
                    elif p.exists():
                        continue
                    th0 = np.r_[lp, [math.log(0.1), math.log(0.5)]] if arm == "KP" else np.r_[lp, np.zeros(len(kn))]
                    calls[(truth, arm, rep)] = refit_panel.spawn(th0, data, hold, S, J, arm[0], kn)
        for (truth, arm, rep), c in calls.items():
            try:
                r = c.get()
            except Exception as ex:
                log(f"{truth} {arm} r{rep} failed: {type(ex).__name__}: {ex}")
                continue
            r["knots"] = kn
            fpath(truth, arm, rep).write_text(json.dumps(r))
            lp = json.loads(fpath(truth, "LP", rep).read_text())
            th = r["theta"]
            extra = (f", s {math.exp(th[-2]):.3f} l {math.exp(th[-1]):.3f}" if arm == "KP" else
                     f", hinges {np.round(th[-len(kn):], 2).tolist()}")
            log(f"{truth} {arm} r{rep}: {r['seconds'] / 60:.1f} min, {r['n_iter']} iter, {r['restarts']} runs, "
                f"converged {r['converged']}, nll {r['nll']:.1f} (LP {lp['nll']:.1f}), held-out ll "
                f"{sum(r['hold_ll']):.1f} (LP {sum(lp['hold_ll']):.1f}){extra}")


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------
def score(reps, n=200_000):
    w = T79.world()
    J, lv, price = w["J"], w["levels"], w["price"]
    b, sd = T79.load_truth()
    cell = lv[:, 2][:, None] == lv[None, :, 2]
    np.fill_diagonal(cell, False)
    has = cell.any(1)
    band = (np.abs(price[:, None] - price[None, :]) < 0.15) & (lv[:, 0][:, None] != lv[None, :, 0])
    hasb = band.any(1)
    Dt, _ = T79.div_sim(T81.SimK(b, sd, T.TRUTHS["stress"], lv, price, n, [T.SEED, 79, 0]), J)   # both truths
    rng = np.random.default_rng(0)

    def ci(x):
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]

    out = {}
    for truth, arms in ARMS.items():
        res = {a: dict(twin=[], band=[], pair=[], hold=[]) for a in arms}
        for rep in reps:
            try:
                fits = {a: json.loads(fpath(truth, a, rep).read_text()) for a in arms}
            except FileNotFoundError:
                continue
            for a, f in fits.items():
                th = np.array(f["theta"])
                bb, ss, vs = T31.unpack(th[:2 * (J + 1) + 3], J)
                kern = (math.exp(th[-2]), math.exp(th[-1])) if a == "KP" else None
                if a == "SP":
                    kn = np.array(f["knots"])
                    bb = bb.copy()
                    bb[:J] += (np.maximum(price[:, None] - kn, 0) * th[-len(kn):]).sum(1)
                D, _ = T79.div_sim(T81.SimK(bb, ss, vs, lv, price, n, [T.SEED, 79, 1, rep], kern=kern), J)
                res[a]["twin"].append(100 * np.abs((D[:, :J] * cell).sum(1) - (Dt[:, :J] * cell).sum(1))[has])
                res[a]["band"].append(100 * np.abs((D[:, :J] * band).sum(1) - (Dt[:, :J] * band).sum(1))[hasb])
                res[a]["pair"].append((100 * np.abs(D - Dt)).mean(1))
                res[a]["hold"].append(np.array(f["hold_ll"]))
                if a == "KP":
                    log(f"{truth} r{rep}: KP s {kern[0]:.3f} l {kern[1]:.3f}")
                if a == "SP":
                    log(f"{truth} r{rep}: SP hinges {np.round(th[-len(kn):], 2).tolist()} at {kn.tolist()}")
        if not res["LP"]["twin"]:
            continue
        o = {}
        for m in ("twin", "band", "pair"):
            v = {a: np.concatenate(res[a][m]) for a in arms}
            o[m] = {a: round(float(x.mean()), 2) for a, x in v.items()}
            for a in arms[1:]:
                o[m][f"{a}-LP"] = [round(float((v[a] - v["LP"]).mean()), 2), ci(v[a] - v["LP"])]
        hv = {a: np.stack(res[a]["hold"]) for a in arms}                          # (reps, N)
        o["hold"] = {a: [round(float(x), 1) for x in hv[a].sum(1)] for a in arms}
        for a in arms[1:]:
            dd = hv[a] - hv["LP"]
            o["hold"][f"{a}-LP"] = [[round(float(x.sum()), 1), round(float(x.std(ddof=1) * math.sqrt(len(x))), 1)]
                                    for x in dd]
        out[truth] = o
        for m in ("twin", "band", "pair"):
            log(f"{truth} {m}: " + " ".join(f"{k} {v}" for k, v in o[m].items()))
        log(f"{truth} held-out ll per rep: " + " ".join(f"{k} {v}" for k, v in o["hold"].items()))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def check():
    import torch

    kn = knots()
    log(f"knots {kn}; curve slope check f'(1) {(curve(1.01) - curve(0.99)) / 0.02:.3f}, f'(3) {(curve(3.01) - curve(2.99)) / 0.02:.3f}")
    (pr, sh, y), S, J = arrays("cmean", 0)
    yc = arrays("stress", 0)[0][2]
    log(f"choices differing cmean vs stress: {(y != yc).mean():.3f}; none share {(y == K_SHOWN).mean():.3f}")
    th = start(0)
    for mode, extra in (("L", []), ("K", T81.KB0), ("S", [0.1, -0.2, 0.3])):
        f, _ = lik_fn(np.r_[th, extra], (pr[:4], sh[:4], y[:4]), S, J, mode, kn, 64, torch.device("cpu"), ch=2)
        ll, g = f(torch.as_tensor(np.r_[th, extra]))
        thp = np.r_[th, extra]
        i = len(thp) - 1
        e = np.zeros_like(thp)
        e[i] = 1e-5
        fd = (f(torch.as_tensor(thp + e), False)[0].sum() - f(torch.as_tensor(thp - e), False)[0].sum()) / 2e-5
        log(f"mode {mode}: ll {float(ll.sum()):.3f}; last-param grad autograd {float(g[i]):.5f} finite diff {float(fd):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "fit", "refit", "score"])
    ap.add_argument("--reps", default="0,1,2")
    a = ap.parse_args()
    reps = [int(x) for x in a.reps.split(",")]
    if a.cmd == "check":
        sys.path.insert(0, str(ROOT / "analysis" / "T18"))
        check()
    elif a.cmd == "fit":
        run_fit(reps)
    elif a.cmd == "refit":
        run_refit(reps)
    else:
        score(reps)
