"""T82 · Price kernel per respondent: T81 with the panel likelihood (one orthant per respondent over all tasks).

    python analysis/T82/t82.py check                  # box: T = 1 equals T79's moments; gradient; seconds
    python analysis/T82/t82.py fit --reps 0,1,2       # Modal: 6 H100 fits (LP, KP on the gp truth)
    python analysis/T82/t82.py score --reps 0,1,2     # local: T81's metrics, with T81's L / K / HB beside

T81 scored each task alone, so the curve's signal (one respondent consistent across tasks) was dropped. Here each
respondent is one orthant over 12 tasks x 20 differences = 240 dims: asc and price tastes and the price kernel link
all of a respondent's tasks; error shares stay within a task. Same data (T81 gp truth), same theta layout.
  LP = panel probit (asc + price tastes diagonal, variance shares), KP = LP + kernel s^2 exp(-(p - p')^2 / 2 l^2)
  over every product the respondent saw, in any task (s, l shared by everyone).
Starts: T81's per-task L fit (gp truth) for both; KP adds s 0.3, l 0.5.
Max cost: 6 H100 fits x 30 min cap x $3.95/h = $11.85; each fit stops itself at 25 min and returns its theta.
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
for t in ("T29", "T31", "T79", "T81"):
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
FIT_TIMEOUT = 30 * 60
BUDGET = 25 * 60

gpu_image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy")
             .add_local_file(ROOT / "analysis" / "T18" / "t18.py", "/root/t18.py"))
app = modal.App("orthant-rfc-t82")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def panel_moments(th, pr, sh, y, S_lv, J):
    """th (P,), pr (n, T, k), sh (n, T, k), y (n, T) chosen position (k = none) -> eta (n, T k), cov (n, T k, T k)."""
    import torch

    n, Tt, k = pr.shape
    K1 = J + 1
    base = 2 * K1 + 3
    b, sd = th[:K1], th[K1:2 * K1].exp()
    u = th[2 * K1:base]
    p = torch.softmax(torch.cat([u, torch.zeros_like(u[:1])]), 0)
    s2 = TVAR * (p * (1 - 4e-6) + 1e-6)
    Om0 = torch.einsum("a,aij->ij", s2, S_lv)
    Om0 = Om0.clone()
    Om0[J, J] = TVAR
    k1 = k + 1
    idx = torch.cat([sh, torch.full((n, Tt, 1), J, device=sh.device, dtype=sh.dtype)], 2)       # (n, T, k1)
    z1 = torch.zeros(n, Tt, 1, dtype=th.dtype, device=th.device)
    q = torch.cat([pr, z1], 2).reshape(n, -1)                                                  # (n, A)
    m = torch.cat([torch.ones_like(pr), z1], 2).reshape(n, -1)
    mu = torch.cat([b[sh] + b[J] * pr, z1], 2).reshape(n, -1)
    ia = idx.reshape(n, -1)                                                                    # (n, A) SKU id
    A = ia.shape[1]
    same = (ia[:, :, None] == ia[:, None, :]) & (m[:, :, None] > 0) & (m[:, None, :] > 0)
    Om = same * (sd[ia] ** 2)[:, :, None] + (sd[J] ** 2) * q[:, :, None] * q[:, None, :]         # tastes: all tasks
    tk = torch.arange(Tt, device=pr.device).repeat_interleave(k1)
    same_t = (tk[:, None] == tk[None, :])
    Om = Om + Om0[ia[:, :, None], ia[:, None, :]] * same_t                                      # errors: within task
    if th.shape[0] > base:
        ks2, kl = (2 * th[base]).exp(), th[base + 1].exp()
        Om = Om + ks2 * torch.exp(-(q[:, :, None] - q[:, None, :]) ** 2 / (2 * kl ** 2)) * m[:, :, None] * m[:, None, :]
    ar = torch.arange(k1, device=pr.device)
    oth = torch.stack([torch.cat([ar[:c], ar[c + 1:]]) for c in range(k1)])[y]                  # (n, T, k)
    off = (torch.arange(Tt, device=pr.device) * k1)[None, :, None]
    O = (oth + off).reshape(n, -1)                                                             # (n, d)
    C = (y[:, :, None] + off).expand(-1, -1, k).reshape(n, -1)
    d = O.shape[1]

    def G(a, c):
        return Om.gather(1, a[:, :, None].expand(-1, -1, A)).gather(2, c[:, None, :].expand(-1, d, -1))

    cov = G(O, O) - G(O, C) - G(C, O) + G(C, C)
    eta = mu.gather(1, C) - mu.gather(1, O)
    return eta, cov


def nll_fn(th0, pr, sh, y, S_lv, J, M, dev, ch=None):
    import torch

    sys.path.insert(0, "/root")
    import t18

    pr_t = torch.as_tensor(pr, dtype=torch.float64, device=dev)
    sh_t = torch.as_tensor(sh, device=dev)
    y_t = torch.as_tensor(y, device=dev)
    S_t = torch.as_tensor(S_lv, dtype=torch.float64, device=dev)
    n, Tt, k = pr.shape
    d = Tt * k
    ch = ch or max(1, int(2 ** 33 // (M * d * 8 * 8)))
    th0_t = torch.as_tensor(th0, dtype=torch.float64, device=dev)
    with torch.no_grad():
        perm = torch.cat([t18.genz_order(*panel_moments(th0_t, pr_t[lo:lo + ch], sh_t[lo:lo + ch], y_t[lo:lo + ch], S_t, J))
                          for lo in range(0, n, ch)])
    base = torch.quasirandom.SobolEngine(d - 1, scramble=True, seed=7).draw(M, dtype=torch.float64).to(dev)
    shf = torch.rand((n, d - 1), generator=torch.Generator().manual_seed(8), dtype=torch.float64).to(dev)

    def nll_grad(th, grad=True):
        th = th.detach().clone().requires_grad_(grad)
        tot, g = 0.0, torch.zeros_like(th)
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            with torch.set_grad_enabled(grad):
                e, c = panel_moments(th, pr_t[lo:hi], sh_t[lo:hi], y_t[lo:hi], S_t, J)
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
def fit_panel(th0, pr, sh, y, S_lv, J, M=GHK_M, step_iter=25, budget=BUDGET):
    """L-BFGS in steps of step_iter iterations, stopping on convergence or at budget seconds (then returns)."""
    import torch

    t0 = time.time()
    dev = torch.device("cuda")
    nll_grad, n = nll_fn(th0, pr, sh, y, S_lv, J, M, dev)
    theta = torch.tensor(th0, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=step_iter, history_size=20, tolerance_grad=1e-6,
                            tolerance_change=1e-9, line_search_fn="strong_wolfe")
    nev = [0]
    t_eval = [0.0]

    def closure():
        t1 = time.time()
        f, g = nll_grad(theta)
        theta.grad = g / n
        nev[0] += 1
        t_eval[0] = time.time() - t1
        return torch.tensor(f / n, dtype=torch.float64)

    converged, prev = False, None
    while time.time() - t0 < budget - 3 * max(t_eval[0], 1.0) * step_iter * 0.5:
        it0 = opt.state[opt._params[0]].get("n_iter", 0)
        f = float(opt.step(closure))
        it1 = opt.state[opt._params[0]]["n_iter"]
        if it1 - it0 < step_iter or (prev is not None and abs(prev - f) * n < 0.01):
            converged = True
            break
        prev = f
    f, g = nll_grad(theta)
    return dict(theta=theta.detach().cpu().numpy().tolist(), nll=f, grad_max=float(g.abs().max()),
                seconds=time.time() - t0, n_evals=nev[0], n_iter=int(opt.state[opt._params[0]]["n_iter"]),
                converged=converged, sec_per_eval=t_eval[0])


def fpath(arm, rep):
    return OUT / f"{arm}_gp_r{rep}.json"


def args_for(rep):
    d = T81.make_data("gp", rep)
    J = d["J"]
    return d, (d["prices"].astype(np.float64), d["sh"], d["y"], T31.level_mats(d["levels"], J), J)


def run_fit(reps):
    OUT.mkdir(exist_ok=True)
    with modal.enable_output(), app.run():
        calls = {}
        for rep in reps:
            _, a = args_for(rep)
            L0 = np.array(json.loads(T81.fpath("gp", "L", rep).read_text())["theta"])
            for arm, th0 in (("LP", L0), ("KP", np.r_[L0, T81.KB0])):
                if not fpath(arm, rep).exists():
                    calls[(arm, rep)] = fit_panel.spawn(th0, *a)
        for (arm, rep), c in calls.items():
            try:
                r = c.get()
            except Exception as ex:
                log(f"{arm} r{rep} failed: {type(ex).__name__}: {ex}")
                continue
            fpath(arm, rep).write_text(json.dumps(r))
            extra = f", s {math.exp(r['theta'][-2]):.3f} l {math.exp(r['theta'][-1]):.3f}" if arm == "KP" else ""
            log(f"{arm} r{rep}: {r['seconds'] / 60:.1f} min, {r['n_iter']} iter, {r['sec_per_eval']:.2f} s/eval, "
                f"converged {r['converged']}, nll {r['nll']:.1f}, grad max {r['grad_max']:.1e}{extra}")


# ---------------------------------------------------------------------------
# Score: T81's metrics on the gp truth; T81's L, K, HB beside LP, KP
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
    Dt, _ = T79.div_sim(T81.SimK(b, sd, T.TRUTHS["stress"], lv, price, n, [T.SEED, 79, 0],
                                 kern=(T81.GP["s"], T81.GP["l"])), J)
    arms = ("LP", "KP", "L", "K", "HB")
    res = {a: dict(twin=[], band=[], pair=[]) for a in arms}
    for rep in reps:
        try:
            fits = {"LP": fpath("LP", rep), "KP": fpath("KP", rep), "L": T81.fpath("gp", "L", rep),
                    "K": T81.fpath("gp", "K", rep)}
            fits = {a: json.loads(p.read_text()) for a, p in fits.items()}
            B = np.load(T81.fpath("gp", "HB", rep))["B"]
        except FileNotFoundError:
            continue
        Ds = {}
        for a, f in fits.items():
            th = np.array(f["theta"])
            kern = (math.exp(th[-2]), math.exp(th[-1])) if a in ("K", "KP") else None
            bb, ss, vs = T31.unpack(th[:2 * (J + 1) + 3], J)
            Ds[a], _ = T79.div_sim(T81.SimK(bb, ss, vs, lv, price, n, [T.SEED, 79, 1, rep], kern=kern), J)
        Ds["HB"], _ = T79.div_logit(B, price, J)
        for a, D in Ds.items():
            res[a]["twin"].append(100 * np.abs((D[:, :J] * cell).sum(1) - (Dt[:, :J] * cell).sum(1))[has])
            res[a]["band"].append(100 * np.abs((D[:, :J] * band).sum(1) - (Dt[:, :J] * band).sum(1))[hasb])
            res[a]["pair"].append((100 * np.abs(D - Dt)).mean(1))
    rng = np.random.default_rng(0)

    def ci(x):
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]

    out = {}
    for m in ("twin", "band", "pair"):
        v = {a: np.concatenate(res[a][m]) for a in arms if res[a][m]}
        out[m] = {a: round(float(x.mean()), 2) for a, x in v.items()}
        for x, y in (("LP", "KP"), ("HB", "KP"), ("HB", "LP"), ("L", "LP")):
            out[m][f"{x}-{y}"] = [round(float((v[x] - v[y]).mean()), 2), ci(v[x] - v[y])]
        log(f"{m}: " + " ".join(f"{a} {out[m][a]}" for a in v) + "; "
            + "; ".join(f"{k} {out[m][k]}" for k in ("LP-KP", "HB-KP", "HB-LP", "L-LP")))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def check():
    """T = 1: panel moments equal T79's per-task moments; kernel gradient vs finite differences (CPU, 4 people)."""
    import torch

    d, (pr, sh, y, S, J) = args_for(0)
    th = np.r_[np.array(json.loads(T81.fpath("gp", "L", 0).read_text())["theta"]), T81.KB0]
    tt = torch.as_tensor(th)
    St = torch.as_tensor(S)
    e1, c1 = T81.moments_k(tt, torch.as_tensor(pr[:5, 0]), torch.as_tensor(sh[:5, 0]), torch.as_tensor(y[:5, 0]), St, J)
    e2, c2 = panel_moments(tt, torch.as_tensor(pr[:5, :1]), torch.as_tensor(sh[:5, :1]), torch.as_tensor(y[:5, :1]), St, J)
    log(f"T = 1 vs per-task: max diff eta {float((e1 - e2).abs().max()):.1e}, cov {float((c1 - c2).abs().max()):.1e}")
    e3, c3 = panel_moments(tt, torch.as_tensor(pr[:2]), torch.as_tensor(sh[:2]), torch.as_tensor(y[:2]), St, J)
    log(f"full panel: d {c3.shape[1]}, min eig {float(torch.linalg.eigvalsh(c3).min()):.3f}")
    f, _ = nll_fn(th, pr[:4], sh[:4], y[:4], S, J, 64, torch.device("cpu"), ch=2)
    t0 = time.time()
    _, g = f(tt)
    log(f"4 people, M 64: {time.time() - t0:.1f} s")
    h, fd = 1e-5, []
    for i in (-2, -1, J + 1 + J):
        e = np.zeros_like(th)
        e[i] = h
        fd.append((f(torch.as_tensor(th + e), False)[0] - f(torch.as_tensor(th - e), False)[0]) / (2 * h))
    log(f"grad (s, l, price sd): autograd {g[[-2, -1, J + 1 + J]].numpy()} finite diff {np.array(fd)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "fit", "score"])
    ap.add_argument("--reps", default="0,1,2")
    a = ap.parse_args()
    reps = [int(x) for x in a.reps.split(",")]
    if a.cmd == "check":
        sys.path.insert(0, str(ROOT / "analysis" / "T18"))
        check()
    elif a.cmd == "fit":
        run_fit(reps)
    else:
        score(reps)
