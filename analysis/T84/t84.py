"""T84 · HB logit with part-worth price (per-person value at price points, interpolated) vs the price kernel (T82).

    python analysis/T84/t84.py check                  # box: basis sums to 1, linear price is in its span
    python analysis/T84/t84.py fit --reps 0,1,2       # Modal: 3 T4 HB fits on T81's gp truth
    python analysis/T84/t84.py score --reps 0,1,2     # local: T82's metrics, with KP, LP, HB (linear price) beside

T82's HB had one price slope per person, so it could not bend. Here each respondent gets their own utility at 6 price
points (quantiles of the shown prices, 0 to 100%), linear between them: the usual part-worth coding of price, read
between levels the way conjoint simulators interpolate. The lowest point is held at 0 (the SKU constants carry the
level). Tastes: 60 SKU constants + 5 price values, full covariance (65 x 65), T29's sampler, 20,000 iterations.
Same data and seeds as T81 / T82 (gp truth: s 0.8, l $0.30).
Max cost: 3 T4 fits x 25 min cap x $0.59/h = $0.74 (quoted to the user as up to $4.94 on H100s).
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
for t in ("T29", "T31", "T79", "T81", "T82"):
    sys.path.insert(0, str(ROOT / "analysis" / t))
try:
    import t29 as T  # noqa: E402
    import t31 as T31  # noqa: E402
    import t79 as T79  # noqa: E402
    import t81 as T81  # noqa: E402
    import t82 as T82  # noqa: E402
except ModuleNotFoundError:      # inside Modal containers
    T = T31 = T79 = T81 = T82 = None
N_KNOTS = 6
HB_TIMEOUT = 25 * 60

image = modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy")
app = modal.App("orthant-rfc-t84")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def basis(p, knots):
    """Tent (linear interpolation) basis: p (...,) -> (..., m); clamped outside the knots; rows sum to 1."""
    p = np.clip(p, knots[0], knots[-1])
    i = np.clip(np.searchsorted(knots, p, side="right") - 1, 0, len(knots) - 2)
    t = (p - knots[i]) / (knots[i + 1] - knots[i])
    W = np.zeros(p.shape + (len(knots),))
    np.put_along_axis(W, i[..., None], (1 - t)[..., None], -1)
    np.put_along_axis(W, (i + 1)[..., None], t[..., None], -1)
    return W


def hb_pw(Wb, sh, y, J, seed, iters=20000, keep=10):
    """T29's sampler (shared jump size, Wishart D); V = asc[sh] + Wb @ g, none = 0. Wb (n, T, k, m) price basis."""
    import torch

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    n, t, k, m = Wb.shape
    P = J + m
    Wt = torch.as_tensor(Wb, dtype=torch.float32, device=dev)
    shi = torch.as_tensor(sh, device=dev)
    yy = torch.as_tensor(y, device=dev)

    def loglik(B):
        asc = B[:, None, :J].expand(n, t, J).gather(2, shi)
        pv = torch.einsum("ntkm,nm->ntk", Wt, B[:, J:])
        V = torch.cat([asc + pv, torch.zeros(n, t, 1, device=dev)], 2)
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


@app.function(image=image, gpu="T4", timeout=HB_TIMEOUT)
def hb_remote(Wb, sh, y, J, seed):
    return hb_pw(Wb, sh, y, J, seed)


def knots_for(d):
    return np.quantile(d["prices"], np.linspace(0, 1, N_KNOTS))


def fpath(rep):
    return OUT / f"HBPW_gp_r{rep}.npz"


def run_fit(reps):
    OUT.mkdir(exist_ok=True)
    with modal.enable_output(), app.run():
        calls = {}
        for rep in reps:
            if fpath(rep).exists():
                continue
            d = T81.make_data("gp", rep)
            kn = knots_for(d)
            Wb = basis(d["prices"].astype(np.float64), kn)[..., 1:].astype(np.float32)   # lowest point held at 0
            calls[rep] = (hb_remote.spawn(Wb, d["sh"], d["y"], d["J"], d["hb_seed"] + 84), kn)
        for rep, (c, kn) in calls.items():
            try:
                r = c.get()
            except Exception as ex:
                log(f"HBPW r{rep} failed: {type(ex).__name__}: {ex}")
                continue
            np.savez(fpath(rep), B=r["B"], knots=kn, accept=r["accept"], seconds=r["seconds"])
            log(f"HBPW r{rep}: {r['seconds'] / 60:.1f} min, accept {r['accept']:.2f}, knots {np.round(kn, 2)}")


def div_pw(B, knots, price, J):
    """Diversion on the full shelf at base prices for HB with part-worth price (same as T79.div_logit otherwise)."""
    Wb = basis(price, knots)[:, 1:]                       # (J, m-1)
    V = np.c_[B[:, :J] + B[:, J:] @ Wb.T, np.zeros(len(B))]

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


def score(reps, n=200_000):
    import math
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
    arms = ("KP", "LP", "HB", "HBPW")
    res = {a: dict(twin=[], band=[], pair=[]) for a in arms}
    for rep in reps:
        try:
            fits = {a: json.loads(T82.fpath(a, rep).read_text()) for a in ("KP", "LP")}
            Bh = np.load(T81.fpath("gp", "HB", rep))["B"]
            z = np.load(fpath(rep))
        except FileNotFoundError:
            continue
        Ds = {}
        for a, f in fits.items():
            th = np.array(f["theta"])
            kern = (math.exp(th[-2]), math.exp(th[-1])) if a == "KP" else None
            bb, ss, vs = T31.unpack(th[:2 * (J + 1) + 3], J)
            Ds[a], _ = T79.div_sim(T81.SimK(bb, ss, vs, lv, price, n, [T.SEED, 79, 1, rep], kern=kern), J)
        Ds["HB"], _ = T79.div_logit(Bh, price, J)
        Ds["HBPW"], _ = div_pw(z["B"], z["knots"], price, J)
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
        for x, y in (("HBPW", "KP"), ("HBPW", "LP"), ("HB", "HBPW")):
            out[m][f"{x}-{y}"] = [round(float((v[x] - v[y]).mean()), 2), ci(v[x] - v[y])]
        log(f"{m}: " + " ".join(f"{a} {out[m][a]}" for a in v) + "; "
            + "; ".join(f"{k} {out[m][k]}" for k in ("HBPW-KP", "HBPW-LP", "HB-HBPW")))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def check():
    kn = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 3.5])
    p = np.random.default_rng(0).uniform(0.5, 3.5, (4, 3, 5))
    W = basis(p, kn)
    assert np.allclose(W.sum(-1), 1)
    assert np.allclose(W @ kn, p)                            # linear price lies in the span: no loss vs T82's HB
    d = T81.make_data("gp", 0)
    log(f"basis ok; rep 0 knots {np.round(knots_for(d), 3)}; prices {d['prices'].shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "fit", "score"])
    ap.add_argument("--reps", default="0,1,2")
    a = ap.parse_args()
    reps = [int(r) for r in a.reps.split(",")]
    {"check": check, "fit": lambda: run_fit(reps), "score": lambda: score(reps)}[a.cmd]()
