"""T58: a real category's shelf (refrigerated juice, dunnhumby). TEST.md.

    python t58.py data   --runs shared:full:0          # local: survey + holdout (out/<cond>_<display>_r<rep>/)
    python t58.py fit    --runs shared:full:0          # Modal H100: the product's run(), premium settings
    python t58.py score  --runs shared:full:0          # local, one survey per process
    python t58.py summary

Runs are condition:display:rep; condition in world.CONDITIONS (none, shared), display full (25 per task) or drawn (8).
Scorers (Argmax, Logit, search) and diversion / launch helpers come from T41 / T41b; the world is this test's.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent / "T41"))
sys.path.insert(0, str(HERE))
try:                # local only: the Modal container needs just conjoint
    import t41        # noqa: E402  (also puts the conjoint source on the path)
    import t41b       # noqa: E402
    import world as W  # noqa: E402
except ModuleNotFoundError:
    pass

SEED = 58
GRID = np.round(np.arange(0.70, 5.501, 0.10), 2)
MULT = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
N_RESP, T_TASKS, N_HOLD = 2000, 15, 6
J_DRAWN = 8
K_KEEP = 12
COST_FRAC = 0.65
R_TRUTH, R_MODEL = 300_000, 100_000
RFC_SIG = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
RFC_G = [0.6, 0.8, 1.0, 1.2, 1.5]
NL_LAM = [1.0, 0.8, 0.6, 0.45, 0.3]
NL_MU = [1.0, 0.75, 0.5, 0.3]
ARMS_STD = ("sop_means", "rfc_means", "sop_draws", "rfc_draws", "nl")
GPU_TIMEOUT = 50 * 60


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------
def world():
    combos, base, share = W.shelf()
    nl = W.n_levels()
    have = {tuple(c) for c in combos}
    # (type, size) popularity on the shelf, by real share
    pop = {}
    for c, s in zip(combos, share):
        pop[(c[1], c[2])] = pop.get((c[1], c[2]), 0.0) + s
    cand, cprice = [], []
    for b in range(nl[0]):
        types = sorted({c[1] for c in combos if c[0] == b} | {1}, key=lambda t: -sum(v for k, v in pop.items() if k[0] == t))
        opts = [(t, z) for t in types for z in range(nl[2]) if (b, t, z) not in have]
        t, z = max(opts, key=lambda k: pop.get(k, 0.0))
        cand.append((b, t, z))
        same = [p for c, p in zip(combos, base) if c[1] == t and c[2] == z] or [p for c, p in zip(combos, base) if c[1] == t]
        cprice.append(float(np.median(same)))
    pool = np.r_[combos, np.array(cand)]
    pbase = np.r_[base, cprice]
    return dict(combos=combos, base=base, share=share, cand=np.array(cand), cand_base=np.array(cprice),
                pool=pool, pool_base=pbase, n_shelf=len(combos))


def snap(p):
    return GRID[np.abs(GRID[None] - np.asarray(p)[..., None]).argmin(-1)]


def design():
    from conjoint.cbc.design import Attribute, Design
    lv = W.levels()
    return Design(attributes=[Attribute("brand", lv["brand"]), Attribute("type", lv["type"]),
                              Attribute("size", lv["size"]), Attribute("price", [float(x) for x in GRID], kind="linear")],
                  none=True, price="price", meta=dict(study="T58: refrigerated juice (dunnhumby)", currency="USD"))


def x_products(d, combos, prices):
    gi = np.abs(GRID[None] - np.asarray(prices)[:, None]).argmin(1)
    return d.code(np.c_[combos, gi][None])[0, :-1]


def columns():
    """the 19 shelf products at base prices, then each candidate at each of 5 prices; margins."""
    w = world()
    combos = np.r_[w["combos"], np.repeat(w["cand"], 5, 0)]
    prices = np.r_[snap(w["base"]), snap((w["cand_base"][:, None] * MULT[None]).ravel())]
    base = np.r_[w["base"], np.repeat(w["cand_base"], 5)]
    return combos, prices, prices - COST_FRAC * base


def truth(cond):
    return W.Truth(json.loads((OUT / f"truth_{cond}.json").read_text())["theta"])


def run_dir(cond, display, rep):
    return OUT / f"{cond}_{display}_r{rep}"


# ---------------------------------------------------------------------------
# Survey
# ---------------------------------------------------------------------------
def task_utils(tr, pers, cmb, price, rng):
    """cmb (n, T, J, 3) level indices, price (n, T, J) for the shoppers in pers -> U (n, T, J), u0 (n, T)."""
    z, bp, w, _ = pers
    n, T, J = price.shape
    U = bp[:, None, None] * price
    for i, a in enumerate(W.ATTRS):
        L = z[a].shape[1]
        lv = z[a][:, None, :] + math.sqrt(tr.th["s"].get(a, 0.0) * W.TVAR) * rng.standard_normal((n, T, L))
        U = U + np.take_along_axis(lv, cmb[..., i], 2)
    U = U + math.sqrt(tr.own_var()) * rng.standard_normal((n, T, J))
    return U, w[:, None] + math.sqrt(W.TVAR) * rng.standard_normal((n, T))


def make_data(cond, display, rep):
    from conjoint.cbc.simulate import to_long
    w, d, tr = world(), design(), truth(cond)
    r_data, r_hold = [np.random.default_rng(s) for s in np.random.SeedSequence(
        [SEED, list(W.CONDITIONS).index(cond), ("full", "drawn").index(display), rep]).spawn(2)]
    pers = tr.persistent(r_data, N_RESP)
    npool = len(w["pool"])
    J = npool if display == "full" else J_DRAWN
    pick = np.argsort(r_data.random((N_RESP, T_TASKS, npool)), -1)[..., :J]
    cmb = w["pool"][pick]
    price = snap(w["pool_base"][pick] * MULT[r_data.integers(0, 5, pick.shape)])
    U, u0 = task_utils(tr, pers, cmb, price, r_data)
    y = np.where(U.max(-1) > u0, U.argmax(-1), J)
    gi = np.abs(GRID[None] - price.reshape(-1)[:, None]).argmin(1).reshape(price.shape)
    prof = np.concatenate([cmb, gi[..., None]], -1)
    # holdout: 6 fixed tasks in this display's format, the survey's shoppers, new shocks
    rh = np.random.default_rng([SEED, 7, ("full", "drawn").index(display)])
    hp = np.stack([rh.permutation(npool)[:J] for _ in range(N_HOLD)])
    hc = w["pool"][hp]
    hpr = snap(w["pool_base"][hp] * MULT[rh.integers(0, 5, hp.shape)])
    obs = []
    for i in range(N_HOLD):
        Uh, uh0 = task_utils(tr, pers, hc[i][None, None].repeat(N_RESP, 0), hpr[i][None, None].repeat(N_RESP, 0), r_hold)
        k = np.where(Uh[:, 0].max(1) > uh0[:, 0], Uh[:, 0].argmax(1), J)
        obs.append(np.bincount(k, minlength=J + 1) / N_RESP)
    o = run_dir(cond, display, rep)
    o.mkdir(parents=True, exist_ok=True)
    to_long(d, prof, y).to_csv(o / "responses.csv", index=False)
    d.save(o / "design.json")
    np.savez_compressed(o / "holdout.npz", combos=hc, prices=hpr, obs=np.array(obs))
    log(f"data {o.name}: none {float((y == J).mean()):.3f}, J {J}")
    return o


# ---------------------------------------------------------------------------
# Fit on an H100 (the product's run(), premium settings)
# ---------------------------------------------------------------------------
try:
    import modal
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("orthant-rfc-t58")

    @app.function(image=image, gpu="H100", timeout=GPU_TIMEOUT)
    def fit_h100(csv_text: str, design_dict: dict) -> dict:
        import pandas as pd
        from conjoint.cbc import mnp
        from conjoint.cbc.data import CbcData
        from conjoint.cbc.design import Design
        from conjoint.cbc.run import run

        t0 = time.time()
        D = CbcData.from_long(pd.read_csv(io.StringIO(csv_text)), Design.from_dict(design_dict))
        spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "type", "size"), M=1024, device="cuda",
                           dtype="float32", budget_mb=30000)
        res, resp, arrays = run(D, spec, hb_iters=20000, holdout_last=False, log=print)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        return dict(result=json.dumps(res), respondents_csv=resp.to_csv(index=False), arrays_npz=buf.getvalue(),
                    seconds=time.time() - t0)
except ModuleNotFoundError:
    app = None


def run_fits(runs):
    from conjoint.cbc.design import Design
    todo = [r for r in runs if not (run_dir(*r) / "result.json").exists()]
    if not todo:
        return
    with modal.enable_output(), app.run():
        calls = {r: fit_h100.spawn((run_dir(*r) / "responses.csv").read_text(),
                                   Design.load(run_dir(*r) / "design.json").to_dict()) for r in todo}
        for r, c in calls.items():
            o = run_dir(*r)
            try:
                out = c.get()
            except Exception as e:
                log(f"fit {o.name} failed: {type(e).__name__} {str(e)[:300]}")
                continue
            (o / "result.json").write_text(out["result"])
            (o / "respondents.csv").write_text(out["respondents_csv"])
            (o / "arrays.npz").write_bytes(out["arrays_npz"])
            log(f"fit {o.name}: {out['seconds'] / 60:.1f} min")


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------
def truth_scorer(cond):
    combos, prices, _ = columns()
    tr = truth(cond)
    rng = np.random.default_rng([SEED, 500, list(W.CONDITIONS).index(cond)])
    pers = tr.persistent(rng, R_TRUTH)
    U, u0 = tr.occasion(rng, pers, combos, prices)
    return t41.Argmax(U, u0)


def choson_scorer(o):
    from conjoint.cbc.optimizer import Shoppers
    from conjoint.cbc.simulator import Simulator
    sim = Simulator(json.loads((o / "result.json").read_text()))
    sh = Shoppers(sim, R=R_MODEL, seed=11)
    d = sim.design
    combos, prices, _ = columns()
    U = sh.beta @ x_products(d, combos, prices).T + sh.sd_product * sh.rng.standard_normal((R_MODEL, len(combos)))
    for a, s in sh.level_shock.items():
        U = U + s[:, combos[:, [x.name for x in d.attributes].index(a)]]
    return t41.Argmax(U, sh.none_u)


def hb_rows(o):
    import pandas as pd
    d = design()
    B = pd.read_csv(o / "respondents.csv")[[f"hb:{n}" for n in d.names]].to_numpy(float)
    with np.load(o / "arrays.npz") as z:
        Bd = z["hb_draws"].astype(np.float32)
    return B, Bd.transpose(1, 0, 2).reshape(-1, Bd.shape[-1])


def rfc_utils(B, R_l, sig, combos, X, rng):
    V = np.repeat((B @ X.T).astype(np.float32), R_l, 0)
    v0 = np.repeat(B[:, -1], R_l)
    if sig > 0:
        for a, L in enumerate(W.n_levels()):
            V += sig * rng.standard_normal((len(V), L)).astype(np.float32)[:, combos[:, a]]
        v0 = v0 + math.sqrt(3) * sig * rng.standard_normal(len(V))
    return V, v0


def holdout_mae(P_fn, o):
    h = np.load(o / "holdout.npz")
    return float(np.mean([np.abs(P_fn(h["combos"][i], h["prices"][i]).mean(0) - h["obs"][i]).mean()
                          for i in range(N_HOLD)]))


def softmax_rows(U):
    P = np.exp(U - U.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def tune_rfc(B, R_l, o, seed):
    d, best = design(), None
    for sig in RFC_SIG:
        for g in RFC_G:
            def P(c, p, sig=sig, g=g):
                V, v0 = rfc_utils(B, R_l, sig, c, x_products(d, c, p), np.random.default_rng(seed))
                return softmax_rows(np.c_[V, v0] / g)
            m = holdout_mae(P, o)
            if best is None or m < best[2]:
                best = (sig, g, m)
    return dict(sig=best[0], g=best[1], mae=best[2])


# nested logit: tree type -> brand (top nest = type, sub-nest = type x brand), none its own nest
def nl_groups(combos):
    nb = W.n_levels()[0]
    return combos[:, 1], combos[:, 1] * nb + combos[:, 0]


def nl_probs(V, v0, combos, lam, mu):
    top, sub = nl_groups(combos)
    us, si = np.unique(sub, return_inverse=True)
    ut, ti = np.unique(top, return_inverse=True)
    sub_top = np.zeros(len(us), int)
    sub_top[si] = ti
    c = np.maximum(V.max(1), v0)[:, None]
    a = np.exp((V - c) / mu)
    S = np.zeros((len(V), len(us)))
    np.add.at(S.T, si, a.T)
    e = np.exp(mu * np.log(np.maximum(S, 1e-300)) / lam)
    E = np.zeros((len(V), len(ut)))
    np.add.at(E.T, sub_top, e.T)
    top_w = np.exp(lam * np.log(np.maximum(E, 1e-300)))
    w0 = np.exp(v0[:, None] - c)
    den = top_w.sum(1, keepdims=True) + w0
    P = (a / S[:, si]) * (e / E[:, sub_top])[:, si] * (top_w / den)[:, sub_top[si]]
    return np.c_[P, (w0 / den)[:, 0]]


def fit_nl(o):
    """pooled nested logit by ML: grid over (lam, mu) with the means re-fitted at each (L-BFGS), best LL."""
    import pandas as pd
    import torch
    from conjoint.cbc.data import CbcData
    d = design()
    D = CbcData.from_long(pd.read_csv(o / "responses.csv"), d)
    X = torch.as_tensor(D.X.reshape(-1, D.X.shape[2], D.X.shape[3]))
    y = D.y.reshape(-1)
    lv = W.levels()
    prof = D.profiles.reshape(-1, D.profiles.shape[2], D.profiles.shape[3])[..., :3]
    J = prof.shape[1]
    nb, nt = len(lv["brand"]), len(lv["type"])
    top = torch.as_tensor(prof[..., 1])
    sub = torch.as_tensor(prof[..., 1] * nb + prof[..., 0])
    yt = torch.as_tensor(y)
    best = None
    for lam in NL_LAM:
        for mf in NL_MU:
            mu = lam * mf
            b = torch.zeros(X.shape[2], dtype=torch.float64, requires_grad=True)

            def nll():
                V = X @ b
                c = V.max(1, keepdim=True).values.detach()
                Vp = V[:, :J] - c
                a = torch.exp(Vp / mu)
                S = torch.zeros(len(V), nt * nb, dtype=torch.float64).scatter_add(1, sub, a)
                e = torch.exp(mu * torch.log(S.clamp_min(1e-300)) / lam) * (S > 0)
                E = e.reshape(len(V), nt, nb).sum(2)
                topw = torch.exp(lam * torch.log(E.clamp_min(1e-300))) * (E > 0)
                den = topw.sum(1) + torch.exp(V[:, J] - c[:, 0])
                k = yt < J
                yi = yt.clamp_max(J - 1)
                g_sub = sub.gather(1, yi[:, None])[:, 0]
                g_top = top.gather(1, yi[:, None])[:, 0]
                lp = (Vp.gather(1, yi[:, None])[:, 0] / mu - torch.log(S.gather(1, g_sub[:, None])[:, 0])
                      + mu * torch.log(S.gather(1, g_sub[:, None])[:, 0]) / lam - torch.log(E.gather(1, g_top[:, None])[:, 0])
                      + lam * torch.log(E.gather(1, g_top[:, None])[:, 0]) - torch.log(den))
                ln = V[:, J] - c[:, 0] - torch.log(den)
                return -torch.where(k, lp, ln).sum()

            opt = torch.optim.LBFGS([b], lr=1, max_iter=300, tolerance_grad=1e-7, tolerance_change=1e-10,
                                    history_size=30, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                L = nll()
                L.backward()
                return L
            opt.step(closure)
            v = float(nll())
            if best is None or v < best[0]:
                best = (v, b.detach().numpy().copy(), lam, mu)
    return dict(nll=best[0], b=best[1].tolist(), lam=best[2], mu=best[3])


class Probs:
    """probability arm: utilities V (R, C) over the columns, v0 (R,), optional nests."""
    kind = "probs"

    def __init__(self, V, v0, combos, lam=1.0, mu=1.0):
        self.V, self.v0, self.combos, self.lam, self.mu = V, v0, combos, lam, mu

    def probs(self, cols):
        cols = list(cols)
        if self.lam == 1 and self.mu == 1:
            return softmax_rows(np.c_[self.V[:, cols], self.v0])
        return nl_probs(self.V[:, cols], self.v0, self.combos[cols], self.lam, self.mu)

    def value(self, cols, mg):
        return float((self.probs(cols)[:, :-1] * mg[list(cols)]).sum(1).mean())

    def swap_values(self, ins, outs, mg):
        out = np.empty((len(ins), len(outs)))
        for a in range(len(ins)):
            for b, c in enumerate(outs):
                cols = list(ins)
                cols[a] = c
                out[a, b] = self.value(cols, mg)
        return out

    def add_values(self, ins, outs, mg):
        return np.array([self.value(list(ins) + [c], mg) for c in outs])

    def drop_values(self, ins, mg):
        return np.array([self.value([c for c in ins if c != x], mg) for x in ins])


def probs(f, cols):
    return f.probs(cols) if f.kind == "probs" else t41b.probs(f, cols)


def diversion(f, cols):
    if f.kind != "probs":
        return t41b.diversion(f, cols)
    n = len(cols)
    s = probs(f, cols).mean(0)
    D = np.zeros((n, n + 1))
    for j in range(n):
        s2 = probs(f, [c for i, c in enumerate(cols) if i != j]).mean(0)
        D[j, [k for k in range(n + 1) if k != j]] = (s2 - np.delete(s, j)) / s[j]
    return D


def own_value(f, own, comp, mg, extra=None):
    if f.kind != "probs":
        return t41b.own_value(f, own, comp, mg, extra)
    out = []
    for cols in own:
        cols = list(cols) + ([extra] if extra is not None else [])
        P = probs(f, cols + list(comp)).mean(0)
        out.append(float((P[:len(cols)] * mg[cols]).sum()))
    return np.array(out)


def launch_parts(f, own, comp, cand, mg):
    v0, v1 = own_value(f, [own], comp, mg)[0], own_value(f, [own], comp, mg, extra=cand)[0]
    s0, s1 = probs(f, own + comp).mean(0), probs(f, own + comp + [cand]).mean(0)
    no, vol = len(own), probs(f, own + comp + [cand]).mean(0)[-2]
    return dict(gain=float(v1 - v0), canni=float((s0[:no].sum() - s1[:no].sum()) / vol) if vol > 0 else 0.0)


def std_scorers(o):
    d = design()
    combos, prices, _ = columns()
    X = x_products(d, combos, prices)
    B, Bd = hb_rows(o)
    tm, td = tune_rfc(B, 50, o, 7000), tune_rfc(Bd, 2, o, 7100)
    out = {"sop_means": t41.Logit(B @ X.T, B[:, -1]), "sop_draws": t41.Logit(Bd @ X.T, Bd[:, -1])}
    V, v0 = rfc_utils(B, 50, tm["sig"], combos, X, np.random.default_rng(900))
    out["rfc_means"] = t41.Logit(V / tm["g"], v0 / tm["g"])
    V, v0 = rfc_utils(Bd, 2, td["sig"], combos, X, np.random.default_rng(901))
    out["rfc_draws"] = t41.Logit(V / td["g"], v0 / td["g"])
    nl = fit_nl(o)
    b = np.array(nl["b"])
    out["nl"] = Probs((X @ b)[None], np.array([b[-1]]), combos, nl["lam"], nl["mu"])
    return out, dict(rfc_means=tm, rfc_draws=td, nl={k: v for k, v in nl.items() if k != "b"})


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------
def truth_cache(cond):
    f = OUT / f"truthbest_{cond}.json"
    if f.exists():
        return json.loads(f.read_text())
    T = truth_scorer(cond)
    _, _, mg = columns()
    w = world()
    n = w["n_shelf"]
    shelf = list(range(n))
    keep, v = t41.search(T, shelf, K_KEEP, mg)
    Dt = diversion(T, shelf)
    launches = {}
    for b in range(W.n_levels()[0]):
        own = [j for j in shelf if w["combos"][j, 0] == b]
        comp = [j for j in shelf if j not in own]
        launches[b] = launch_parts(T, own, comp, n + 5 * b + 2, mg)
    out = dict(d1_keep=keep, d1_value=v, full_value=T.value(shelf, mg), diversion=Dt.tolist(), launches=launches)
    f.write_text(json.dumps(out))
    return out


def score(cond, display, rep):
    o = run_dir(cond, display, rep)
    tb = truth_cache(cond)
    T = truth_scorer(cond)
    combos, _, mg = columns()
    w = world()
    n = w["n_shelf"]
    shelf = list(range(n))
    Dt = np.array(tb["diversion"])
    same = {a: combos[:n, i][:, None] == combos[:n, i][None, :] for i, a in enumerate(W.ATTRS)}
    frac = lambda D: {a: float((D[:, :n] * same[a]).sum(1).mean()) for a in same} | dict(none=float(D[:, n].mean()))  # noqa: E731
    arms, tune = std_scorers(o)
    arms["choson"] = choson_scorer(o)
    res = dict(cond=cond, display=display, rep=rep, tune=tune, truth_div=frac(Dt), arms={})
    for name in list(arms):
        f = arms.pop(name)
        t0 = time.time()
        D = diversion(f, shelf)
        lau = {}
        for b in range(W.n_levels()[0]):
            own = [j for j in shelf if combos[j, 0] == b]
            comp = [j for j in shelf if j not in own]
            lp, lt = launch_parts(f, own, comp, n + 5 * b + 2, mg), tb["launches"][str(b)]
            lau[b] = dict(canni_err=100 * abs(lp["canni"] - lt["canni"]), gain_err=100 * (lp["gain"] / lt["gain"] - 1))
        keep, v = t41.search(f, shelf, K_KEEP, mg, seed=rep)
        tv = T.value(keep, mg)
        res["arms"][name] = dict(div=frac(D), div_tv=float(100 * 0.5 * np.abs(D - Dt).sum(1).mean()),
                                 canni_err=float(np.mean([x["canni_err"] for x in lau.values()])),
                                 gain_err=float(np.mean([abs(x["gain_err"]) for x in lau.values()])),
                                 launches=lau, d1_keep=keep, d1_own=v, d1_true=tv, seconds=time.time() - t0)
        log(f"{o.name} {name:10s}: diversion off {res['arms'][name]['div_tv']:.1f}%  canni err "
            f"{res['arms'][name]['canni_err']:.1f} pts  D1 true {tv:.4f} own {v:.4f}")
    (o / "score.json").write_text(json.dumps(res, indent=1))
    return res


def summary():
    from scipy import stats
    out = {}
    for cond in W.CONDITIONS:
        tb = truth_cache(cond) if (OUT / f"truthbest_{cond}.json").exists() else None
        for display in ("full", "drawn"):
            rs = [json.loads(f.read_text()) for f in sorted(OUT.glob(f"{cond}_{display}_r*/score.json"))]
            if not rs:
                continue
            k = len(rs)
            best = max([tb["d1_value"]] + [a["d1_true"] for r in rs for a in r["arms"].values()])
            arms = ("choson",) + ARMS_STD
            row = {}
            for a in arms:
                reg = [100 * (best - r["arms"][a]["d1_true"]) / best for r in rs]
                fc = [100 * (r["arms"][a]["d1_own"] / r["arms"][a]["d1_true"] - 1) for r in rs]
                row[a] = dict(div_tv=[r["arms"][a]["div_tv"] for r in rs], canni_err=[r["arms"][a]["canni_err"] for r in rs],
                              gain_err=[r["arms"][a]["gain_err"] for r in rs], regret=reg, forecast=fc,
                              div={x: float(np.mean([r["arms"][a]["div"][x] for r in rs])) for x in rs[0]["truth_div"]})

            def paired(m, a):
                dd = np.array(row[a][m]) - np.array(row["choson"][m])
                se = float(dd.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan")
                h = stats.t.ppf(0.975, k - 1) * se if k > 1 else float("nan")
                return dict(delta=float(dd.mean()), se=se, ci=[float(dd.mean() - h), float(dd.mean() + h)])
            res = dict(n=k, truth_div=rs[0]["truth_div"], arms={a: {m: (float(np.mean(v)) if isinstance(v, list) else v)
                                                                    for m, v in row[a].items()} for a in arms})
            for m in ("div_tv", "canni_err", "regret"):
                bs = min(ARMS_STD, key=lambda a: np.mean(row[a][m]))
                res[f"vs_best_{m}"] = dict(best=bs, **paired(m, bs))
            fcd = {a: float(np.mean(np.abs(row[a]["forecast"]))) for a in arms}
            res["abs_forecast"] = fcd
            out[f"{cond}/{display}"] = res
            print(f"\n{cond} / {display}: {k} surveys; truth diversion {json.dumps({x: round(v, 3) for x, v in rs[0]['truth_div'].items()})}")
            for a in arms:
                r = res["arms"][a]
                print(f"  {a:10s} diversion off {r['div_tv']:5.1f}%  canni err {r['canni_err']:5.1f}  gain err {r['gain_err']:5.1f}%"
                      f"  regret {r['regret']:.3f}  |forecast| {fcd[a]:.1f}%  same type {r['div']['type']:.3f} brand {r['div']['brand']:.3f}")
            for m in ("div_tv", "canni_err", "regret"):
                v = res[f"vs_best_{m}"]
                print(f"  {m}: best standard {v['best']}, minus Choson {v['delta']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def parse_runs(s):
    return [(x.split(":")[0], x.split(":")[1], int(x.split(":")[2])) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "fit", "score", "summary", "truth"])
    ap.add_argument("--runs", default="shared:full:0")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.stage == "data":
        for r in parse_runs(a.runs):
            make_data(*r)
    elif a.stage == "fit":
        run_fits(parse_runs(a.runs))
    elif a.stage == "truth":
        for c in W.CONDITIONS:
            truth_cache(c)
    elif a.stage == "score":
        for r in parse_runs(a.runs):
            score(*r)
    else:
        summary()
