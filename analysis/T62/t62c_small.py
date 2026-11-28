"""T62c follow-ups (TEST.md "T62c small tests"): why does the probit find a near-twin share on the null?

A: finish step 1's panel fit (null, seed 1) in float64 from its saved estimate, logging the group share; and the
   same model with no shares, for the likelihood comparison. One H100 each.
B: mains only, the probit's own world: normal errors, no near-twins, no lasting tastes. Does the fit find a group
   share? Modal CPU, 3 seeds.

    PYTHONPATH=~/projects/conjoint/src modal run t62c_small.py::test_a
    PYTHONPATH=~/projects/conjoint/src modal run t62c_small.py::test_b
"""
import json
import time
from pathlib import Path

import numpy as np

import t62

HERE = Path(__file__).resolve().parent

try:
    import modal
    app = modal.App("orthant-rfc-t62c-small")
    image = t62.image.add_local_python_source("t62")
except (ImportError, AttributeError):
    app = None


class Logged:
    """A likelihood wrapper that prints LL and the error shares every `every` evaluations."""

    def __init__(self, lik, menu, spec, t0, every=25):
        self.lik, self.menu, self.spec, self.t0, self.every, self.n = lik, menu, spec, t0, every, 0
        self.N, self.P = lik.N, lik.P
        self.trace = []

    def set_order(self, th):
        self.lik.set_order(th)

    def __call__(self, th, grad=True):
        from conjoint.mbc import sections as sx
        ll, g = self.lik(th, grad)
        self.n += 1
        if self.n % self.every == 1:
            _, _, _, sh = sx.params(self.menu, th, self.spec)
            row = dict(eval=self.n, s=round(time.time() - self.t0), ll=round(float(ll.sum()), 2),
                       group=round(sh["group"], 4), occasion=round(sh["occasion"], 4))
            self.trace.append(row)
            print(json.dumps(row), flush=True)
        return ll, g


def finish_a(shares, th1=None):
    """Test A: float64 panel fit from step 1's estimate (shares dropped for the no-shares arm), to convergence."""
    import torch
    from conjoint.cbc import mnp
    from conjoint.mbc import sections as sx
    torch.set_num_threads(4)
    th1 = np.array(th1 if th1 is not None else json.loads((HERE / "a_theta.json").read_text()))   # step 1's estimate
    th0 = th1 if shares else th1[:-2]
    price, bought = t62.survey("null", 1, 1000, 10)
    m = t62.menu()
    D = sx.SectionData(m, price, bought)
    spec = sx.make_spec(shares=shares, M=1024, likelihood="panel", taste="full", dtype="float64", device="cuda",
                        budget_mb=24000)
    Xd, G, pad = D.arrays()
    G = G[sx._share_idx(shares)]
    t0 = time.time()
    lik = Logged(mnp.PanelLik(Xd, G, spec, pad=pad), m, spec, t0)
    f = mnp.fit(lik, th0, max_iter=1500, max_rounds=3)
    sim = sx.Simulator(m, f["theta"], spec, n=200_000, seed=1)
    point = t62.readout(lambda p, av: sim.play(p, av).mean(0))
    _, _, _, sh = sx.params(m, f["theta"], spec)
    return dict(shares_arm=list(shares), ll=f["ll"], converged=f["converged"], message=f["message"],
                n_eval=f["n_eval"], rounds=f["rounds"], seconds=time.time() - t0, shares=sh, metrics=point,
                theta=np.asarray(f["theta"]).tolist(), trace=lik.trace)


def world_b(seed, n=1000, t=10, noise="normal"):
    """Mains only, no group, no tastes. noise "normal" (variance = Gumbel's): the probit's own null (B);
    "gumbel": logit's (C)."""
    from conjoint.cbc.simulate import TVAR
    rng = np.random.default_rng(100 + seed)
    k = len(t62.MAINS)
    base = t62.BASE[t62.MAINS]
    price = base * t62.LEVELS[rng.integers(0, 3, (n, t, k))]
    if noise == "gumbel":
        e, none = rng.gumbel(size=(n, t, k)), rng.gumbel(size=(n, t))
    else:
        e, none = np.sqrt(TVAR) * rng.standard_normal((n, t, k)), np.sqrt(TVAR) * rng.standard_normal((n, t))
        if noise.startswith("mix"):                       # "mix0.5": per-item random spread, known s_item (recovery)
            sg = float(noise[3:])
            e = e * np.exp(sg * rng.standard_normal((n, t, k)) - sg ** 2)
            none = none * np.exp(sg * rng.standard_normal((n, t)) - sg ** 2)
    U = t62.ALPHA[t62.MAINS] + t62.SLOPE["main"] * np.log(price / base) + e
    best = U.argmax(-1)
    buy = U.max(-1) > none
    bought = np.zeros((n, t, k), bool)
    bought[np.arange(n)[:, None], np.arange(t)[None], best] = buy
    return price, bought


def run_b(seed, noise="normal", n=1000, mix=(), M=512, device="cpu", budget_mb=400):
    import torch
    from conjoint.mbc import sections as sx
    torch.set_num_threads(4)
    price, bought = world_b(seed, n=n, noise=noise)
    m = sx.Menu(items=[t62.ITEMS[j] for j in t62.MAINS], section=["main"] * len(t62.MAINS), pick={"main": "one"},
                group=[t62.GROUP[j] for j in t62.MAINS])
    D = sx.SectionData(m, price, bought)
    t0 = time.time()
    spec = sx.make_spec(shares=("group", "occasion"), M=M, taste="none", mix=tuple(mix), device=device,
                        budget_mb=budget_mb)
    f = sx.fit(D, spec, ranges=True)
    _, _, _, sh = sx.params(m, f["theta"], spec)
    # share CIs: delta method is awkward on the softmax scale; draw theta from the sandwich and map to shares
    rng = np.random.default_rng(seed)
    V = (f["V"] + f["V"].T) / 2
    w, U = np.linalg.eigh(V)
    Lv = U * np.sqrt(np.clip(w, 0, None))
    dr = [sx.params(m, f["theta"] + Lv @ rng.standard_normal(len(w)), spec)[3] for _ in range(2000)]
    ci = {a: [round(float(np.percentile([d[a] for d in dr], q)), 4) for q in (2.5, 97.5)] for a in sh}
    sg = sx.mix_sigmas(f["theta"], spec)
    sd = [sx.mix_sigmas(f["theta"] + Lv @ rng.standard_normal(len(w)), spec) for _ in range(2000)]
    sg_ci = {a: [round(float(np.percentile([d[a] for d in sd], q)), 4) for q in (2.5, 97.5)] for a in sg}
    return dict(seed=seed, noise=noise, n=n, mix=list(mix), M=M, sigma=sg, sigma_ci=sg_ci,
                shares=sh, shares_ci=ci, ll=f["ll"], converged=f["converged"],
                at_bounds=f["at_bounds"], seconds=time.time() - t0, buy_rate=float(bought.any(-1).mean()))


# ---------------------------------------------------------------------------- D: mains only with lasting tastes
def mains_menu():
    from conjoint.mbc import sections as sx
    return sx.Menu(items=[t62.ITEMS[j] for j in t62.MAINS], section=["main"] * len(t62.MAINS), pick={"main": "one"},
                   group=[t62.GROUP[j] for j in t62.MAINS])


def d_choose(a, c, logp, e, none, avail):
    U = np.where(avail, a + c * logp + e, -np.inf)
    best = U.argmax(-1)
    out = np.zeros(U.shape, bool)
    np.put_along_axis(out, best[..., None], (U.max(-1) > none)[..., None], -1)
    return out


def d_noise(rng, shape, k, noise, kind="null"):
    from conjoint.cbc.simulate import TVAR
    if noise == "gumbel":
        e, none = rng.gumbel(size=shape + (k,)), rng.gumbel(size=shape)
        if kind == "twin":                    # T62's twin truth on the mains: a t(3) shock per near-twin group
            gr = [t62.GROUP[j] for j in t62.MAINS]
            for g in ("beef", "chicken"):
                e[..., [i for i, x in enumerate(gr) if x == g]] += (rng.standard_t(3, size=shape)
                                                                     * np.sqrt(t62.GV / 3))[..., None]
        return e, none
    return np.sqrt(TVAR) * rng.standard_normal(shape + (k,)), np.sqrt(TVAR) * rng.standard_normal(shape)


def world_d(seed, n=1000, t=10, noise="gumbel"):
    """Mains only, T62's lasting tastes (the two factors and the item part, mains columns; slope spread) and no
    near-twins; noise gumbel (the null's) or normal (control)."""
    rng = np.random.default_rng(200 + seed)
    k = len(t62.MAINS)
    base = t62.BASE[t62.MAINS]
    price = base * t62.LEVELS[rng.integers(0, 3, (n, t, k))]
    a, c = t62.tastes(rng, n)
    a, c = a[:, t62.MAINS], c[:, [0]]
    e, none = d_noise(rng, (n, t), k, noise)
    return price, d_choose(a[:, None], c[:, None], np.log(price / base), e, none, np.ones((n, t, k), bool))


def world_s(seed, n=1000, t=10, noise="gumbel", out=(2, 3), kind="null"):
    """D's customers (same draws as world_d), with 2 or 3 mains sold out at random on each menu -> price, bought,
    avail."""
    rng = np.random.default_rng(200 + seed)
    k = len(t62.MAINS)
    base = t62.BASE[t62.MAINS]
    price = base * t62.LEVELS[rng.integers(0, 3, (n, t, k))]
    a, c = t62.tastes(rng, n)
    a, c = a[:, t62.MAINS], c[:, [0]]
    e, none = d_noise(rng, (n, t), k, noise, kind)
    r2 = np.random.default_rng(300 + seed)
    n_out = r2.integers(out[0], out[1] + 1, (n, t))
    rank = r2.random((n, t, k)).argsort(-1).argsort(-1)
    avail = rank >= n_out[..., None]
    return price, d_choose(a[:, None], c[:, None], np.log(price / base), e, none, avail), avail


def d_truth_div(seed, noise, pop=400_000, kind="null"):
    rng = np.random.default_rng(9200 + seed)
    k = len(t62.MAINS)
    a, c = t62.tastes(rng, pop)
    a, c = a[:, t62.MAINS], c[:, [0]]
    e, none = d_noise(rng, (pop,), k, noise, kind)
    rates = lambda av: d_choose(a, c, 0.0, e, none, av).mean(0)
    return d_div(rates)


def d_div(rates):
    """Cut each of T62's 4 mains: share of its lost buyers going to its own group."""
    k = len(t62.MAINS)
    b = rates(np.ones(k, bool))
    out = {}
    for j in t62.CUT:
        av = np.ones(k, bool)
        av[j] = False
        r = rates(av)
        grp = [g for g in range(k) if t62.GROUP[g] == t62.GROUP[j] and g != j]
        out[f"cut{j}_div"] = float((r[grp] - b[grp]).sum() / b[j])
    return out


def run_d(seed, noise, mode, mix=()):
    import torch
    from conjoint.mbc import sections as sx
    torch.set_num_threads(4)
    price, bought = world_d(seed, noise=noise)
    m = mains_menu()
    D = sx.SectionData(m, price, bought)
    t0 = time.time()
    if mode == "panel":
        spec = sx.make_spec(shares=("group", "occasion"), M=1024, likelihood="panel", taste="full", device="cuda",
                            budget_mb=24000, mix=tuple(mix))
    else:
        spec = sx.make_spec(shares=("group", "occasion"), M=512, mix=tuple(mix))
    f = sx.fit(D, spec, ranges=True)
    secs = time.time() - t0
    _, _, _, sh = sx.params(m, f["theta"], spec)
    rng = np.random.default_rng(seed)
    V = (f["V"] + f["V"].T) / 2
    w, U = np.linalg.eigh(V)
    Lv = U * np.sqrt(np.clip(w, 0, None))
    dr = [sx.params(m, f["theta"] + Lv @ rng.standard_normal(len(w)), spec)[3] for _ in range(2000)]
    ci = {a: [round(float(np.percentile([d[a] for d in dr], q)), 4) for q in (2.5, 97.5)] for a in sh}
    sg = sx.mix_sigmas(f["theta"], spec)
    sd = [sx.mix_sigmas(f["theta"] + Lv @ rng.standard_normal(len(w)), spec) for _ in range(2000)]
    sg_ci = {a: [round(float(np.percentile([d[a] for d in sd], q)), 4) for q in (2.5, 97.5)] for a in sg}
    sim = sx.Simulator(m, f["theta"], spec, n=400_000, seed=seed)
    return dict(seed=seed, noise=noise, mode=mode, mix=list(mix), sigma=sg, sigma_ci=sg_ci,
                shares=sh, shares_ci=ci, ll=f["ll"], converged=f["converged"],
                at_bounds=f["at_bounds"], seconds=secs, div=d_div(lambda av: sim.play(avail=av).mean(0)),
                true_div=d_truth_div(seed, noise))


def taste_truth_fix(P, spec):
    """theta index -> value for the factor taste block at D's truth (T62's two factors on the mains, item sd 0.6,
    slope sd 0.4)."""
    from conjoint.cbc import mnp
    lam = np.zeros((P, 2))
    lam[:len(t62.MAINS)] = t62.LOAD[t62.MAINS]
    i, j = mnp._lam_idx(P, 2)
    vals = np.r_[lam[i, j], np.log(np.r_[np.full(len(t62.MAINS), t62.SD_ITEM), t62.SD_SLOPE])]
    return {P + k: float(v) for k, v in enumerate(vals)}


def run_t(seed, noise, arm):
    """D's customers, per person, tastes as 2 factors: arm "truth" holds them at the truth, "factor2" estimates
    them (instead of the full 11 x 11 Cholesky)."""
    import torch
    from conjoint.mbc import sections as sx
    kind = "twin" if arm.startswith("twin") else "null"
    if arm.startswith("soldout") or arm.startswith("twin"):
        price, bought, avail = world_s(seed, noise=noise, kind=kind)
    else:
        (price, bought), avail = world_d(seed, noise=noise), None
    m = mains_menu()
    D = sx.SectionData(m, price, bought, avail=avail)
    t0 = time.time()
    spec = sx.make_spec(shares=() if arm.endswith("noshare") else ("group", "occasion"), M=1024, likelihood="panel",
                        taste="factor", n_factors=2, device="cuda", budget_mb=24000,
                        noise="gumbel" if arm == "gmix" else "normal")
    fix = taste_truth_fix(m.P, spec) if arm == "truth" else None
    f = sx.fit(D, spec, ranges=True, fix=fix)
    secs = time.time() - t0
    _, _, _, sh = sx.params(m, f["theta"], spec)
    rng = np.random.default_rng(seed)
    V = (f["V"] + f["V"].T) / 2
    w, U = np.linalg.eigh(V)
    Lv = U * np.sqrt(np.clip(w, 0, None))
    dr = [sx.params(m, f["theta"] + Lv @ rng.standard_normal(len(w)), spec)[3] for _ in range(2000)]
    ci = {a: [round(float(np.percentile([d[a] for d in dr], q)), 4) for q in (2.5, 97.5)] for a in sh}
    b, L, _, _ = sx.params(m, f["theta"], spec)
    Om = L @ L.T
    sim = sx.Simulator(m, f["theta"], spec, n=400_000, seed=seed)
    return dict(seed=seed, noise=noise, mode="panel", arm=arm, shares=sh, shares_ci=ci, ll=f["ll"],
                converged=f["converged"], at_bounds=f["at_bounds"], seconds=secs,
                beef_taste_cov=float(Om[:4, :4][~np.eye(4, dtype=bool)].mean()), taste_sd=np.sqrt(np.diag(Om)).tolist(),
                div=d_div(lambda av: sim.play(avail=av).mean(0)), true_div=d_truth_div(seed, noise, kind=kind))


def run_hb(seed, kind, iters=20000):
    """The head-to-head (TEST.md "T62c head-to-head"): Sawtooth-style HB MNL on the mains with sold-out items
    excluded, on the same sold-out surveys as test_so / test_so2 / test_tw (Gumbel customers). Cut diversion per
    kept draw -> point (mean of rates) and 95% range."""
    import torch
    from conjoint.cbc.hb import fit_hb
    torch.set_num_threads(4)
    price, bought, avail = world_s(seed, noise="gumbel", kind=kind)
    k = len(t62.MAINS)
    logp = np.log(price / t62.BASE[t62.MAINS])
    y = np.where(bought.any(-1), bought.argmax(-1), k)
    av = np.concatenate([avail, np.ones(avail.shape[:2] + (1,), bool)], -1)
    t0 = time.time()
    h = fit_hb(t62.X_pickone(list(range(k)), logp), y, iters=iters, seed=seed, avail=av)
    secs = time.time() - t0
    Dr = np.asarray(h["draws"][np.linspace(0, len(h["draws"]) - 1, 100).round().astype(int)], float)
    X0 = t62.X_pickone(list(range(k)), np.zeros(k))                         # base prices

    def rates(a):                                                           # (S, k) buy rates, availability a
        neg = np.r_[np.where(a, 0.0, -np.inf), 0.0]
        return t62.softmax(Dr @ X0.T + neg)[..., :-1].mean(1)
    R = {"base": rates(np.ones(k, bool))}
    for j in t62.CUT:
        a = np.ones(k, bool)
        a[j] = False
        R[j] = rates(a)
    div, rng_ = {}, {}
    for j in t62.CUT:
        grp = [g for g in range(k) if t62.GROUP[g] == t62.GROUP[j] and g != j]
        d = (R[j][:, grp] - R["base"][:, grp]).sum(-1) / R["base"][:, j]
        pt = (R[j].mean(0)[grp] - R["base"].mean(0)[grp]).sum() / R["base"].mean(0)[j]
        div[f"cut{j}_div"] = float(pt)
        rng_[f"cut{j}_div"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return dict(seed=seed, noise="gumbel", kind=kind, arm="hb", div=div, ranges=rng_, seconds=secs,
                true_div=d_truth_div(seed, "gumbel", kind=kind))


def rescore(th, groups=(None, 0.2, 0.0), plan=((1024, (0, 1, 2, 3)), (16384, (0, 1)), (65536, (0,)))):
    """Test R: is the panel likelihood's preference for the group share a simulation artifact? At A's fitted
    estimate and at the same estimate with the group share moved (other parameters fixed; the item share absorbs
    the difference), the simulated LL at several Sobol sizes M and scrambling seeds, no gradient. If
    LL(fitted) - LL(group 0) shrinks as M grows, the preference comes from GHK bias."""
    import math
    import torch
    from dataclasses import replace
    from conjoint.cbc import mnp
    from conjoint.mbc import sections as sx
    th = np.asarray(th, float)
    price, bought = t62.survey("null", 1, 1000, 10)
    m = t62.menu()
    D = sx.SectionData(m, price, bought)
    shares = ("group", "occasion")
    base = sx.make_spec(shares=shares, M=1024, likelihood="panel", taste="full", dtype="float64", device="cuda")
    Xd, G, pad = D.arrays()
    G = G[sx._share_idx(shares)]
    _, _, _, sh = sx.params(m, th, base)
    pts = {}
    for g in groups:
        t = th.copy()
        if g is not None:                     # shares = softmax([u_g, u_o, 0]): keep occasion and item's ratio fixed
            gg = max(g, 3e-4)
            rest = 1 - gg
            o, i = sh["occasion"] / (sh["occasion"] + sh["item"]), sh["item"] / (sh["occasion"] + sh["item"])
            t[-2], t[-1] = math.log(gg / (rest * i)), math.log(max(rest * o, 1e-6) / (rest * i))
        pts["fitted" if g is None else f"group {g}"] = t
    out = dict(shares={k: sx.params(m, t, base)[3] for k, t in pts.items()}, ll=[])
    t0 = time.time()
    for M, seeds in plan:
        for sd in seeds:
            spec = replace(base, M=M, seed=sd, chunk=max(1, int(40_000 * 2 ** 20 // (60 * M * 210))))
            lik = mnp.PanelLik(Xd, G, spec, pad=pad)
            lik.set_order(pts["fitted"])                  # one order for all points, as in a fit
            for k, t in pts.items():
                ll, _ = lik(t, grad=False)
                row = dict(M=M, seed=sd, point=k, ll=float(ll.sum()), s=round(time.time() - t0))
                out["ll"].append(row)
                print(json.dumps(row), flush=True)
            del lik
            torch.cuda.empty_cache()
    return out


if app is not None:
    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=900)
    def r_remote(th):
        return rescore(th)

    @app.local_entrypoint()
    def test_r():
        th = json.loads((HERE / "out_c_a.json").read_text())[0]["theta"]
        r = r_remote.remote(th)
        (HERE / "out_c_r.json").write_text(json.dumps(r, indent=1))

    @app.function(image=image, cpu=8, memory=16384, timeout=2400)
    def e_remote(seed, n):
        import torch
        torch.set_num_threads(8)
        return run_b(seed, "gumbel", n)

    @app.function(image=image, cpu=4, memory=8192, timeout=900)
    def d_cpu(seed, noise):
        return run_d(seed, noise, "task")

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=450)
    def d_gpu(seed, noise):
        return run_d(seed, noise, "panel")

    def _collect(calls, path):
        out = []
        for c, call in calls:
            try:
                out.append(call.get())
            except Exception as e:
                out.append(dict(cfg=list(c), error=f"{type(e).__name__}: {str(e)[:300]}"))
            path.write_text(json.dumps(out, indent=1))
            print(json.dumps({k: out[-1].get(k) for k in ("seed", "noise", "mode", "arm", "n", "shares", "shares_ci", "sigma",
                                                          "sigma_ci", "error")}))

    @app.local_entrypoint()
    def test_e():
        _collect([((s, n), e_remote.spawn(s, n)) for n in (4000, 16000) for s in (1, 2)], HERE / "out_c_e.json")

    @app.local_entrypoint()
    def test_d():
        calls = [((s, z, "task"), d_cpu.spawn(s, z)) for s in (1, 2) for z in ("gumbel", "normal")]
        calls += [((1, z, "panel"), d_gpu.spawn(1, z)) for z in ("gumbel", "normal")]
        _collect(calls, HERE / "out_c_d.json")

    @app.function(image=image, cpu=4, memory=8192, timeout=1500)
    def dm_cpu(seed, noise):
        return run_d(seed, noise, "task", mix=("shared", "item"))

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=800)
    def dm_gpu(seed, noise):
        return run_d(seed, noise, "panel", mix=("shared", "item"))

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=400)
    def rec_remote(seed, noise, M):
        return run_b(seed, noise, mix=("shared", "item"), M=M, device="cuda", budget_mb=24000)

    @app.local_entrypoint()
    def test_rec():
        """Recovery: probit customers with a known per-item spread 0.5 (shared 0), and normal (both 0) as control.
        Spread drawn per GHK path."""
        cfg = [(1, "mix0.5", 512), (2, "mix0.5", 512), (1, "normal", 512), (2, "normal", 512)]
        _collect([(c, rec_remote.spawn(*c)) for c in cfg], HERE / "out_c_rec2.json")

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=450)
    def t_gpu(seed, noise, arm):
        return run_t(seed, noise, arm)

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1800)
    def g_gpu(seed, noise):
        return run_t(seed, noise, "gmix")

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=300)
    def g_time():
        """One full-size evaluation (1,000 x 10, M 1,024 and 256), float32, with gradient: seconds."""
        import torch
        from conjoint.cbc import mnp
        from conjoint.mbc import sections as sx
        price, bought = world_d(1, noise="gumbel")
        m = mains_menu()
        D = sx.SectionData(m, price, bought)
        sh = ("group", "occasion")
        Xd, G, pad, Md = D.arrays(with_md=True)
        G = G[sx._share_idx(sh)]
        S = m.share_mats()[sx._share_idx(sh)]
        out = {}
        for M in (256, 1024):
            for noise in ("normal", "gumbel"):
                sp = sx.make_spec(shares=sh, M=M, likelihood="panel", taste="factor", n_factors=2, noise=noise,
                                  device="cuda", budget_mb=24000, dtype="float32")
                L = sx.MixPanelLik(Xd, G, sp, pad=pad, Md=Md, S=S) if noise == "gumbel" else mnp.PanelLik(Xd, G, sp, pad=pad)
                th = mnp.theta_start(m.P, sp)
                L.set_order(th)
                L(th)
                torch.cuda.synchronize()
                t0 = time.time()
                ll, g = L(th)
                torch.cuda.synchronize()
                out[f"{noise}_M{M}"] = dict(seconds=time.time() - t0, ll=float(ll.sum()), chunk=L.chunk)
                print(out, flush=True)
        return out

    @app.local_entrypoint()
    def time_g():
        print(json.dumps(g_time.remote()))

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=240)
    def ns_gpu(seed, noise):
        return run_t(seed, noise, "noshare")

    @app.local_entrypoint()
    def test_ns():
        """Per person, 2-factor tastes, no error shares (iid probit noise), Gumbel customers."""
        _collect([((1, "gumbel", "noshare"), ns_gpu.spawn(1, "gumbel"))], HERE / "out_c_ns.json")

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=450)
    def so_gpu(seed, noise, arm):
        return run_t(seed, noise, arm)

    @app.local_entrypoint()
    def test_so():
        """Sold-out menus (2-3 of 10 mains out at random), per person, 2-factor tastes, with and without the shares."""
        cfg = [(1, z, a) for a in ("soldout", "soldout_noshare") for z in ("gumbel", "normal")]
        _collect([(c, so_gpu.spawn(*c)) for c in cfg], HERE / "out_c_so.json")

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=180)
    def so_long(seed, noise, arm):
        return run_t(seed, noise, arm)

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=100)
    def so_short(seed, noise, arm):
        return run_t(seed, noise, arm)

    @app.local_entrypoint()
    def test_so2():
        """test_so on seeds 2-4 (maximum 3 x 180 + 9 x 100 s of H100)."""
        cfg = [(sd, z, a) for sd in (2, 3, 4) for a in ("soldout", "soldout_noshare") for z in ("gumbel", "normal")]
        fn = lambda c: so_long if c[1:] == ("gumbel", "soldout") else so_short
        _collect([(c, fn(c).spawn(*c)) for c in cfg], HERE / "out_c_so2.json")

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=240)
    def tw_long(seed, noise, arm):
        return run_t(seed, noise, arm)

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=120)
    def tw_short(seed, noise, arm):
        return run_t(seed, noise, arm)

    @app.local_entrypoint()
    def test_tw():
        """T62's twin truth on the mains (Gumbel + t(3) group shocks + the beef taste factor), sold-out menus, per
        person, 2-factor tastes, with and without the shares; seeds 1-4 (maximum 4 x 240 + 4 x 120 s of H100)."""
        cfg = [(sd, "gumbel", a) for sd in (1, 2, 3, 4) for a in ("twin_soldout", "twin_soldout_noshare")]
        fn = lambda c: tw_short if c[2].endswith("noshare") else tw_long
        _collect([(c, fn(c).spawn(*c)) for c in cfg], HERE / "out_c_tw.json")

    @app.function(image=image, cpu=4, memory=8192, timeout=600)
    def hb_cpu(seed, kind):
        return run_hb(seed, kind)

    @app.local_entrypoint()
    def test_hb():
        """HB on the sold-out surveys of test_so / test_so2 (null) and test_tw (twin), seeds 1-4 (maximum 8 x 600 s
        of Modal CPU, 4 cores)."""
        cfg = [(sd, kd) for kd in ("null", "twin") for sd in (1, 2, 3, 4)]
        _collect([(c, hb_cpu.spawn(*c)) for c in cfg], HERE / "out_c_hb.json")

    @app.local_entrypoint()
    def test_g():
        """Per person, 2-factor tastes, Gumbel-shaped item noise; Gumbel and normal customers."""
        _collect([((1, z, "gmix"), g_gpu.spawn(1, z)) for z in ("gumbel", "normal")], HERE / "out_c_g.json")

    @app.local_entrypoint()
    def test_t():
        """Per person, tastes held at the truth vs estimated as 2 factors; Gumbel and normal customers."""
        cfg = [(1, z, a) for a in ("truth", "factor2") for z in ("gumbel", "normal")]
        _collect([(c, t_gpu.spawn(*c)) for c in cfg], HERE / "out_c_t.json")

    @app.local_entrypoint()
    def test_dm():
        """D's customers, fitted with the estimated noise spread (shared and per item)."""
        calls = [((s, z, "task"), dm_cpu.spawn(s, z)) for s in (1, 2) for z in ("gumbel", "normal")]
        calls += [((1, z, "panel"), dm_gpu.spawn(1, z)) for z in ("gumbel", "normal")]
        _collect(calls, HERE / "out_c_dm.json")

    @app.local_entrypoint()
    def test_c():
        out = []
        for r in b_remote.map([1, 2, 3], kwargs={"noise": "gumbel"}, return_exceptions=True):
            out.append(r if isinstance(r, dict) else dict(error=str(r)[:300]))
        (HERE / "out_c_c.json").write_text(json.dumps(out, indent=1))
        for r in out:
            print(json.dumps(r))

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1200)
    def a_remote(shares, th1):
        return finish_a(tuple(shares), th1)

    @app.function(image=image, cpu=4, memory=8192, timeout=900)
    def b_remote(seed, noise="normal"):
        return run_b(seed, noise)

    @app.local_entrypoint()
    def test_a():
        th1 = json.loads((HERE / "a_theta.json").read_text())
        calls = [(s, a_remote.spawn(list(s), th1)) for s in (("group", "occasion"), ())]
        out = []
        for s, c in calls:
            try:
                out.append(c.get())
            except Exception as e:
                out.append(dict(shares_arm=list(s), error=f"{type(e).__name__}: {str(e)[:300]}"))
            (HERE / "out_c_a.json").write_text(json.dumps(out, indent=1))
        for r in out:
            print(json.dumps({k: r.get(k) for k in ("shares_arm", "ll", "converged", "n_eval", "seconds", "shares", "error")}))

    @app.local_entrypoint()
    def test_b():
        out = []
        for r in b_remote.map([1, 2, 3], return_exceptions=True):
            out.append(r if isinstance(r, dict) else dict(error=str(r)[:300]))
        (HERE / "out_c_b.json").write_text(json.dumps(out, indent=1))
        for r in out:
            print(json.dumps(r))
