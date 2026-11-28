"""T62: menu probit with pick-one sections vs Sawtooth-style HB MBC on a simulated burger chain (TEST.md).

    PYTHONPATH=~/projects/conjoint/src python t62.py tiny        # local wiring check (tiny sizes)
    PYTHONPATH=~/projects/conjoint/src modal run t62.py          # 3 truths x 3 seeds, one Modal CPU container each
    python t62.py summary
T62c (the probit following each person; panel likelihood on one H100; HB and truth from out.json):
    PYTHONPATH=~/projects/conjoint/src modal run t62.py::single_c   # timing: null, seed 1, panel (max ~$2.20)
    PYTHONPATH=~/projects/conjoint/src modal run t62.py::quick_c --jobs null:1   # scoped down, points only
    PYTHONPATH=~/projects/conjoint/src modal run t62.py::main_c     # the rest; writes out_c.json
    python t62.py summary_c
T62b (held-out menus, pick a model per survey):
    PYTHONPATH=~/projects/conjoint/src modal run t62.py::main_b  # writes out_b.json
    python t62.py summary_b
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRUTHS = ("null", "twin", "twin_hungry")
SEEDS = (1, 2, 3)
GV = np.pi ** 2 / 6                                     # Gumbel variance

# ---------------------------------------------------------------------------- the chain's menu
MENU = [  # item, section, group, base price, mean utility (vs none / not buying)
    ("Classic burger", "main", "beef", 4.49, 0.2), ("Cheeseburger", "main", "beef", 4.99, 0.6),
    ("Double cheeseburger", "main", "beef", 6.49, 0.5), ("Bacon double", "main", "beef", 7.29, 0.3),
    ("Crispy chicken sandwich", "main", "chicken", 5.99, 0.6), ("Spicy chicken sandwich", "main", "chicken", 6.29, 0.4),
    ("Grilled chicken sandwich", "main", "chicken", 6.49, -0.1), ("10-pc nuggets", "main", "chicken", 5.49, 0.3),
    ("Fish sandwich", "main", None, 5.49, -0.6), ("Veggie burger", "main", None, 5.99, -0.9),
    ("Fries", "side", None, 3.19, 0.3), ("Onion rings", "side", None, 3.69, -1.6),
    ("Side salad", "side", None, 3.99, -2.0), ("Apple slices", "side", None, 1.49, -2.3),
    ("Cola", "drink", "cola", 2.29, 0.6), ("Diet cola", "drink", "cola", 2.29, 0.1),
    ("Lemon-lime", "drink", None, 2.29, -0.4), ("Iced tea", "drink", None, 2.49, -0.3), ("Shake", "drink", None, 3.99, -0.6),
    ("Cookie", "dessert", None, 1.49, -1.6), ("Sundae", "dessert", None, 2.99, -1.9),
]
ITEMS = [m[0] for m in MENU]
SECTION = [m[1] for m in MENU]
GROUP = [m[2] for m in MENU]
BASE = np.array([m[3] for m in MENU])
ALPHA = np.array([m[4] for m in MENU])
PICK = {"main": "one", "side": "any", "drink": "one", "dessert": "any"}
SECTIONS = list(PICK)
J = len(ITEMS)
MAINS = [j for j in range(J) if SECTION[j] == "main"]
DRINKS = [j for j in range(J) if SECTION[j] == "drink"]
ADDONS = [j for j in range(J) if PICK[SECTION[j]] == "any"]
SLOPE = {"main": -2.5, "side": -2.0, "drink": -2.0, "dessert": -2.0}     # log-price slopes (means)
LEVELS = np.array([0.8, 1.0, 1.2])
CUT = [1, 2, 4, 7]
HOLD = 2                                               # T62b: held-out menus per respondent                                     # Cheeseburger, Double cheeseburger, Crispy chicken, nuggets
FRIES = ITEMS.index("Fries")
# persistent tastes: two factors (indulgent / health) plus an idiosyncratic part
LOAD = np.zeros((J, 2))
for name, f, v in [("Classic burger", 0, .6), ("Cheeseburger", 0, .6), ("Double cheeseburger", 0, .6),
                   ("Bacon double", 0, .6), ("Fries", 0, .5), ("Shake", 0, .4), ("Onion rings", 0, .3),
                   ("Side salad", 1, .8), ("Grilled chicken sandwich", 1, .6), ("Apple slices", 1, .6),
                   ("Diet cola", 1, .5), ("Veggie burger", 1, .5), ("Fries", 1, -.3), ("Shake", 1, -.4),
                   ("Sundae", 1, -.3)]:
    LOAD[ITEMS.index(name), f] = v
SD_ITEM, SD_SLOPE = 0.6, 0.4

try:
    import modal
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("orthant-rfc-t62")
except ImportError:
    app = None


# ---------------------------------------------------------------------------- truth
def tastes(rng, n):
    """Per person: item utilities (n, J) and section slopes (n, S)."""
    a = ALPHA + rng.standard_normal((n, 2)) @ LOAD.T + SD_ITEM * rng.standard_normal((n, J))
    c = np.array([SLOPE[s] for s in SECTIONS]) + SD_SLOPE * rng.standard_normal((n, len(SECTIONS)))
    return a, c


def shocks(rng, shape, kind):
    """Per occasion: item errors (..., J), none / not-buy errors (..., J + S). Gumbel, plus a t(3) shock shared by
    each near-twin group (twin truths) and a t(3) occasion shock on every item (twin_hungry)."""
    if kind.endswith("_normal"):              # T62c control: normal base errors with the Gumbel's variance
        e = np.sqrt(GV) * rng.standard_normal(shape + (J,))
        e0 = np.sqrt(GV) * rng.standard_normal(shape + (J + len(SECTIONS),))
        kind = kind[:-len("_normal")]
    else:
        e = rng.gumbel(size=shape + (J,))
        e0 = rng.gumbel(size=shape + (J + len(SECTIONS),))             # per add-on "not buy", per section "none"
    t3 = lambda v: rng.standard_t(3, size=shape) * np.sqrt(v / 3)
    if kind in ("twin", "twin_hungry"):
        for g in ("beef", "chicken", "cola"):
            e[..., [j for j in range(J) if GROUP[j] == g]] += t3(GV)[..., None]
    if kind == "twin_hungry":
        e += t3(0.5 * GV)[..., None]
    return e, e0


MEAL = {"side": 1.0, "drink": 0.7, "dessert": 0.5}       # "with a meal": added once a main is bought (all truths)


def choose(a, c, logp, e, e0, avail):
    """Utilities -> bought (..., J) bool. a (..., J), c (..., S), logp (..., J). The main is chosen first; sides,
    drinks and desserts get the MEAL bonus when a main was bought (people who walk out buy no fries): a dependence
    on the choice itself, the serial model's form, which the probit can only approximate (occasion share)."""
    v = a + c[..., [SECTIONS.index(s) for s in SECTION]] * logp + e
    out = np.zeros(v.shape, bool)
    for k, s in enumerate(SECTIONS):
        if s != "main":
            idx = [j for j in range(J) if SECTION[j] == s]
            v[..., idx] += MEAL[s] * out[..., MAINS].any(-1, keepdims=True)
        idx = [j for j in range(J) if SECTION[j] == s]
        if PICK[s] == "any":
            out[..., idx] = (v[..., idx] > e0[..., idx]) & avail[..., idx]
        else:
            u = np.concatenate([np.where(avail[..., idx], v[..., idx], -np.inf), e0[..., [J + k]]], -1)
            w = u.argmax(-1)
            for i, j in enumerate(idx):
                out[..., j] = w == i
    return out


def soldout(seed, n, t, out=(2, 3)):
    """T62c step 2: 2-3 of the 10 mains sold out at random on each menu (other sections complete)."""
    r2 = np.random.default_rng(300 + seed)
    k = len(MAINS)
    n_out = r2.integers(out[0], out[1] + 1, (n, t))
    rank = r2.random((n, t, k)).argsort(-1).argsort(-1)
    avail = np.ones((n, t, J), bool)
    avail[..., MAINS] = rank >= n_out[..., None]
    return avail


def survey(kind, seed, n, t, so=False):
    """so (T62c step 2): the same customers, prices and errors, with mains sold out; returns avail too."""
    rng = np.random.default_rng(seed)
    price = BASE * LEVELS[rng.integers(0, 3, (n, t, J))]
    a, c = tastes(rng, n)
    e, e0 = shocks(rng, (n, t), kind)
    avail = soldout(seed, n, t) if so else np.ones((n, t, J), bool)
    bought = choose(a[:, None], c[:, None], np.log(price / BASE), e, e0, avail)
    return (price, bought, avail) if so else (price, bought)


class TruthSim:
    """The truth's customers: one taste and one occasion each, fixed across scenarios."""
    def __init__(self, kind, seed, n):
        rng = np.random.default_rng(9000 + seed)
        self.a, self.c = tastes(rng, n)
        self.e, self.e0 = shocks(rng, (n,), kind)

    def rates(self, price, avail):
        B = choose(self.a, self.c, np.log(price / BASE), self.e, self.e0, np.broadcast_to(avail, self.a.shape))
        return B.mean(0)


# ---------------------------------------------------------------------------- readouts (same for every arm)
def scenarios():
    out = [("base", BASE, np.ones(J, bool))]
    for j in CUT:
        av = np.ones(J, bool)
        av[j] = False
        out.append((f"cut{j}", BASE, av))
        p = BASE.copy()
        p[j] *= 1.2
        out.append((f"price{j}", p, np.ones(J, bool)))
    return out


def metrics(R):
    """R: {scenario: buy rates (J,)} -> per cut main: diversion to its group (cut and +20% price), change in check,
    fries and drink attach after the cut."""
    b = R["base"]
    chk = lambda r, p: float(r @ p)
    out = {}
    for j in CUT:
        grp = [g for g in range(J) if GROUP[g] == GROUP[j] and g != j]
        for kind in ("cut", "price"):
            r = R[f"{kind}{j}"]
            lost = b[j] - r[j]
            out[f"{kind}{j}_div"] = float((r[grp] - b[grp]).sum() / lost)
        r = R[f"cut{j}"]
        out[f"cut{j}_check"] = chk(r, BASE) - chk(b, BASE)
        out[f"cut{j}_fries"] = float(r[FRIES] - b[FRIES])
        out[f"cut{j}_drink"] = float(r[DRINKS].sum() - b[DRINKS].sum())
    out["base_check"] = chk(b, BASE)
    return out


def readout(rates_fn):
    return metrics({name: rates_fn(p, av) for name, p, av in scenarios()})


# ---------------------------------------------------------------------------- incumbent: Sawtooth-style HB MBC
def cond_main(bought):
    """Serial conditioning on the main: [any main, beef, chicken]."""
    m = bought[..., MAINS]
    beef = bought[..., [j for j in MAINS if GROUP[j] == "beef"]].any(-1)
    chick = bought[..., [j for j in MAINS if GROUP[j] == "chicken"]].any(-1)
    return np.stack([m.any(-1), beef, chick], -1).astype(float)


def X_pickone(idx, logp, cond=None):
    """MNL design over idx + none: ASC and own log-price slope per item; cond (..., C) interacted per item."""
    k = len(idx)
    C = 0 if cond is None else cond.shape[-1]
    P = 2 * k + k * C
    X = np.zeros(logp.shape[:-1] + (k + 1, P))
    for i, j in enumerate(idx):
        X[..., i, i] = 1.0
        X[..., i, k + i] = logp[..., j]
        if C:
            X[..., i, 2 * k + i * C: 2 * k + (i + 1) * C] = cond
    return X


def X_binary(j, logp, cond):
    """Binary logit as a 2-alternative MNL: [intercept, own log price, cond] vs not buying."""
    X = np.zeros(logp.shape[:-1] + (2, 2 + cond.shape[-1]))
    X[..., 0, 0] = 1.0
    X[..., 0, 1] = logp[..., j]
    X[..., 0, 2:] = cond
    return X


def fit_incumbent(price, bought, iters, seed, avail=None):
    from conjoint.cbc.hb import fit_hb
    logp = np.log(price / BASE)
    cm = cond_main(bought)
    cd = np.concatenate([cm, bought[..., DRINKS].any(-1, keepdims=True).astype(float)], -1)
    keep = lambda h: np.asarray(h["draws"][np.linspace(0, len(h["draws"]) - 1, 100).round().astype(int)], float)
    D = {}
    t0 = time.time()
    ym = np.where(bought[..., MAINS].any(-1), bought[..., MAINS].argmax(-1), len(MAINS))
    am = None if avail is None else np.concatenate([avail[..., MAINS], np.ones(avail.shape[:2] + (1,), bool)], -1)
    D["main"] = keep(fit_hb(X_pickone(MAINS, logp), ym, iters=iters, seed=seed, avail=am))
    yd = np.where(bought[..., DRINKS].any(-1), bought[..., DRINKS].argmax(-1), len(DRINKS))
    D["drink"] = keep(fit_hb(X_pickone(DRINKS, logp, cm), yd, iters=iters, seed=seed))
    for j in ADDONS:
        D[j] = keep(fit_hb(X_binary(j, logp, cd), np.where(bought[..., j], 0, 1), iters=iters // 2, seed=seed))
    return D, time.time() - t0


def softmax(v):
    v = v - v.max(-1, keepdims=True)
    e = np.exp(v)
    return e / e.sum(-1, keepdims=True)


def hb_rates(D, price, avail):
    """Share-of-preference chain over (draws, respondents): mains, drinks given the main state, add-ons given the
    main state and drink yes / no. Returns buy rates per draw (S, J)."""
    logp = np.log(price / BASE)
    S, N, _ = D["main"].shape
    out = np.zeros((S, N, J))
    Xm = X_pickone(MAINS, logp)
    neg = np.r_[np.where(avail[MAINS], 0.0, -np.inf), 0.0]
    pm = softmax(D["main"] @ Xm.T + neg)                                     # (S, N, 11)
    out[..., MAINS] = pm[..., :-1]
    grp = np.array([GROUP[j] for j in MAINS])
    states = [np.zeros(3), np.array([1.0, 1, 0]), np.array([1.0, 0, 1]), np.array([1.0, 0, 0])]
    ps = [pm[..., -1], pm[..., :-1][..., grp == "beef"].sum(-1), pm[..., :-1][..., grp == "chicken"].sum(-1),
          pm[..., :-1][..., (grp != "beef") & (grp != "chicken")].sum(-1)]
    negd = np.r_[np.where(avail[DRINKS], 0.0, -np.inf), 0.0]
    for st, p_st in zip(states, ps):
        pdk = softmax(D["drink"] @ X_pickone(DRINKS, logp, st).T + negd)
        out[..., DRINKS] += p_st[..., None] * pdk[..., :-1]
        p_any = pdk[..., :-1].sum(-1)
        for dk, p_dk in ((1.0, p_any), (0.0, 1 - p_any)):
            cond = np.r_[st, dk]
            for j in ADDONS:
                if not avail[j]:
                    continue
                x = X_binary(j, logp, cond)[0]
                out[..., j] += p_st * p_dk / (1 + np.exp(-(D[j] @ x)))
    return out.mean(1)                                                       # (S, J)


def hb_holdout(D, ph, bh, ndraw=10):
    """Per held-out menu log-likelihood of the incumbent's chain (main; drink given the observed main state; each
    add-on given the observed main and drink states). pop: population level, each section's probability averaged
    over ndraw kept draws x all respondents (the readout's population, as the probit's per-menu likelihood);
    own: averaged over the respondent's own kept draws (Sawtooth's usual holdout, uses person information)."""
    logp = np.log(ph / BASE)
    n, t = bh.shape[:2]
    cm = cond_main(bh)
    cd = np.concatenate([cm, bh[..., DRINKS].any(-1, keepdims=True).astype(float)], -1)
    ym = np.where(bh[..., MAINS].any(-1), bh[..., MAINS].argmax(-1), len(MAINS))
    yd = np.where(bh[..., DRINKS].any(-1), bh[..., DRINKS].argmax(-1), len(DRINKS))
    parts = [(D["main"], X_pickone(MAINS, logp), ym), (D["drink"], X_pickone(DRINKS, logp, cm), yd)]
    parts += [(D[j], X_binary(j, logp, cd), np.where(bh[..., j], 0, 1)) for j in ADDONS]
    sel = np.linspace(0, D["main"].shape[0] - 1, ndraw).round().astype(int)
    pop = np.zeros((n, t))
    own = np.zeros((n, t))
    for B, X, y in parts:
        X = X.reshape(n * t, *X.shape[2:])
        yy = y.reshape(-1)
        Bp = B[sel].reshape(-1, B.shape[-1])                                  # (ndraw * N, P)
        acc = np.zeros(n * t)
        for c in range(0, n * t, 100):
            U = np.einsum("bp,mkp->bmk", Bp, X[c:c + 100])
            pr = softmax(U)[:, np.arange(U.shape[1]), yy[c:c + 100]]
            acc[c:c + 100] = pr.mean(0)
        pop += np.log(acc).reshape(n, t)
        U = np.einsum("snp,ntkp->sntk", B, X.reshape(n, t, *X.shape[1:]))     # own draws
        pr = np.take_along_axis(softmax(U), y[None, ..., None], -1)[..., 0]
        own += np.log(pr.mean(0))
    return pop, own


# ---------------------------------------------------------------------------- probit arms
def menu():
    from conjoint.mbc import sections as sx
    return sx.Menu(items=ITEMS, section=SECTION, pick=PICK, group=GROUP,
                   after={"side": "main", "drink": "main", "dessert": "main"})


def probit_holdout(m, f, ph, bh, base):
    """Per held-out menu log-likelihood at the fitted theta (population level: tastes integrated per menu)."""
    from conjoint.cbc import mnp
    from conjoint.mbc import sections as sx
    Dh = sx.SectionData(menu(), ph, bh)
    Dh.logp = np.log(ph / base)                         # the training data's reference prices
    Xd, G, pad = Dh.arrays()
    G = G[sx._share_idx(f["spec"].shares)]
    n, t = bh.shape[:2]
    lik = mnp.TaskLik(Xd.reshape(n * t, 1, *Xd.shape[2:]), G.reshape(G.shape[0], n * t, 1, *G.shape[3:]), f["spec"],
                      pad=pad.reshape(n * t, 1, -1))
    lik.set_order(f["theta"])
    ll, _ = lik(f["theta"])
    return np.asarray(ll, float).reshape(n, t)


def probit_arm(price, bought, shares, M, pop, ndraw, seed, hold=None, panel=False, quick=False, avail=None):
    from conjoint.mbc import sections as sx
    m = menu()
    D = sx.SectionData(m, price, bought, avail=avail)
    t0 = time.time()
    if panel:   # T62c: one orthant per respondent, H100 float32 fit + float64 finish; step 2 (sold out): 2-factor tastes
        tk = dict(taste="factor", n_factors=2) if avail is not None else dict(taste="full")
        spec = sx.make_spec(shares=shares, M=M, likelihood="panel", **tk, dtype="float32",
                            device=__import__("os").environ.get("T62_DEVICE", "cuda"), budget_mb=24000)
        f = sx.fit(D, spec, ranges=not quick, finish="lbfgs" if quick else "newton",
                   log=lambda x: print(f"[{time.time() - t0:7.0f}s] {x}", flush=True))
        print("THETA " + json.dumps(np.asarray(f["theta"]).tolist()), flush=True)      # saved in the log
    else:
        f = sx.fit(D, sx.make_spec(shares=shares, M=M), ranges=True)
    secs = time.time() - t0
    sim = sx.Simulator(m, f["theta"], f["spec"], n=pop, seed=seed)
    point = readout(lambda p, av: sim.play(p, av).mean(0))
    if quick:                                                                # T62c step 1-2: points only
        _, _, _, sh = sx.params(m, f["theta"], f["spec"])
        return dict(metrics=point, seconds=secs, converged=f["converged"], shares=sh, n_eval=f.get("n_eval"),
                    finish_gain=f.get("finish_gain"), at_bounds=f["at_bounds"], ll=f["ll"],
                    theta=np.asarray(f["theta"]).tolist())
    # ranges: parameter draws on the same 20,000 customers, centred on the point on those customers
    small = lambda th: sx.Simulator(m, th, f["spec"], n=20_000, seed=seed + 1)
    m0 = readout(lambda p, av, s=small(f["theta"]): s.play(p, av).mean(0))
    rng = np.random.default_rng(seed + 2)
    V = f["V"]
    ev, evec = np.linalg.eigh((V + V.T) / 2)
    Lv = evec * np.sqrt(np.clip(ev, 0, None))
    dr = []
    for _ in range(ndraw):
        th = f["theta"] + Lv @ rng.standard_normal(len(ev))
        th = np.where(f["free"], th, f["theta"])
        s = small(th)
        dr.append(readout(lambda p, av: s.play(p, av).mean(0)))
    # a draw that puts a main's share at zero leaves its diversion undefined: dropped (nanpercentile)
    rng_ = {k: [point[k] + float(np.nanpercentile([d[k] - m0[k] for d in dr], 2.5)),
                point[k] + float(np.nanpercentile([d[k] - m0[k] for d in dr], 97.5))] for k in point}
    _, _, _, sh = sx.params(m, f["theta"], f["spec"])
    out = dict(metrics=point, ranges=rng_, seconds=secs, converged=f["converged"], shares=sh, n_eval=f.get("n_eval"),
               finish_gain=f.get("finish_gain"),
               at_bounds=f["at_bounds"], ll=f["ll"], theta=np.asarray(f["theta"]).tolist())
    if hold is not None:
        out["holdout_ll"] = probit_holdout(m, f, *hold, m.base).tolist()
    return out


# ---------------------------------------------------------------------------- one survey, one arm
ARMS = {"probit": ("group", "occasion"), "probit_noshares": (), "hb": None}
ARMS_C = {"panel": ("group", "occasion"), "panel_noshares": ()}               # T62c


def one(kind, seed, arm, n=1000, t=10, hb_iters=20000, M=128, pop=200_000, ndraw=100, threads=8, hold=0, quick=False,
        so=False):
    """One survey (regenerated from the seed, identical across arms) and one arm; the truth's readout with it.
    hold > 0 (T62b): each respondent answers t + hold menus; the last hold are scored, not fitted."""
    import torch
    torch.set_num_threads(threads)
    out = dict(truth=kind, seed=seed, arm=arm)
    out["soldout"] = so
    if so:
        price, bought, avail = survey(kind, seed, n, t, so=True)
    else:
        (price, bought), avail = survey(kind, seed, n, t + hold), None
    H = (price[:, t:], bought[:, t:]) if hold else None
    price, bought = price[:, :t], bought[:, :t]
    if arm == "hb":
        out["survey_rates"] = bought.mean((0, 1)).tolist()
        ts = TruthSim(kind, seed, pop)
        out["true"] = readout(ts.rates)
        out["truth_rates"] = ts.rates(BASE, np.ones(J, bool)).tolist()
        D, secs = fit_incumbent(price, bought, hb_iters, seed, avail=avail)
        per_draw = [{} for _ in range(D["main"].shape[0])]
        R = {}
        for name, p, av in scenarios():
            r = hb_rates(D, p, av)                                           # (S, J)
            R[name] = r.mean(0)
            for k in range(len(r)):
                per_draw[k][name] = r[k]
        point = metrics(R)
        dm = [metrics(d) for d in per_draw]
        out["hb"] = dict(metrics=point, seconds=secs,
                         ranges={k: [float(np.nanpercentile([d[k] for d in dm], 2.5)),
                                     float(np.nanpercentile([d[k] for d in dm], 97.5))] for k in point})
        if H is not None:
            hp, ho = hb_holdout(D, *H)
            out["hb"]["holdout_ll"], out["hb"]["holdout_ll_own"] = hp.tolist(), ho.tolist()
    elif arm in ARMS_C:
        out[arm] = probit_arm(price, bought, ARMS_C[arm], M, pop, ndraw, seed, panel=True, quick=quick, avail=avail)
    else:
        out[arm] = probit_arm(price, bought, ARMS[arm], M, pop, ndraw, seed, hold=H)
    return out


def merge(res):
    """Per-arm results -> one record per (truth, seed)."""
    by = {}
    for r in res:
        k = (r["truth"], r["seed"])
        d = by.setdefault(k, dict(truth=r["truth"], seed=r["seed"]))
        if "error" in r:
            d.setdefault("errors", []).append(f"{r.get('arm')}: {r['error']}")
        d.update({x: v for x, v in r.items() if x not in ("truth", "seed", "arm", "error")})
    return list(by.values())


if app is not None:
    @app.function(image=image, cpu=8, memory=16384, timeout=4500)
    def run_probit(cfg):
        return one(*cfg)

    @app.function(image=image, cpu=4, memory=8192, timeout=4500)
    def run_hb(cfg):
        return one(*cfg, threads=4)

    # T62b: timeouts cut to keep the maximum near T62's (longest T62 probit fit 3,302 s, HB 237 s)
    @app.function(image=image, cpu=8, memory=16384, timeout=4200)
    def run_probit_b(cfg):
        return one(*cfg, hold=HOLD)

    @app.function(image=image, cpu=4, memory=8192, timeout=1200)
    def run_hb_b(cfg):
        return one(*cfg, threads=4, hold=HOLD)

    # T62c: one H100 each; timeout from the timing run (TEST.md "T62c" Cost)
    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1800)
    def run_panel_timing(cfg):
        return one(*cfg, M=1024, threads=4)

    # T62c scoped down (points only, no ranges): step 1 one container, step 2 three
    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1200)
    def run_panel_quick(cfg):
        return one(*cfg, M=1024, threads=4, quick=True)

    @app.local_entrypoint()
    def quick_c(jobs: str = "null:1"):
        """jobs: comma-separated truth:seed, panel arm with shares, e.g. null:2,null:3,twin:1."""
        cfgs = [(j.split(":")[0], int(j.split(":")[1]), "panel") for j in jobs.split(",")]
        calls = [(c, run_panel_quick.spawn(c)) for c in cfgs]
        for c, call in calls:
            try:
                r = call.get()
            except Exception as e:
                r = dict(truth=c[0], seed=c[1], arm=c[2], error=f"{type(e).__name__}: {str(e)[:300]}")
            (HERE / f"out_c_quick_{c[0]}_{c[1]}.json").write_text(json.dumps(r, indent=1))
            print(json.dumps({k: r.get(k) for k in ("truth", "seed", "arm", "error")}))

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=3300)
    def run_panel(cfg):
        return one(*cfg, M=1024, threads=4)

    @app.local_entrypoint()
    def main_c():
        jobs = [(k, s, a) for k in TRUTHS for s in SEEDS for a in ARMS_C]
        print(f"{len(jobs)} containers")
        calls = [(c, run_panel.spawn(c)) for c in jobs]
        res = []
        for c, call in calls:
            try:
                r = call.get()
            except Exception as e:
                r = dict(truth=c[0], seed=c[1], arm=c[2], error=f"{type(e).__name__}: {str(e)[:300]}")
            res.append(r)
            print(json.dumps({k: r.get(k) for k in ("truth", "seed", "arm", "error")}))
            (HERE / "out_c_arms.json").write_text(json.dumps(res, indent=1))
        (HERE / "out_c.json").write_text(json.dumps(merge(res), indent=1))

    @app.local_entrypoint()
    def single_c():
        t0 = time.time()
        r = run_panel_timing.remote(("null", 1, "panel"))
        r["wall_s"] = time.time() - t0
        (HERE / "out_c_single.json").write_text(json.dumps(r, indent=1))
        p = r["panel"]
        print(json.dumps(dict(wall_s=round(r["wall_s"]), fit_s=round(p["seconds"]), n_eval=p["n_eval"],
                              converged=p["converged"], finish_gain=p["finish_gain"], shares=p["shares"],
                              at_bounds=p["at_bounds"])))

    # T62c step 2: full chain, mains sold out, per person, 2-factor tastes; timing run first
    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1200)
    def run_so_timing(cfg):
        return one(*cfg, M=1024, threads=4, so=True)

    @app.local_entrypoint()
    def single_so():
        """Timing: null seed 1, panel with shares, ranges (maximum 1,200 s of H100)."""
        t0 = time.time()
        try:
            r = run_so_timing.remote(("null", 1, "panel"))
        except Exception as e:
            r = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
        r["wall_s"] = time.time() - t0
        (HERE / "out_so_single.json").write_text(json.dumps(r, indent=1))
        p = r.get("panel", {})
        print(json.dumps(dict(wall_s=round(r["wall_s"]), error=r.get("error"), fit_s=p.get("seconds"),
                              n_eval=p.get("n_eval"), converged=p.get("converged"), shares=p.get("shares"))))

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1500)
    def run_so_share(cfg):
        return one(*cfg, M=1024, threads=4, so=True)

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1200)
    def run_so_noshare(cfg):
        return one(*cfg, M=1024, threads=4, so=True)

    @app.function(image=image, cpu=4, memory=8192, timeout=900)
    def run_so_hb(cfg):
        return one(*cfg, threads=4, so=True)

    @app.local_entrypoint()
    def main_so():
        """T62c step 2: 17 probit fits (8 x 1,500 s + 9 x 1,200 s of H100 at most) and 9 HB fits (9 x 900 s of
        4-core CPU at most); the timing run's (null, 1, panel) reused. Writes out_so_arms.json, out_so.json."""
        done = json.loads((HERE / "out_so_single.json").read_text())
        done.pop("wall_s", None)
        done.update(truth="null", seed=1, arm="panel")
        jobs = [(k, s_, a) for k in TRUTHS for s_ in SEEDS for a in ("panel", "panel_noshares", "hb")
                if (k, s_, a) != ("null", 1, "panel")]
        fn = {"panel": run_so_share, "panel_noshares": run_so_noshare, "hb": run_so_hb}
        print(f"{len(jobs)} containers")
        calls = [(c, fn[c[2]].spawn(c)) for c in jobs]
        res = [done]
        for c, call in calls:
            try:
                r = call.get()
            except Exception as e:
                r = dict(truth=c[0], seed=c[1], arm=c[2], error=f"{type(e).__name__}: {str(e)[:300]}")
            res.append(r)
            print(json.dumps({k: r.get(k) for k in ("truth", "seed", "arm", "error")}), flush=True)
            (HERE / "out_so_arms.json").write_text(json.dumps(res, indent=1))
        (HERE / "out_so.json").write_text(json.dumps(merge(res), indent=1))

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1000)
    def run_refine(kind, seed, theta):
        return refine_so(kind, seed, theta)

    @app.local_entrypoint()
    def refine():
        """Convergence check on twin seeds 1 and 3 (maximum 2 x 1,000 s of H100)."""
        R = {(r["truth"], r["seed"]): r for r in json.loads((HERE / "out_so.json").read_text())}
        calls = [(k, run_refine.spawn(*k, R[k]["panel"]["theta"])) for k in (("twin", 1), ("twin", 3))]
        out = []
        for k, c in calls:
            try:
                r = c.get()
            except Exception as e:
                r = dict(truth=k[0], seed=k[1], error=f"{type(e).__name__}: {str(e)[:300]}")
            r["true"] = {f"cut{j}_div": R[k]["true"][f"cut{j}_div"] for j in CUT}
            out.append(r)
            (HERE / "out_so_refine.json").write_text(json.dumps(out, indent=1))
            print(json.dumps({x: r.get(x) for x in ("truth", "seed", "error", "newton", "lbfgs")}), flush=True)

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1200)
    def run_control(seed):
        return control_so(seed)

    @app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=600)
    def run_rescore(kind, seed, theta):
        return rescore_so(kind, seed, theta)

    @app.local_entrypoint()
    def checks():
        """Noise-shape control (twin_normal seed 1; max 1,200 s H100) and simulation rescore (twin seed 1 step 2
        estimate; max 600 s H100)."""
        R = {(r["truth"], r["seed"]): r for r in json.loads((HERE / "out_so.json").read_text())}
        c1 = run_control.spawn(1)
        c2 = run_rescore.spawn("twin", 1, R[("twin", 1)]["panel"]["theta"])
        for name, c in (("rescore", c2), ("control", c1)):
            try:
                r = c.get()
            except Exception as e:
                r = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
            (HERE / f"out_so_{name}.json").write_text(json.dumps(r, indent=1))
            print(name, json.dumps({k: r.get(k) for k in ("error", "shares", "seconds")}), flush=True)

    @app.local_entrypoint()
    def main_b():
        jobs = [(k, s, a) for k in TRUTHS for s in SEEDS for a in ARMS]
        print(f"{len(jobs)} containers")
        calls = [(c, (run_hb_b if c[2] == "hb" else run_probit_b).spawn(c)) for c in jobs]
        res = []
        for c, call in calls:
            try:
                r = call.get()
            except Exception as e:
                r = dict(truth=c[0], seed=c[1], arm=c[2], error=f"{type(e).__name__}: {str(e)[:300]}")
            res.append(r)
            print(json.dumps({k: r.get(k) for k in ("truth", "seed", "arm", "error")}))
            (HERE / "out_b_arms.json").write_text(json.dumps(res, indent=1))
        (HERE / "out_b.json").write_text(json.dumps(merge(res), indent=1))

    @app.local_entrypoint()
    def main():
        done = []
        if (HERE / "out_single.json").exists():                      # the timing container's result (twin, 1, probit)
            done = [json.loads((HERE / "out_single.json").read_text())]
            done[0].pop("wall_s", None)
        have = {(r["truth"], r["seed"], r["arm"]) for r in done}
        jobs = [(k, s, a) for k in TRUTHS for s in SEEDS for a in ARMS if (k, s, a) not in have]
        print(f"{len(jobs)} containers")
        calls = [(c, (run_hb if c[2] == "hb" else run_probit).spawn(c)) for c in jobs]
        res = list(done)
        for c, call in calls:
            try:
                r = call.get()
            except Exception as e:
                r = dict(truth=c[0], seed=c[1], arm=c[2], error=f"{type(e).__name__}: {str(e)[:300]}")
            res.append(r)
            print(json.dumps({k: r.get(k) for k in ("truth", "seed", "arm", "error")}))
            (HERE / "out_arms.json").write_text(json.dumps(res, indent=1))
        (HERE / "out.json").write_text(json.dumps(merge(res), indent=1))


# ---------------------------------------------------------------------------- summary
def summary(path=HERE / "out.json"):
    from scipy import stats
    res = [r for r in json.loads(Path(path).read_text()) if "errors" not in r and all(a in r for a in ("probit", "probit_noshares", "hb"))]
    arms = ("probit", "probit_noshares", "hb")
    keys = {"cut diversion to group (pts)": ("cut{}_div", 100), "price +20% diversion to group (pts)": ("price{}_div", 100),
            "cut: change in check (cents)": ("cut{}_check", 100), "cut: fries attach (pts)": ("cut{}_fries", 100),
            "cut: drink attach (pts)": ("cut{}_drink", 100)}

    def ci(d):
        d = np.asarray(d)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        return [round(float(d.mean()), 2), round(float(d.mean() - h), 2), round(float(d.mean() + h), 2)]

    S = {}
    for kind in TRUTHS:
        rows = [r for r in res if r["truth"] == kind]
        if not rows:
            continue
        S[kind] = dict(n_surveys=len(rows))
        for label, (fmt, sc) in keys.items():
            e = {a: [abs(r[a]["metrics"][fmt.format(j)] - r["true"][fmt.format(j)]) * sc for r in rows for j in CUT]
                 for a in arms}
            cover = {a: f"{sum(r[a]['ranges'][fmt.format(j)][0] <= r["true"][fmt.format(j)] <= r[a]['ranges'][fmt.format(j)][1] for r in rows for j in CUT)} of {len(rows) * len(CUT)}"
                     for a in arms}
            S[kind][label] = dict(
                truth=round(float(np.mean([r["true"][fmt.format(j)] for r in rows for j in CUT])) * sc, 2),
                estimate={a: round(float(np.mean([r[a]["metrics"][fmt.format(j)] for r in rows for j in CUT])) * sc, 2) for a in arms},
                abs_err={a: ci(e[a]) for a in arms},
                probit_minus_hb=ci(np.array(e["probit"]) - np.array(e["hb"])),
                probit_minus_noshares=ci(np.array(e["probit"]) - np.array(e["probit_noshares"])),
                coverage=cover)
        S[kind]["shares"] = [{k: round(v, 3) for k, v in r["probit"]["shares"].items()} for r in rows]
        S[kind]["seconds"] = {a: round(float(np.mean([r[a]["seconds"] for r in rows]))) for a in arms}
    (Path(path).parent / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


def summary_b(path=HERE / "out_b.json"):
    """T62b: per survey, pick the arm with the highest held-out log-likelihood; how often it picks each arm, and
    the picked arm's error against each arm's, per truth (4 cuts x seeds)."""
    from scipy import stats
    arms = ("probit", "probit_noshares", "hb")
    res = [r for r in json.loads(Path(path).read_text()) if "errors" not in r and all(a in r for a in arms)]
    S = {}

    def ci(d):
        d = np.asarray(d, float)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        return [round(float(d.mean()), 2), round(float(d.mean() - h), 2), round(float(d.mean() + h), 2)]

    for kind in TRUTHS:
        rows = [r for r in res if r["truth"] == kind]
        if not rows:
            continue
        S[kind] = dict(n_surveys=len(rows), surveys=[])
        err = {a: {} for a in arms + ("picked",)}
        for r in rows:
            ll = {a: np.asarray(r[a]["holdout_ll"]) for a in arms}
            tot = {a: float(ll[a].sum()) for a in arms}
            pick = max(tot, key=tot.get)
            # per-respondent paired difference, probit - hb (clustered by respondent)
            dp = (ll["probit"] - ll["hb"]).sum(1)
            dn = (ll["probit"] - ll["probit_noshares"]).sum(1)
            S[kind]["surveys"].append(dict(
                seed=r["seed"], picked=pick, holdout_ll={a: round(v, 1) for a, v in tot.items()},
                hb_own_ll=round(float(np.sum(r["hb"]["holdout_ll_own"])), 1),
                probit_minus_hb_per_resp=ci(dp), probit_minus_noshares_per_resp=ci(dn),
                shares={k: round(v, 3) for k, v in r["probit"]["shares"].items()}))
            for fmt in ("cut{}_div", "price{}_div", "cut{}_check"):
                for a in arms + ("picked",):
                    src = pick if a == "picked" else a
                    err[a].setdefault(fmt, []).extend(
                        abs(r[src]["metrics"][fmt.format(j)] - r["true"][fmt.format(j)]) * 100 for j in CUT)
        S[kind]["picks"] = {a: sum(s["picked"] == a for s in S[kind]["surveys"]) for a in arms}
        for fmt, label in (("cut{}_div", "cut diversion (pts)"), ("price{}_div", "price diversion (pts)"),
                           ("cut{}_check", "check (cents)")):
            S[kind][label] = dict(abs_err={a: ci(err[a][fmt]) for a in err},
                                  picked_minus_hb=ci(np.array(err["picked"][fmt]) - np.array(err["hb"][fmt])),
                                  picked_minus_probit=ci(np.array(err["picked"][fmt]) - np.array(err["probit"][fmt])))
    (Path(path).parent / "summary_b.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


def summary_c():
    """T62c: the panel arms (out_c.json) against T62's HB and per-menu probit (out.json, same surveys and truth)."""
    from scipy import stats
    old = {(r["truth"], r["seed"]): r for r in json.loads((HERE / "out.json").read_text())}
    res = []
    for r in json.loads((HERE / "out_c.json").read_text()):
        if "errors" in r or not all(a in r for a in ARMS_C):
            continue
        res.append({**old[(r["truth"], r["seed"])], **{a: r[a] for a in ARMS_C}})
    arms = ("panel", "panel_noshares", "hb", "probit")

    def ci(d):
        d = np.asarray(d, float)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        return [round(float(d.mean()), 2), round(float(d.mean() - h), 2), round(float(d.mean() + h), 2)]

    keys = {"cut diversion to group (pts)": "cut{}_div", "price +20% diversion to group (pts)": "price{}_div",
            "cut: change in check (cents)": "cut{}_check", "cut: fries attach (pts)": "cut{}_fries"}
    S = {}
    for kind in TRUTHS:
        rows = [r for r in res if r["truth"] == kind]
        if not rows:
            continue
        S[kind] = dict(n_surveys=len(rows))
        for label, fmt in keys.items():
            e = {a: [abs(r[a]["metrics"][fmt.format(j)] - r["true"][fmt.format(j)]) * 100 for r in rows for j in CUT]
                 for a in arms}
            S[kind][label] = dict(
                truth=round(float(np.mean([r["true"][fmt.format(j)] for r in rows for j in CUT])) * 100, 2),
                abs_err={a: ci(e[a]) for a in arms},
                panel_minus_hb=ci(np.array(e["panel"]) - np.array(e["hb"])),
                panel_noshares_minus_hb=ci(np.array(e["panel_noshares"]) - np.array(e["hb"])),
                panel_minus_permenu=ci(np.array(e["panel"]) - np.array(e["probit"])),
                coverage={a: sum(r[a]["ranges"][fmt.format(j)][0] <= r["true"][fmt.format(j)]
                                 <= r[a]["ranges"][fmt.format(j)][1] for r in rows for j in CUT) for a in arms})
        S[kind]["shares"] = [{k: round(v, 3) for k, v in r["panel"]["shares"].items()} for r in rows]
        S[kind]["lr_shares"] = [dict(gain=round(r["panel"]["ll"] - r["panel_noshares"]["ll"], 1),
                                     flagged=bool(2 * (r["panel"]["ll"] - r["panel_noshares"]["ll"]) > 2.71))
                                for r in rows]
        S[kind]["seconds"] = {a: [round(r[a]["seconds"]) for r in rows] for a in ARMS_C}
        S[kind]["converged"] = {a: [r[a]["converged"] for r in rows] for a in ARMS_C}
    (HERE / "summary_c.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))



def refine_so(kind, seed, theta, pop=200_000, n=1000, t=10):
    """T62c convergence check: from a step 2 estimate (with shares), a tight float64 L-BFGS then a tighter Newton
    finish; gradient, LL and cut diversion before and after."""
    import torch
    from conjoint.cbc import mnp
    from conjoint.mbc import sections as sx
    torch.set_num_threads(4)
    t0 = time.time()
    log = lambda x: print(f"[{time.time() - t0:7.0f}s] {x}", flush=True)
    price, bought, avail = survey(kind, seed, n, t, so=True)
    m = menu()
    D = sx.SectionData(m, price, bought, avail=avail)
    shares = ARMS_C["panel"]
    spec = sx.make_spec(shares=shares, M=1024, likelihood="panel", taste="factor", n_factors=2, dtype="float64",
                        device=__import__("os").environ.get("T62_DEVICE", "cuda"), budget_mb=24000)
    Xd, G, pad = D.arrays()
    lik = mnp.PanelLik(Xd, G[sx._share_idx(shares)], spec, pad=pad)
    bounds = mnp.theta_bounds(m.P, spec)
    free = np.array([lo is None or hi is None or lo < hi for lo, hi in bounds])
    th0 = np.asarray(theta, float)

    def state(th):
        lik.set_order(th)
        ll, g = lik(th)
        g = np.asarray(g, float)
        inner = free & ~np.isin(np.arange(len(th)), sx._at_bounds(th, m.P, spec, free))
        sim = sx.Simulator(m, th, spec, n=pop, seed=seed)
        R = readout(lambda p, av: sim.play(p, av).mean(0))
        return dict(ll=float(np.asarray(ll).sum()), grad_max=float(np.abs(g[inner]).max()),
                    grad_norm=float(np.linalg.norm(g[inner])), shares=sx.params(m, th, spec)[3],
                    at_bounds=list(map(int, sx._at_bounds(th, m.P, spec, free))),
                    div={f"cut{j}_div": R[f"cut{j}_div"] for j in CUT})
    before = state(th0)
    log(f"before: {before['ll']:.2f}, grad max {before['grad_max']:.3g}")
    f = mnp.fit(lik, th0, max_iter=300, gtol=1e-7, max_rounds=2, bounds=bounds,
                callback=lambda i, ll: log(f"eval {i}: {ll:.2f}") if i % 25 == 0 else None)
    log(f"L-BFGS: {f['ll']:.2f} ({f['n_iter']} iterations, {f['message']})")
    lik.set_order(f["theta"])
    H = mnp.neg_hessian(lik, f["theta"], free)
    fin = mnp.newton_finish(lik, f["theta"], H, free=free, bounds=bounds, tol=0.001)
    log(f"Newton: +{fin['gain']:.3f} nats, {fin['n_iter']} steps, predicted {fin['predicted']:.2g}")
    after = state(fin["theta"])
    return dict(truth=kind, seed=seed, before=before, after=after, lbfgs=dict(message=f["message"], n_iter=f["n_iter"],
                converged=f["converged"]), newton=dict(gain=fin["gain"], predicted=fin["predicted"],
                converged=fin["converged"], n_iter=fin["n_iter"]), seconds=time.time() - t0,
                theta=np.asarray(fin["theta"]).tolist())


def control_so(seed, kind="twin_normal", pop=200_000):
    """T62c noise-shape control: the twin truth with normal base errors (same variance, same t(3) group shocks), sold-
    out menus, per-person probit with shares (step 2's recipe, points only); cut diversion vs this truth."""
    import torch
    from conjoint.mbc import sections as sx
    torch.set_num_threads(4)
    t0 = time.time()
    price, bought, avail = survey(kind, seed, 1000, 10, so=True)
    m = menu()
    D = sx.SectionData(m, price, bought, avail=avail)
    spec = sx.make_spec(shares=ARMS_C["panel"], M=1024, likelihood="panel", taste="factor", n_factors=2,
                        dtype="float32", device="cuda", budget_mb=24000)
    f = sx.fit(D, spec, log=lambda x: print(f"[{time.time() - t0:7.0f}s] {x}", flush=True))
    secs = time.time() - t0
    sim = sx.Simulator(m, f["theta"], f["spec"], n=pop, seed=seed)
    R = readout(lambda p, av: sim.play(p, av).mean(0))
    T = readout(TruthSim(kind, seed, pop).rates)
    return dict(truth=kind, seed=seed, shares=sx.params(m, f["theta"], f["spec"])[3], ll=f["ll"], seconds=secs,
                metrics=R, true=T, theta=np.asarray(f["theta"]).tolist())


def rescore_so(kind, seed, theta, groups=(None, 0.30, 0.20), plan=((1024, (0, 1)), (16384, (0, 1)))):
    """T62c simulation check on a sold-out fit (test R's method): the fitted estimate and the same estimate with the
    group share moved (other parameters fixed; occasion : item kept), scored at M = 1,024 and 16,384, two scrambling
    seeds each, no gradient. If the fitted share's lead shrinks as M grows, simulation bias favours the share."""
    import math
    import torch
    from dataclasses import replace
    from conjoint.cbc import mnp
    from conjoint.mbc import sections as sx
    th = np.asarray(theta, float)
    price, bought, avail = survey(kind, seed, 1000, 10, so=True)
    m = menu()
    D = sx.SectionData(m, price, bought, avail=avail)
    shares = ARMS_C["panel"]
    base = sx.make_spec(shares=shares, M=1024, likelihood="panel", taste="factor", n_factors=2, dtype="float64",
                        device="cuda")
    Xd, G, pad = D.arrays()
    G = G[sx._share_idx(shares)]
    sh = sx.params(m, th, base)[3]
    pts = {}
    for g in groups:
        t = th.copy()
        if g is not None:
            rest = 1 - g
            o, i = sh["occasion"] / (sh["occasion"] + sh["item"]), sh["item"] / (sh["occasion"] + sh["item"])
            t[-2], t[-1] = math.log(g / (rest * i)), math.log(max(rest * o, 1e-6) / (rest * i))
        pts["fitted" if g is None else f"group {g}"] = t
    out = dict(shares={k: sx.params(m, t, base)[3] for k, t in pts.items()}, ll=[])
    t0 = time.time()
    for M, seeds in plan:
        for sd in seeds:
            spec = replace(base, M=M, seed=sd, chunk=max(1, int(40_000 * 2 ** 20 // (60 * M * Xd.shape[1] * Xd.shape[2]))))
            lik = mnp.PanelLik(Xd, G, spec, pad=pad)
            lik.set_order(pts["fitted"])
            for k, t in pts.items():
                ll, _ = lik(t, grad=False)
                row = dict(M=M, seed=sd, point=k, ll=float(ll.sum()), s=round(time.time() - t0))
                out["ll"].append(row)
                print(json.dumps(row), flush=True)
            del lik
            torch.cuda.empty_cache()
    return out


def summary_so(path=HERE / "out_so.json"):
    """T62c step 2: sold-out menus, full chain. The probit picked by BIC (with shares if the LL gain > ln(1000) = 6.9
    nats for the 2 shares) against HB refitted on the same surveys; truth from the HB record. Intervals over 4 cuts x
    3 seeds (registered) and over the 3 per-seed means."""
    from scipy import stats
    res = [r for r in json.loads(path.read_text()) if all(a in r for a in ("panel", "panel_noshares", "hb"))]

    def ci(d):
        d = np.asarray(d, float)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        return [round(float(d.mean()), 2), round(float(d.mean() - h), 2), round(float(d.mean() + h), 2)]

    for r in res:
        gain = r["panel"]["ll"] - r["panel_noshares"]["ll"]
        r["gain"], r["pick"] = gain, ("panel" if gain > np.log(1000) else "panel_noshares")
    keys = {"cut diversion to group (pts)": ("cut{}_div", 100), "price +20% diversion to group (pts)": ("price{}_div", 100),
            "cut: change in check (cents)": ("cut{}_check", 100), "cut: fries attach (pts)": ("cut{}_fries", 100),
            "cut: drink attach (pts)": ("cut{}_drink", 100)}
    S = {}
    for kind in TRUTHS:
        rows = [r for r in res if r["truth"] == kind]
        if not rows:
            continue
        S[kind] = dict(n_surveys=len(rows), picks=[r["pick"] for r in rows], gains=[round(r["gain"], 1) for r in rows],
                       shares=[{k: round(v, 3) for k, v in r["panel"]["shares"].items()} for r in rows],
                       seconds={a: [round(r[a]["seconds"]) for r in rows] for a in ("panel", "panel_noshares", "hb")},
                       converged={a: [r[a]["converged"] for r in rows] for a in ("panel", "panel_noshares")})
        for label, (fmt, sc) in keys.items():
            E = {}
            for a in ("pick", "panel", "panel_noshares", "hb"):
                E[a] = np.array([[abs(r[r["pick"] if a == "pick" else a]["metrics"][fmt.format(j)] - r["true"][fmt.format(j)]) * sc
                                  for j in CUT] for r in rows])
            cov = lambda a: sum(r[r["pick"] if a == "pick" else a]["ranges"][fmt.format(j)][0] <= r["true"][fmt.format(j)]
                                <= r[r["pick"] if a == "pick" else a]["ranges"][fmt.format(j)][1] for r in rows for j in CUT)
            S[kind][label] = dict(
                truth=round(float(np.mean([r["true"][fmt.format(j)] for r in rows for j in CUT])) * sc, 2),
                abs_err={a: round(float(E[a].mean()), 2) for a in E},
                pick_minus_hb=ci((E["pick"] - E["hb"]).ravel()),
                pick_minus_hb_per_seed=ci((E["pick"] - E["hb"]).mean(1)),
                coverage={a: f"{cov(a)}/{4 * len(rows)}" for a in E})
    (HERE / "summary_so.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["summary_c"]:
        summary_c()
    elif sys.argv[1:] == ["summary_so"]:
        summary_so()
    elif sys.argv[1:] == ["summary"]:
        summary()
    elif sys.argv[1:] == ["summary_b"]:
        summary_b()
    elif sys.argv[1:] == ["tiny_b"]:
        t0 = time.time()
        res = []
        for kind in ("null", "twin"):
            res += [one(kind, 1, a, n=120, t=10, hb_iters=400, M=32, pop=20_000, ndraw=10, threads=2, hold=HOLD)
                    for a in ARMS]
        (HERE / "tiny_b.json").write_text(json.dumps(merge(res), indent=1))
        print("seconds", round(time.time() - t0))
        summary_b(HERE / "tiny_b.json")
    elif sys.argv[1:2] == ["tiny"]:
        t0 = time.time()
        res = [one("twin", 1, a, n=120, t=10, hb_iters=400, M=32, pop=20_000, ndraw=10, threads=2) for a in ARMS]
        r = merge(res)[0]
        (HERE / "tiny.json").write_text(json.dumps([r], indent=1))
        print("seconds", round(time.time() - t0))
        print("survey rates", np.round(r["survey_rates"], 2).tolist())
        summary(HERE / "tiny.json")


if app is not None:
    @app.local_entrypoint()
    def single():
        """One probit container (twin, seed 1): timing check before the full run."""
        t0 = time.time()
        r = run_probit.remote(("twin", 1, "probit"))
        r["wall_s"] = time.time() - t0
        (HERE / "out_single.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(dict(wall_s=round(r["wall_s"]), fit_s=round(r["probit"]["seconds"]),
                              converged=r["probit"]["converged"], shares=r["probit"]["shares"],
                              at_bounds=r["probit"]["at_bounds"])))
