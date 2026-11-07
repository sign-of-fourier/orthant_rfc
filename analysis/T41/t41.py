"""T41: a 60-product category review with a launch, scored against a known truth (TEST.md).

    python t41.py data   --runs uneven:0                     # local: world, survey, holdout (out/<run>/)
    python t41.py fit    --runs uneven:0                     # Modal H100: Choson's premium fit (the product's run())
    python t41.py truth  --truths uneven                     # local: truth shoppers, D1 / D2 truth-best (cached)
    python t41.py score  --runs uneven:0                     # local: every arm's D1 / D2 picks, truth values, forecasts
    python t41.py summary

The Choson arm is the product itself: conjoint.cbc.run.run() on an H100 with the premium settings (diagonal tastes,
error shares for brand / flavor / pack, 1,024 draws), the same code the site sends to Modal, in this test's own app.
HB logit comes from the same run (the product's HB, 20,000 iterations, 100 saved draws).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CONJ = Path.home() / "projects" / "conjoint" / "src"
if CONJ.exists():
    sys.path.insert(0, str(CONJ))

SEED = 41
BRANDS = ["Volt", "Surge", "Apex", "Nova", "Bolt", "Rush"]
FLAVORS = ["Original", "Berry", "Citrus", "Mango", "Cherry", "Lime"]
PACKS = ["250ml can", "500ml can"]
BRAND_PREM = [0.30, 0.20, 0.10, 0.0, -0.10, -0.20]
FLAVOR_COST = [0.0, 0.05, 0.05, 0.08, 0.08, 0.10]
MULT = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
GRID = np.round(np.arange(1.10, 3.401, 0.10), 2)                     # tested prices (linear attribute levels)
N_RESP, T_TASKS, J_TASK, N_HOLD = 2000, 15, 12, 6
K_KEEP, N_CAND, N_LAUNCH = 40, 6, 2
TVAR = math.pi ** 2 / 6
#        Surge Apex Nova Bolt Rush | Berry Citrus Mango Cherry Lime | 500ml price none
B_TRUE = [0.2, 0.1, -0.1, -0.3, -0.4, 0.3, 0.1, 0.2, -0.1, -0.2, 0.9, -1.6, 1.0]
SD_TRUE = [0.5] * 5 + [0.6] * 5 + [0.4, 0.4, 1.0]
TRUTHS = {"uneven": dict(brand=0.25, flavor=0.40, pack=0.05, product=0.30),
          "flat": dict(product=1.0),
          # T43 guard: a real decision tree, flavor -> brand -> pack (a shock per flavor, one per flavor x brand
          # branch shared by its two packs, then the product's own)
          "tree": dict(flavor=0.40, flavor_brand=0.25, product=0.35)}
R_TRUTH = 300_000
R_MODEL = 100_000                      # Choson arm: simulated shoppers at the point estimate
RFC_R_MEANS, RFC_R_DRAWS = 50, 2
RFC_SIG = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
RFC_G = [0.6, 0.8, 1.0, 1.2, 1.5]
ARMS_STD = ("sop_means", "rfc_means", "sop_draws", "rfc_draws")
GPU_TIMEOUT = 16 * 60                  # pilot rule: past 15 min, N drops to 1,500


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------
def world():
    """72 combinations; 60 on the shelf, 12 off it, 6 of those the launch candidates (one per brand)."""
    combos = np.array([(b, f, p) for b in range(6) for f in range(6) for p in range(2)])
    rng = np.random.default_rng([SEED, 0])
    off, cand = [], []
    for b in range(6):
        idx = np.flatnonzero(combos[:, 0] == b)
        pick = rng.choice(idx, 2, replace=False)
        off += list(pick)
        cand.append(int(pick[0]))
    shelf = np.array([i for i in range(72) if i not in off])
    cand = np.array(cand)
    base = 1.69 + np.array(BRAND_PREM)[combos[:, 0]] + 0.70 * combos[:, 2]
    cost = 0.40 * base + 0.15 * combos[:, 2] + np.array(FLAVOR_COST)[combos[:, 1]]
    return dict(combos=combos, shelf=shelf, cand=cand, pool=np.r_[shelf, cand], base=base, cost=cost)


def snap(p):
    return GRID[np.abs(GRID[None] - np.asarray(p)[..., None]).argmin(-1)]


def design():
    from conjoint.cbc.design import Attribute, Design
    return Design(attributes=[Attribute("brand", BRANDS), Attribute("flavor", FLAVORS), Attribute("pack", PACKS),
                              Attribute("price", [float(x) for x in GRID], kind="linear")],
                  none=True, price="price", meta=dict(study="T41: 60-product energy drink category", currency="USD"))


def x_products(d, combos, prices):
    """(C, P) coded products."""
    gi = np.abs(GRID[None] - np.asarray(prices)[:, None]).argmin(1)
    prof = np.c_[combos, gi][None]                                       # (1, C, k)
    return d.code(prof)[0, :-1]                                          # drop the none row


def shocks(rng, R, combos, shares, n_lv=(6, 6, 2)):
    """Error draws for R shoppers on products combos (C, 3) and none: (R, C), (R,)."""
    E = math.sqrt(shares.get("product", 0.0) * TVAR) * rng.standard_normal((R, len(combos)))
    for a, name in enumerate(("brand", "flavor", "pack")):
        s = shares.get(name, 0.0)
        if s > 0:
            Z = rng.standard_normal((R, n_lv[a]))
            E += math.sqrt(s * TVAR) * Z[:, combos[:, a]]
    s = shares.get("flavor_brand", 0.0)
    if s > 0:
        Z = rng.standard_normal((R, 36))
        E += math.sqrt(s * TVAR) * Z[:, combos[:, 1] * 6 + combos[:, 0]]
    return E, math.sqrt(TVAR) * rng.standard_normal(R)


def make_data(truth, rep):
    from conjoint.cbc.simulate import to_long
    w, d = world(), design()
    r_data, r_hold = [np.random.default_rng(s) for s in np.random.SeedSequence([SEED, list(TRUTHS).index(truth), rep]).spawn(2)]
    sh = TRUTHS[truth]
    beta = np.array(B_TRUE) + np.array(SD_TRUE) * r_data.standard_normal((N_RESP, len(B_TRUE)))
    pick = np.argsort(r_data.random((N_RESP, T_TASKS, len(w["pool"]))), -1)[..., :J_TASK]
    cmb = w["combos"][w["pool"][pick]]                                    # (N, T, J, 3)
    price = snap(w["base"][w["pool"][pick]] * MULT[r_data.integers(0, 5, pick.shape)])
    gi = np.abs(GRID[None] - price.reshape(-1)[:, None]).argmin(1).reshape(price.shape)
    prof = np.concatenate([cmb, gi[..., None]], -1)
    X = d.code(prof)                                                      # (N, T, J + 1, P)
    U = np.einsum("ntjp,np->ntj", X, beta)
    eps = np.zeros(U.shape)
    for n0 in range(0, N_RESP, 500):                                     # per respondent-task level shocks
        n1 = min(N_RESP, n0 + 500)
        m = n1 - n0
        e = math.sqrt(sh.get("product", 0.0) * TVAR) * r_data.standard_normal((m, T_TASKS, J_TASK))
        for a, name in enumerate(("brand", "flavor", "pack")):
            s = sh.get(name, 0.0)
            if s > 0:
                Z = r_data.standard_normal((m, T_TASKS, (6, 6, 2)[a]))
                e += math.sqrt(s * TVAR) * np.take_along_axis(Z, cmb[n0:n1, :, :, a], 2)
        s = sh.get("flavor_brand", 0.0)
        if s > 0:
            Z = r_data.standard_normal((m, T_TASKS, 36))
            e += math.sqrt(s * TVAR) * np.take_along_axis(Z, cmb[n0:n1, :, :, 1] * 6 + cmb[n0:n1, :, :, 0], 2)
        eps[n0:n1, :, :J_TASK] = e
        eps[n0:n1, :, J_TASK] = math.sqrt(TVAR) * r_data.standard_normal((m, T_TASKS))
    y = (U + eps).argmax(-1)
    # holdout: 6 fixed tasks, the same for everyone, new errors
    rh = np.random.default_rng([SEED, 7])
    hp = np.stack([rh.choice(len(w["pool"]), J_TASK, replace=False) for _ in range(N_HOLD)])
    hc = w["combos"][w["pool"][hp]]
    hpr = snap(w["base"][w["pool"][hp]] * MULT[rh.integers(0, 5, hp.shape)])
    obs = []
    for i in range(N_HOLD):
        Xh = x_products(d, hc[i], hpr[i])
        E, e0 = shocks(r_hold, N_RESP, hc[i], sh)
        Uh = np.c_[beta @ Xh.T + E, beta[:, -1] + e0]
        obs.append(np.bincount(Uh.argmax(1), minlength=J_TASK + 1) / N_RESP)
    o = OUT / f"{truth}_r{rep}"
    o.mkdir(parents=True, exist_ok=True)
    to_long(d, prof, y).to_csv(o / "responses.csv", index=False)
    d.save(o / "design.json")
    np.savez_compressed(o / "holdout.npz", pool_idx=hp, combos=hc, prices=hpr, obs=np.array(obs))
    none = float((y == J_TASK).mean())
    log(f"data {truth} r{rep}: none share {none:.3f}, holdout none {np.mean([x[-1] for x in obs]):.3f}")
    return o


# ---------------------------------------------------------------------------
# Choson fit on an H100 (the product's run(), its premium settings)
# ---------------------------------------------------------------------------
try:
    import modal
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("orthant-rfc-t41")

    @app.function(image=image, gpu="H100", timeout=GPU_TIMEOUT)
    def fit_h100(csv_text: str, design_dict: dict) -> dict:
        import pandas as pd
        from conjoint.cbc import mnp
        from conjoint.cbc.data import CbcData
        from conjoint.cbc.design import Design
        from conjoint.cbc.run import run

        t0 = time.time()
        D = CbcData.from_long(pd.read_csv(io.StringIO(csv_text)), Design.from_dict(design_dict))
        spec = mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=1024, device="cuda",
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
    todo = [(t, r) for t, r in runs if not (OUT / f"{t}_r{r}" / "result.json").exists()]
    if not todo:
        return
    with modal.enable_output(), app.run():
        calls = {}
        for t, r in todo:
            o = OUT / f"{t}_r{r}"
            calls[(t, r)] = fit_h100.spawn((o / "responses.csv").read_text(), Design.load(o / "design.json").to_dict())
        for (t, r), c in calls.items():
            o = OUT / f"{t}_r{r}"
            out = c.get()
            (o / "result.json").write_text(out["result"])
            (o / "respondents.csv").write_text(out["respondents_csv"])
            (o / "arrays.npz").write_bytes(out["arrays_npz"])
            tm = json.loads(out["result"])["meta"].get("timings", {})
            log(f"fit {t} r{r}: {out['seconds'] / 60:.1f} min ({json.dumps({k: round(v) for k, v in tm.items()})})")


# ---------------------------------------------------------------------------
# Scorers: rows of shoppers (argmax) or respondents / draws (logit)
# ---------------------------------------------------------------------------
class Argmax:
    """U (R, C) utilities of C columns, u0 (R,) none. Value of a set = mean margin of what each shopper buys."""
    kind = "argmax"

    def __init__(self, U, u0):
        self.U, self.u0 = U.astype(np.float32), u0.astype(np.float32)

    def base(self, cols, mg):
        """Per-row value and best utility of a set of columns."""
        Us = self.U[:, cols]
        i = Us.argmax(1)
        ub = Us[np.arange(len(Us)), i]
        buy = ub > self.u0
        return np.where(buy, mg[cols][i], 0.0), np.maximum(ub, self.u0)

    def value(self, cols, mg):
        return float(self.base(cols, mg)[0].mean())

    def swap_values(self, ins, outs, mg):
        """(len(ins), len(outs)) values of dropping ins[a], adding outs[b]."""
        Us = self.U[:, ins]
        o = np.argsort(-Us, 1)[:, :2]
        rows = np.arange(len(Us))
        u1, u2 = Us[rows, o[:, 0]], Us[rows, o[:, 1]]
        m1, m2 = mg[ins][o[:, 0]], mg[ins][o[:, 1]]
        Uo, mo = self.U[:, outs], mg[outs]
        out = np.empty((len(ins), len(outs)))
        for a in range(len(ins)):
            hit = o[:, 0] == a
            cu = np.where(hit, u2, u1)
            cm = np.where(hit, m2, m1)
            win = Uo > cu[:, None]
            cur = np.where(cu > self.u0, cm, 0.0)
            v = np.where(win, np.where(Uo > self.u0[:, None], mo[None], 0.0), cur[:, None])
            out[a] = v.mean(0)
        return out

    def add_values(self, ins, outs, mg):
        if len(ins):
            cur, ub = self.base(ins, mg)
        else:
            cur, ub = np.zeros(len(self.U)), self.u0
        Uo = self.U[:, outs]
        return np.where(Uo > ub[:, None], mg[outs][None], cur[:, None]).mean(0)

    def drop_values(self, ins, mg):
        Us = self.U[:, ins]
        o = np.argsort(-Us, 1)[:, :2]
        rows = np.arange(len(Us))
        v1 = np.where(Us[rows, o[:, 0]] > self.u0, mg[ins][o[:, 0]], 0.0)
        v2 = np.where(Us[rows, o[:, 1]] > self.u0, mg[ins][o[:, 1]], 0.0)
        tot = v1.sum()
        return np.array([(tot - v1[o[:, 0] == a].sum() + v2[o[:, 0] == a].sum()) / len(Us) for a in range(len(ins))])

    def options(self, base_cols, extra, mg):
        """Values of base + each tuple of extra columns."""
        cur, ub = self.base(base_cols, mg)
        out = []
        for cols in extra:
            v, u = cur.copy(), ub.copy()
            for c in cols:
                w = self.U[:, c] > u
                v = np.where(w, mg[c], v)
                u = np.maximum(u, self.U[:, c])
            out.append(v.mean())
        return np.array(out)


class Logit:
    """V (R, C), v0 (R,): share of preference within the set."""
    kind = "logit"

    def __init__(self, V, v0):
        top = np.maximum(V.max(1), v0)
        self.E = np.exp(V - top[:, None]).astype(np.float32)
        self.e0 = np.exp(v0 - top)

    def nd(self, cols, mg):
        Es = self.E[:, cols]
        return (Es * mg[cols]).sum(1), Es.sum(1) + self.e0

    def value(self, cols, mg):
        n, d = self.nd(cols, mg)
        return float((n / d).mean())

    def swap_values(self, ins, outs, mg):
        n, d = self.nd(ins, mg)
        Eo = self.E[:, outs]
        nm_o = Eo * mg[outs]
        out = np.empty((len(ins), len(outs)))
        for a, c in enumerate(ins):
            ea = self.E[:, c]
            out[a] = (((n - ea * mg[c])[:, None] + nm_o) / ((d - ea)[:, None] + Eo)).mean(0)
        return out

    def add_values(self, ins, outs, mg):
        n, d = self.nd(ins, mg) if len(ins) else (np.zeros(len(self.E)), self.e0)
        Eo = self.E[:, outs]
        return ((n[:, None] + Eo * mg[outs]) / (d[:, None] + Eo)).mean(0)

    def drop_values(self, ins, mg):
        n, d = self.nd(ins, mg)
        Ei = self.E[:, ins]
        return ((n[:, None] - Ei * mg[ins]) / (d[:, None] - Ei)).mean(0)

    def options(self, base_cols, extra, mg):
        n, d = self.nd(base_cols, mg)
        return np.array([((n + sum(self.E[:, c] * mg[c] for c in cols)) / (d + sum(self.E[:, c] for c in cols))).mean()
                         for cols in extra])


def swaps(f, cols, universe, mg):
    cols = list(cols)
    v = f.value(cols, mg)
    while True:
        outs = [c for c in universe if c not in cols]
        S = f.swap_values(cols, outs, mg)
        a, b = np.unravel_index(S.argmax(), S.shape)
        if S[a, b] <= v + 1e-12:
            return cols, v
        cols[a] = outs[b]
        v = float(S[a, b])


def search(f, universe, k, mg, seed=0):
    """Add the best then swaps; drop the worst then swaps; a random start then swaps. Best by own value."""
    starts = []
    cols = []
    while len(cols) < k:
        outs = [c for c in universe if c not in cols]
        cols.append(outs[int(f.add_values(cols, outs, mg).argmax())])
    starts.append(cols)
    cols = list(universe)
    while len(cols) > k:
        cols.pop(int(f.drop_values(cols, mg).argmax()))
    starts.append(cols)
    starts.append(list(np.random.default_rng([SEED, 3, seed]).choice(universe, k, replace=False)))
    best = None
    for s in starts:
        c, v = swaps(f, s, universe, mg)
        if best is None or v > best[1] + 1e-12:
            best = (sorted(int(x) for x in c), v)
    return best


# ---------------------------------------------------------------------------
# Columns: the 60 shelf products at base prices, then each candidate at each of its 5 prices
# ---------------------------------------------------------------------------
def columns():
    w = world()
    combos = np.r_[w["combos"][w["shelf"]], np.repeat(w["combos"][w["cand"]], 5, 0)]
    prices = np.r_[snap(w["base"][w["shelf"]]), snap((w["base"][w["cand"]][:, None] * MULT[None]).ravel())]
    cost = np.r_[w["cost"][w["shelf"]], np.repeat(w["cost"][w["cand"]], 5)]
    return combos, prices, prices - cost


def d2_options():
    from itertools import combinations, product
    n = len(world()["shelf"])
    return [tuple(n + 5 * a + pa for a, pa in ((i, p), (j, q)))
            for i, j in combinations(range(N_CAND), 2) for p, q in product(range(5), range(5))]


def truth_scorer(truth):
    d = design()
    combos, prices, _ = columns()
    X = x_products(d, combos, prices)
    rng = np.random.default_rng([SEED, 500, list(TRUTHS).index(truth)])
    beta = np.array(B_TRUE) + np.array(SD_TRUE) * rng.standard_normal((R_TRUTH, len(B_TRUE)))
    E, e0 = shocks(rng, R_TRUTH, combos, TRUTHS[truth])
    return Argmax(beta @ X.T + E, beta[:, -1] + e0)


def truth_best(truth):
    """D1 truth-searched best and its value; D2 values of all options on the truth-best kept range (cached)."""
    f = OUT / f"truth_{truth}.json"
    if f.exists():
        return json.loads(f.read_text())
    T = truth_scorer(truth)
    _, _, mg = columns()
    shelf = list(range(len(world()["shelf"])))
    t0 = time.time()
    cols, v = search(T, shelf, K_KEEP, mg)
    log(f"truth {truth}: D1 search {time.time() - t0:.0f} s, value {v:.4f}, full shelf {T.value(shelf, mg):.4f}")
    opts = d2_options()
    d2 = T.options(cols, opts, mg)
    out = dict(d1_keep=cols, d1_value=v, full_value=T.value(shelf, mg), d2_values=d2.tolist(),
               d2_base=T.value(cols, mg))
    f.write_text(json.dumps(out))
    return out


# ---------------------------------------------------------------------------
# Arms from a fit
# ---------------------------------------------------------------------------
def choson_scorer(o):
    from conjoint.cbc.optimizer import Shoppers
    from conjoint.cbc.simulator import Simulator
    sim = Simulator(json.loads((o / "result.json").read_text()))
    sh = Shoppers(sim, R=R_MODEL, seed=11)
    d = sim.design
    combos, prices, _ = columns()
    X = x_products(d, combos, prices)
    U = sh.beta @ X.T + sh.sd_product * sh.rng.standard_normal((R_MODEL, len(combos)))
    for a, s in sh.level_shock.items():
        i = [x.name for x in d.attributes].index(a)
        U = U + s[:, combos[:, i]]
    return Argmax(U, sh.none_u), sim


def hb_rows(o):
    import pandas as pd
    d = design()
    resp = pd.read_csv(o / "respondents.csv")
    B = resp[[f"hb:{n}" for n in d.names]].to_numpy(float)
    with np.load(o / "arrays.npz") as z:
        Bd = z["hb_draws"].astype(np.float32)                              # (S, N, P)
    return B, Bd.transpose(1, 0, 2).reshape(-1, Bd.shape[-1])


def rfc_utils(B, R_l, sig, combos, X, rng):
    """Utilities with RFC attribute shocks (one per level of brand, flavor, pack; none sqrt(3) sig), rows B x R_l."""
    V = np.repeat((B @ X.T).astype(np.float32), R_l, 0)
    v0 = np.repeat(B[:, -1], R_l)
    if sig > 0:
        n = len(V)
        for a, L in enumerate((6, 6, 2)):
            Z = rng.standard_normal((n, L)).astype(np.float32)
            V += sig * Z[:, combos[:, a]]
        v0 = v0 + math.sqrt(3) * sig * rng.standard_normal(n)
    return V, v0


def tune_rfc(B, R_l, o, seed):
    d = design()
    h = np.load(o / "holdout.npz")
    best = None
    sop_mae = None
    for sig in RFC_SIG:
        for g in RFC_G:
            err = []
            for i in range(N_HOLD):
                X = x_products(d, h["combos"][i], h["prices"][i])
                V, v0 = rfc_utils(B, R_l, sig, h["combos"][i], X, np.random.default_rng([seed, i]))
                U = np.c_[V, v0] / g
                P = np.exp(U - U.max(1, keepdims=True))
                err.append(np.abs((P / P.sum(1, keepdims=True)).mean(0) - h["obs"][i]).mean())
            m = float(np.mean(err))
            if sig == 0 and g == 1.0:
                sop_mae = m
            if best is None or m < best[2]:
                best = (sig, g, m)
    return dict(sig=best[0], g=best[1], mae=best[2], sop_mae=sop_mae)


def std_scorers(o):
    d = design()
    combos, prices, _ = columns()
    X = x_products(d, combos, prices)
    B, Bd = hb_rows(o)
    tm = tune_rfc(B, RFC_R_MEANS, o, 7000)
    td = tune_rfc(Bd, RFC_R_DRAWS, o, 7100)
    out = {"sop_means": Logit(B @ X.T, B[:, -1]), "sop_draws": Logit(Bd @ X.T, Bd[:, -1])}
    V, v0 = rfc_utils(B, RFC_R_MEANS, tm["sig"], combos, X, np.random.default_rng(900))
    out["rfc_means"] = Logit(V / tm["g"], v0 / tm["g"])
    V, v0 = rfc_utils(Bd, RFC_R_DRAWS, td["sig"], combos, X, np.random.default_rng(901))
    out["rfc_draws"] = Logit(V / td["g"], v0 / td["g"])
    return out, dict(rfc_means=tm, rfc_draws=td)


def score(truth, rep):
    o = OUT / f"{truth}_r{rep}"
    tb = truth_best(truth)
    T = truth_scorer(truth)
    _, _, mg = columns()
    shelf = list(range(len(world()["shelf"])))
    opts = d2_options()
    arms, tune = std_scorers(o)
    arms["choson"], sim = choson_scorer(o)
    res = dict(truth=truth, rep=rep, tune=tune, arms={})
    for name, f in arms.items():
        t0 = time.time()
        keep, v = search(f, shelf, K_KEEP, mg, seed=rep)
        tv = T.value(keep, mg)
        d2_own = f.options(tb["d1_keep"], opts, mg)
        i = int(d2_own.argmax())
        res["arms"][name] = dict(d1_keep=keep, d1_own=v, d1_true=tv, d2_pick=list(opts[i]), d2_own=float(d2_own[i]),
                                 d2_true=tb["d2_values"][i], seconds=time.time() - t0)
        log(f"{truth} r{rep} {name:10s}: D1 own {v:.4f} true {tv:.4f}  D2 own {d2_own[i]:.4f} true "
            f"{tb['d2_values'][i]:.4f}  ({time.time() - t0:.0f} s)")
        del f
    (o / "score.json").write_text(json.dumps(res, indent=1))
    return res


def summary():
    from scipy import stats
    out = {}
    for truth in TRUTHS:
        fs = sorted(OUT.glob(f"{truth}_r*/score.json"))
        if not fs:
            continue
        rs = [json.loads(f.read_text()) for f in fs]
        tb = truth_best(truth)
        d1_best = max([tb["d1_value"]] + [a["d1_true"] for r in rs for a in r["arms"].values()])
        d2_best = max(tb["d2_values"])
        reg = lambda r, a, dec: 100 * ((d1_best - r["arms"][a]["d1_true"]) / d1_best if dec == "D1" else  # noqa: E731
                                       (d2_best - r["arms"][a]["d2_true"]) / d2_best)
        fc = lambda r, a, dec: 100 * (r["arms"][a][f"{dec.lower()}_own"] / r["arms"][a][f"{dec.lower()}_true"] - 1)  # noqa: E731
        rows = {}
        for dec in ("D1", "D2"):
            for a in ("choson",) + ARMS_STD:
                rows[(dec, a)] = dict(regret=[reg(r, a, dec) for r in rs], forecast=[fc(r, a, dec) for r in rs])
        k = len(rs)
        print(f"\n{truth}: {k} surveys. Regret = points of % best profit (D1 best {d1_best:.4f}, D2 best "
              f"{d2_best:.4f}; D2 range of options {min(tb['d2_values']):.4f}-{d2_best:.4f}, kept range alone "
              f"{tb['d2_base']:.4f}). Forecast = own / true - 1, %.")
        res = {}
        for dec in ("D1", "D2"):
            best_std = min(ARMS_STD, key=lambda a: np.mean(rows[(dec, a)]["regret"]))
            for a in ("choson",) + ARMS_STD:
                r = rows[(dec, a)]
                print(f"  {dec} {a:10s} regret {np.mean(r['regret']):6.3f}  per {' '.join(f'{x:.2f}' for x in r['regret'])}"
                      f"  forecast {np.mean(r['forecast']):+6.1f}% (|.| {np.mean(np.abs(r['forecast'])):.1f})")
            dl = np.array(rows[(dec, best_std)]["regret"]) - np.array(rows[(dec, "choson")]["regret"])
            se = float(dl.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan")
            p = float(2 * stats.t.sf(abs(dl.mean()) / se, k - 1)) if k > 1 and se > 0 else float("nan")
            fd = (np.abs(rows[(dec, best_std)]["forecast"]) - np.abs(rows[(dec, "choson")]["forecast"]))
            fse = float(fd.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan")
            res[dec] = dict(best_std=best_std, delta=float(dl.mean()), se=se, p=p, per=dl.tolist(),
                            forecast_delta=float(fd.mean()), forecast_se=fse)
            print(f"  {dec}: best standard arm {best_std}, delta {dl.mean():+.3f} (SE {se:.3f}, p {p:.3f}); "
                  f"|forecast| delta {fd.mean():+.1f} (SE {fse:.1f})")
        out[truth] = dict(rows={f"{d}|{a}": v for (d, a), v in rows.items()}, decisions=res)
        if truth == "uneven" and k > 1:
            ps = sorted(("D1", "D2"), key=lambda d: res[d]["p"])
            hp, run_ = {}, 0.0
            for i, dd in enumerate(ps):
                run_ = max(run_, min(1.0, (2 - i) * res[dd]["p"]))
                hp[dd] = run_
            holds = any(res[dd]["delta"] > 2 * res[dd]["se"] and res[dd]["delta"] >= 0.5 for dd in ("D1", "D2"))
            kill = all(res[dd]["delta"] < 0.5 for dd in ("D1", "D2"))
            v = "HOLDS" if holds else "KILL" if kill else "INCONCLUSIVE"
            out[truth]["holm"], out[truth]["verdict"] = hp, v
            print(f"  Holm p {hp}; verdict {v}")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def parse_runs(s):
    return [(x.split(":")[0], int(x.split(":")[1])) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "fit", "truth", "score", "summary"])
    ap.add_argument("--runs", default="uneven:0")
    ap.add_argument("--truths", default="uneven")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.stage == "data":
        for t, r in parse_runs(a.runs):
            make_data(t, r)
    elif a.stage == "fit":
        run_fits(parse_runs(a.runs))
    elif a.stage == "truth":
        for t in a.truths.split(","):
            truth_best(t)
    elif a.stage == "score":
        for t, r in parse_runs(a.runs):
            score(t, r)
    else:
        summary()
