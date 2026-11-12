"""T52 note: the same launch measures on markets that are not our model (user 2026-11-12: run it, keep as a note).

Truths, on the tutorial design (4 brands x 4 flavors x 2 packs, linear price, none):
  ec: error-component mixed logit, the kind T37 fitted: normal tastes (tutorial means and SDs) + a normal error
      component per brand / flavor / pack level per choice occasion and one on none, sizes from T37's EC fit on T15
      S1 rep 0 (brand 0.19, flavor 1.36, pack 1.43, none 1.69), Gumbel kernel on every alternative.
  s0: the same mixed logit without error components (HB logit's own family; the guard).
Per truth: 5 surveys, N = 300, 12 tasks of 4 products + none (free-tier size); fitted as production does
(conjoint.cbc.run.run, diagonal tastes, error shares brand / flavor / pack, 256 draws, HB logit 20,000 iterations).
Launches: an 8-product shelf with 3 line-extension pairs; each product in turn is the launch, base = the other 7,
ours = its brand. Truth values by 400,000 simulated shoppers (common draws for base and scenario).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/projects/conjoint/src")
from conjoint.cbc import mnp  # noqa: E402
from conjoint.cbc.data import CbcData  # noqa: E402
from conjoint.cbc.forecast import _money, _tot  # noqa: E402
from conjoint.cbc.run import run  # noqa: E402
from conjoint.cbc.simulate import random_tasks, tutorial_design, tutorial_truth  # noqa: E402
from conjoint.cbc.simulator import Simulator  # noqa: E402

import t52  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
EC_SD = dict(brand=0.19, flavor=1.36, pack=1.43, none=1.69)
N, T, J, REPS = 300, 12, 4, 5
R_TRUTH = 400_000
OCC = 12e6
P = lambda b, f, k: dict(brand=b, flavor=f, pack=k, price=1.99 if k.startswith("250") else 2.49)
SHELF = [P("Volt", "Original", "250ml can"), P("Volt", "Original", "500ml can"), P("Surge", "Berry", "250ml can"),
         P("Surge", "Berry", "500ml can"), P("Apex", "Citrus", "250ml can"), P("Apex", "Citrus", "500ml can"),
         P("Nova", "Mango", "250ml can"), P("Volt", "Berry", "250ml can")]
COST = lambda p: 0.8 if p["pack"].startswith("250") else 1.1


def utilities(rng, d, prof, sds, R):
    """prof (R?, J, k) level indices -> utilities (..., J + 1) with none last, under the truth."""
    t = tutorial_truth()
    X = d.code(prof)                                                          # (..., J + 1, P)
    lead = X.shape[:-2]
    beta = np.asarray(t.b) + np.asarray(t.sd) * rng.standard_normal(lead[:1] + (1,) * (len(lead) - 1) + (d.n_params,))
    U = np.einsum("...jp,...p->...j", X, beta)
    if sds:
        for i, a in enumerate(("brand", "flavor", "pack")):
            Z = sds[a] * rng.standard_normal(lead + (len(d.attributes[i].levels),))
            U[..., :-1] += np.take_along_axis(Z, prof[..., i], -1)
        U[..., -1] += sds["none"] * rng.standard_normal(lead)
    return U + rng.gumbel(size=U.shape)


def survey(rng, d, sds):
    p = random_tasks(rng, d, N, T, J)
    return p, utilities(rng, d, p, sds, N).argmax(-1)


def truth_shares(d, sds, products, seed):
    """(1, J + 1) shares; same shoppers for every shelf (seeded), products coded on the full 8-product list."""
    idx = [next(i for i, q in enumerate(SHELF) if q == p) for p in products]
    full = np.array([[[d.attributes[0].levels.index(p["brand"]), d.attributes[1].levels.index(p["flavor"]),
                       d.attributes[2].levels.index(p["pack"]), d.attributes[3].levels.index(p["price"])]
                      for p in SHELF]])
    out = np.zeros(len(products) + 1)
    for c in range(0, R_TRUTH, 100_000):
        rng = np.random.default_rng([seed, c])
        U = utilities(rng, d, np.repeat(full, 100_000, 0), sds, 100_000)     # (R, 9): 8 products + none
        U = U[:, idx + [len(SHELF)]]
        out += np.bincount(U.argmax(1), minlength=len(products) + 1)
    return (out / R_TRUTH)[None]


def one(sim, d, sds, base, scen, li, seed):
    L = scen[li]
    own_s = [i for i, p in enumerate(scen) if p["brand"] == L["brand"]]
    own_b = [i for i, p in enumerate(base) if p["brand"] == L["brand"]]
    sh = sim.all_shares(scen, ("model", "hb_logit"))
    bsh = sim.all_shares(base, ("model", "hb_logit"))
    sh["truth"], bsh["truth"] = truth_shares(d, sds, scen, seed), truth_shares(d, sds, base, seed)
    Js, Jb = len(scen), len(base)
    o = {}
    for m in ("model", "hb_logit", "truth"):
        v = _money(sim, scen, sh[m], OCC, None, [COST(p) for p in scen])
        bv = _money(sim, base, bsh[m], OCC, None, [COST(p) for p in base])
        new_u = v["units"][:, li]
        added_u = _tot(v["units"], own_s) - _tot(bv["units"], own_b)
        o[m] = dict(added=_tot(v["profit"], own_s) - _tot(bv["profit"], own_b), new=new_u, cann=new_u - added_u,
                    comp=-(_tot(v["units"], [i for i in range(Js) if i not in own_s])
                           - _tot(bv["units"], [i for i in range(Jb) if i not in own_b])),
                    none=-(sh[m][:, Js] - bsh[m][:, Jb]) * OCC)
    near = any(p["brand"] == L["brand"] and p["flavor"] == L["flavor"] for p in base)
    return o, near


def main():
    OUT.mkdir(exist_ok=True)
    f = OUT / "rows_b.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    done = {r["fit"] for r in rows}
    d = tutorial_design()
    for world, sds in (("ec", EC_SD), ("s0", None)):
        for rep in range(REPS):
            name = f"{world}_r{rep}"
            if name in done:
                continue
            t0 = time.time()
            rng = np.random.default_rng([52, ("ec", "s0").index(world), rep])
            p, y = survey(rng, d, sds)
            D = CbcData(d, p, y, np.arange(N))
            res, _, arrays = run(D, mnp.MnpSpec(taste="diagonal", shares=("brand", "flavor", "pack"), M=256),
                                 hb_iters=20000, log=lambda *_: None)
            sim = Simulator(res, hb_draws=arrays["hb_draws"])
            tf = time.time() - t0
            for k in range(len(SHELF)):
                base = [q for i, q in enumerate(SHELF) if i != k]
                o, near = one(sim, d, sds, base, SHELF, k, seed=1000 + rep)
                r = t52.score(o)
                rows.append(dict(world=world, fit=name, launch=k, near=near,
                                 **{f"{m}_{q}": v for m in ("model", "hb_logit") for q, v in r[m].items()},
                                 truth=r["truth"]))
            t52.log(f"{name}: fit {tf:.0f} s, launches {time.time() - t0 - tf:.0f} s")
            f.write_text(json.dumps(rows, indent=0))
    summarize(rows)


def summarize(rows):
    measures = dict(right=1, brier=-1, err_pct=-1, cover=1, src_cann=-1, src_comp=-1, src_none=-1, src_all=-1)
    out = {}
    for world in ("ec", "s0"):
        rs = [r for r in rows if r["world"] == world]
        for sub, rr in (("all", rs), ("near-duplicate", [r for r in rs if r["near"]]),
                        ("distinct", [r for r in rs if not r["near"]])):
            if not rr:
                continue
            o = dict(n=len(rr))
            for q, sign in measures.items():
                o[q] = dict(model=t52.boot(rr, lambda r: r[f"model_{q}"]), hb=t52.boot(rr, lambda r: r[f"hb_logit_{q}"]),
                            diff=t52.boot(rr, lambda r: r[f"model_{q}"] - r[f"hb_logit_{q}"]),
                            better="higher" if sign > 0 else "lower")
            out[f"{world} | {sub}"] = o
    (OUT / "summary_b.json").write_text(json.dumps(out, indent=1))
    for k, o in out.items():
        t52.log(f"{k} (n={o['n']})")
        for m, v in o.items():
            if m != "n":
                t52.log(f"   {m:9s} ours {v['model']}  hb {v['hb']}  diff {v['diff']} ({v['better']} better)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize(json.loads((OUT / "rows_b.json").read_text()))
    else:
        main()
