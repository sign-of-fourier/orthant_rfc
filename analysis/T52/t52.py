"""T52: CBC forecast vs HB logit (TEST.md). Local, CPU, no new fits.

World A: the 20-product showcase fit (N = 1,000) and T44's N = 100 / 200 refits; each product in turn is the launch,
base = the other 19. World B (scale): T41's 60-product `uneven` fits (N = 2,000); each of the 6 off-shelf candidates
is the launch at its base price, base = the 60-product shelf. Ours = the launch's brand. Quantities come from the
shipped forecast helpers (conjoint.cbc.forecast) on the simulator's rows: model = point + 200 parameter draws, HB
logit = its kept posterior draws, truth = the truth's parameters.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/projects/conjoint/src")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "T41"))
from conjoint.cbc.forecast import _money, _tot, forecast  # noqa: E402
from conjoint.cbc.simulator import Simulator  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
T44 = HERE.parent / "T44"
T41 = HERE.parent / "T41"
SHOW_FIT = Path("/var/lib/choson/fits/c12dc088b25c")
SHOW_DS = Path("/var/lib/choson/projects/d592e47ede71/datasets/7c39a24107f1")
OCC = 12e6
HURDLES = (-0.30, -0.15, 0.15, 0.30)                  # hurdle = truth + h x |truth|
MODELS = ("model", "hb_logit", "truth")
SHOW_COST = 0.8


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sim_from(fdir, truth):
    with np.load(fdir / "arrays.npz") as z:
        hb = z["hb_draws"]
    return Simulator(json.loads((fdir / "result.json").read_text()), hb_draws=hb, truth=truth)


def worlds():
    show_truth = json.loads((SHOW_DS / "truth.json").read_text())
    shelf = json.loads((SHOW_FIT / "result.json").read_text())["meta"]["design"]["meta"]["shelf"]
    yield "A", "n1000", lambda: sim_from(SHOW_FIT, show_truth), shelf, None
    for n in ("n100", "n200"):
        for r in range(5):
            t = json.loads((T44 / "data" / f"{n}_r{r}" / "truth.json").read_text())
            yield "A", f"{n}_r{r}", (lambda n=n, r=r, t=t: sim_from(T44 / "fits" / f"{n}_r{r}", t)), shelf, None
    import t41
    w, d = t41.world(), t41.design()
    tr = dict(names=d.names, b=t41.B_TRUE, sd=t41.SD_TRUE, shares=t41.TRUTHS["uneven"], tvar=t41.TVAR)
    lab = lambda c, p: dict(brand=t41.BRANDS[c[0]], flavor=t41.FLAVORS[c[1]], pack=t41.PACKS[c[2]], price=float(p))
    base = t41.snap(w["base"])
    sh60 = [lab(w["combos"][i], base[i]) for i in w["shelf"]]
    cands = [lab(w["combos"][i], base[i]) for i in w["cand"]]
    cost = {json.dumps(lab(w["combos"][i], base[i]), sort_keys=True): float(w["cost"][i]) for i in range(72)}
    for r in range(5):
        yield "B", f"uneven_r{r}", (lambda r=r: sim_from(T41 / "out" / f"uneven_r{r}", tr)), sh60, (cands, cost)


def launches(shelf, extra):
    """-> [(base products, scenario products, launch index in scenario)]"""
    if extra is None:
        return [([p for j, p in enumerate(shelf) if j != i], shelf, i) for i in range(len(shelf))]
    cands, _ = extra
    return [(shelf, shelf + [c], len(shelf)) for c in cands]


def costs_for(ps, extra):
    if extra is None:
        return [SHOW_COST] * len(ps)
    return [extra[1][json.dumps(p, sort_keys=True)] for p in ps]


def one(sim, base, scen, li, extra):
    """Per model: added-profit rows, source-of-volume rows (units), launch units."""
    L = scen[li]
    own_s = [i for i, p in enumerate(scen) if p["brand"] == L["brand"]]
    own_b = [i for i, p in enumerate(base) if p["brand"] == L["brand"]]
    cs, cb = costs_for(scen, extra), costs_for(base, extra)
    t0 = time.time()
    sh = sim.all_shares(scen, MODELS)
    bsh = sim.all_shares(base, MODELS)
    sec = time.time() - t0
    J, Jb = len(scen), len(base)
    comp_s = [i for i in range(J) if i not in own_s]
    comp_b = [i for i in range(Jb) if i not in own_b]
    out = {}
    for m in MODELS:
        v = _money(sim, scen, sh[m], OCC, None, cs)
        bv = _money(sim, base, bsh[m], OCC, None, cb)
        added = _tot(v["profit"], own_s) - _tot(bv["profit"], own_b)
        new_u = v["units"][:, li]
        comp = -(_tot(v["units"], comp_s) - _tot(bv["units"], comp_b))
        none = -(sh[m][:, J] - bsh[m][:, Jb]) * OCC
        added_u = _tot(v["units"], own_s) - _tot(bv["units"], own_b)
        cann = new_u - added_u
        out[m] = dict(added=added, new=new_u, cann=cann, comp=comp, none=none)
    near = any(p["brand"] == L["brand"] and p["flavor"] == L["flavor"] for p in base)
    return out, near, sec, own_s


def score(o):
    """Per launch: per model (not truth) metrics against the truth."""
    t = {k: float(o["truth"][k][0]) for k in o["truth"]}
    res = {}
    for m in ("model", "hb_logit"):
        a = o[m]["added"]
        draws = a[1:]
        right, brier = [], []
        for h in HURDLES:
            H = t["added"] + h * abs(t["added"])
            outcome = t["added"] >= H
            ch = float((draws >= H).mean())
            right.append(float((ch >= 0.5) == outcome))
            brier.append((ch - float(outcome)) ** 2)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        src = {k: abs(float(o[m][k][0]) - t[k]) / t["new"] * 100 for k in ("cann", "comp", "none")}
        res[m] = dict(right=float(np.mean(right)), brier=float(np.mean(brier)),
                      err_abs=abs(float(a[0]) - t["added"]), err_pct=abs(float(a[0]) - t["added"]) / abs(t["added"]) * 100,
                      cover=float(lo <= t["added"] <= hi), **{f"src_{k}": v for k, v in src.items()},
                      src_all=sum(src.values()) / 3)
    res["truth"] = t
    return res


def main():
    OUT.mkdir(exist_ok=True)
    rows, check = [], None
    if (OUT / "rows.json").exists():                  # resume: fits already scored are kept
        d = json.loads((OUT / "rows.json").read_text())
        rows, check = d["rows"], d["check"]
    done = {r["fit"] for r in rows}
    for world, name, mk, shelf, extra in worlds():
        if name in done:
            continue
        t0 = time.time()
        sim = mk()
        secs = []
        for k, (base, scen, li) in enumerate(launches(shelf, extra)):
            o, near, sec, own_s = one(sim, base, scen, li, extra)
            secs.append(sec)
            r = score(o)
            rows.append(dict(world=world, fit=name, launch=k, near=near, **{f"{m}_{q}": v for m in ("model", "hb_logit")
                                                                           for q, v in r[m].items()},
                             truth=r["truth"]))
            if check is None:                         # the shipped card gives the same chance
                H = r["truth"]["added"] * 1.15
                f = forecast(sim, scen, OCC, costs_for(scen, extra), own_s, None,
                             dict(products=base, unit_costs=costs_for(base, extra),
                                  own=[i for i, p in enumerate(base) if p["brand"] == scen[li]["brand"]]),
                             dict(metric="profit", amount=H, basis="added"), ("model",))
                check = dict(card=f["models"]["model"]["hurdle"]["chance"],
                             here=float((o["model"]["added"][1:] >= H).mean()))
                log(f"card check {check}")
        log(f"{world} {name}: {len(secs)} launches, {time.time() - t0:.0f} s, shares {np.mean(secs):.1f} s per launch")
        (OUT / "rows.json").write_text(json.dumps(dict(rows=rows, check=check), indent=0))
    summarize(rows, check)


def boot(rows, f, B=4000, seed=0):
    """Mean of f(row) with a 95% CI; rows grouped by fit, fits resampled then launches within."""
    rng = np.random.default_rng(seed)
    fits = sorted({r["fit"] for r in rows})
    g = [np.array([f(r) for r in rows if r["fit"] == x]) for x in fits]
    est = float(np.mean(np.concatenate(g)))
    bs = []
    for _ in range(B):
        pick = rng.integers(0, len(g), len(g)) if len(g) > 1 else [0]
        bs.append(np.mean(np.concatenate([gi[rng.integers(0, len(gi), len(gi))] for gi in (g[i] for i in pick)])))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(est, 4), round(float(lo), 4), round(float(hi), 4)]


def summarize(rows, check):
    groups = {
        "A N=1,000": [r for r in rows if r["fit"] == "n1000"],
        "A N=100/200": [r for r in rows if r["world"] == "A" and r["fit"] != "n1000"],
        "B 60 products": [r for r in rows if r["world"] == "B"],
    }
    measures = dict(right=("right", 1), brier=("brier", -1), err_pct=("err_pct", -1), cover=("cover", 1),
                    src_cann=("src_cann", -1), src_comp=("src_comp", -1), src_none=("src_none", -1),
                    src_all=("src_all", -1))
    out = {}
    for gname, rs in groups.items():
        for sub, rr in (("all", rs), ("near-duplicate", [r for r in rs if r["near"]]),
                        ("distinct", [r for r in rs if not r["near"]])):
            if not rr:
                continue
            o = dict(n=len(rr))
            for k, (q, sign) in measures.items():
                o[k] = dict(model=boot(rr, lambda r: r[f"model_{q}"]), hb=boot(rr, lambda r: r[f"hb_logit_{q}"]),
                            diff=boot(rr, lambda r: r[f"model_{q}"] - r[f"hb_logit_{q}"]), better="higher" if sign > 0 else "lower")
            out[f"{gname} | {sub}"] = o
    (OUT / "summary.json").write_text(json.dumps(dict(groups=out, check=check), indent=1))
    for k, o in out.items():
        log(f"{k} (n={o['n']})")
        for m, v in o.items():
            if m != "n":
                log(f"   {m:9s} ours {v['model']}  hb {v['hb']}  diff {v['diff']} ({v['better']} better)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        d = json.loads((OUT / "rows.json").read_text())
        summarize(d["rows"], d["check"])
    else:
        main()
