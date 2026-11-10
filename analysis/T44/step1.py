"""T44 Step 1: test next on small studies (N = 100 / 200 subsamples of the showcase), shared posterior draws.

Per fit: stand-alone conversions per posterior draw (model: 200 parameter draws; HB logit: its kept draws) and in
the truth. Controls: fitted top 3 and 5 median products. Batches of k from the other 19, every batch valued:
  PI (batch probability of improvement) = share of draws where some arm beats the control by delta;
  EI (batch expected improvement)       = mean over draws of max_j (p_j - p_c - delta)^+.
Ties broken at random (seeded). Scored against the truth: the batch holds a true winner; the batch's best true lift.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t44  # noqa: E402
from conjoint.cbc.simulator import Simulator  # noqa: E402

HERE = Path(__file__).parent
KS, DELTAS = (2, 3, 4), (0.0, 0.01)


def sim_for(fdir):
    fdir = Path(fdir)
    with np.load(fdir / "arrays.npz") as z:
        hb = z["hb_draws"]
    truth = json.loads((HERE / "data" / fdir.name / "truth.json").read_text())
    return Simulator(json.loads((fdir / "result.json").read_text()), hb_draws=hb, truth=truth)


def best(values, rng):
    v = np.asarray(values)
    ties = np.flatnonzero(v >= v.max() - 1e-12)
    return int(rng.choice(ties))


def one_fit(fdir, rng):
    sim = sim_for(fdir)
    pm, ph, pt = t44.conversions(sim)
    order = np.argsort(-pm[0])
    controls = [int(c) for c in order[[0, 1, 2]]] + [int(c) for c in order[[7, 8, 9, 10, 11]]]
    rows = []
    for c in controls:
        cand = [j for j in range(20) if j != c]
        for dl in DELTAS:
            Lm = pm[1:, cand] - pm[1:, [c]] - dl                                 # (draws, 19) lift over the bar
            Lh = ph[1:, cand] - ph[1:, [c]] - dl
            tl = pt[cand] - pt[c]
            own_m = (Lm > 0).mean(0)
            for k in KS:
                subs = list(combinations(range(19), k))
                S = np.array(subs)
                pi_m = (Lm[:, S] > 0).any(2).mean(0)                             # (n_subsets,)
                ei_m = np.clip(Lm[:, S], 0, None).max(2).mean(0)
                pi_h = (Lh[:, S] > 0).any(2).mean(0)
                arms = dict(
                    pi=subs[best(pi_m, rng)], ei=subs[best(ei_m, rng)],
                    topk_own=tuple(np.argsort(-(own_m + 1e-9 * rng.random(19)))[:k]),
                    topk_point=tuple(np.argsort(-pm[0, cand])[:k]),
                    hb_pi=subs[best(pi_h, rng)], hb_topk_point=tuple(np.argsort(-ph[0, cand])[:k]))
                r = dict(fit=Path(fdir).name, control=c, control_rank=int(np.flatnonzero(order == c)[0]), delta=dl,
                         k=k, in_reach=int(((own_m > .05) & (own_m < .95)).sum()),
                         true_winners=int((tl > dl).sum()), arms={})
                for a, s in arms.items():
                    s = list(s)
                    r["arms"][a] = dict(products=[cand[i] for i in s], holds=bool((tl[s] > dl).any()),
                                        lift=float(tl[s].max()), pi=float((Lm[:, s] > 0).any(1).mean()))
                rows.append(r)
    return dict(post_sd=float(pm[1:].std(0).mean()), rows=rows)


def summary(fits):
    rows = [r for f in fits.values() for r in f["rows"]]
    names = list(fits)
    arms = list(rows[0]["arms"])
    rng = np.random.default_rng(1)
    out = {}
    for sub, keep in [("all", lambda r: True), ("champion", lambda r: r["control_rank"] < 3),
                      ("median", lambda r: r["control_rank"] >= 3), ("open", lambda r: r["in_reach"] >= 2)]:
        R = [r for r in rows if keep(r)]
        if not R:
            continue
        o = dict(decisions=len(R))
        for a in arms:
            o[a] = dict(holds=float(np.mean([r["arms"][a]["holds"] for r in R])),
                        lift_pts=100 * float(np.mean([r["arms"][a]["lift"] for r in R])))
        for a, b in [("pi", "topk_point"), ("pi", "topk_own"), ("ei", "topk_point"), ("pi", "hb_pi"),
                     ("ei", "pi")]:
            byfit = {n: [r for r in R if r["fit"] == n] for n in names}
            byfit = {n: v for n, v in byfit.items() if v}
            d = lambda F: np.mean([x["arms"][a]["holds"] - x["arms"][b]["holds"] for n in F for x in byfit[n]])
            boots = [d(rng.choice(list(byfit), len(byfit))) for _ in range(2000)]     # cluster bootstrap over surveys
            o[f"{a}-{b}"] = [100 * d(list(byfit)), *(100 * np.percentile(boots, [2.5, 97.5]))]
        out[sub] = o
    return out


def main():
    rng = np.random.default_rng(0)
    full = json.loads((t44.DS / "truth.json").read_text())  # noqa: F841  (same truth in every subsample)
    sim0 = t44.load()
    shelf = sim0.design.meta["shelf"]
    t44.PRODUCTS = shelf
    t44.SKUS = [(p["brand"], p["flavor"], p["pack"]) for p in shelf]
    t44.NAMES = [f"{b} {f} {k.split()[0]}" for b, f, k in t44.SKUS]
    fits = {}
    for fdir in sorted((HERE / "fits").iterdir()):
        if (fdir / "result.json").exists():
            fits[fdir.name] = one_fit(fdir, rng)
            print(fdir.name, "posterior SD of conversion", round(fits[fdir.name]["post_sd"], 4), flush=True)
    s = summary(fits)
    (HERE / "out" / "step1.json").write_text(json.dumps(dict(summary=s, fits=fits), indent=1))
    for sub, o in s.items():
        print(sub, o["decisions"], {a: (round(v["holds"], 3), round(v["lift_pts"], 2)) for a, v in o.items()
                                    if isinstance(v, dict)})
        print("   ", {k: [round(x, 1) for x in v] for k, v in o.items() if isinstance(v, list)})


if __name__ == "__main__":
    main()
