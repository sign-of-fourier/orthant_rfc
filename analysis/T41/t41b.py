"""T41b: where switching goes, on T41's fits (no new fits). TEST.md "Part B".

    python t41b.py run --runs uneven:0      # one survey per process (memory)
    python t41b.py summary

1. Diversion: remove each of the 60 shelf products from the full shelf; where do its buyers go? Each arm's
   diversion D(j->k) = [share_k(S - j) - share_k(S)] / share_j(S) against the truth's: fractions to the same flavor,
   brand and pack and to none, and the total variation distance 0.5 sum_k |D - D_true|.
2. Brand owner (each of the 6 brands in turn, competitors stay, own profit):
   cut: keep 7 of the brand's 10 shelf products (120 options, exhaustive); regret vs the truth's best.
   launch: the brand's candidate at its base price: incremental own profit and the share of its volume taken from
   the brand's own products (cannibalization), predicted vs true.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import t41

OUT = t41.OUT
KEEP_OWN = 7


def probs(f, cols):
    """(R, len(cols) + 1) choice probabilities on a shelf of columns, none last."""
    if f.kind == "argmax":
        U = np.c_[f.U[:, cols], f.u0]
        P = np.zeros(U.shape, np.float32)
        P[np.arange(len(U)), U.argmax(1)] = 1
        return P
    E = np.c_[f.E[:, cols], f.e0]
    return E / E.sum(1, keepdims=True)


def diversion(f, cols):
    """(n, n + 1): row j = where j's buyers go (columns: the shelf, then none), j -> j = 0."""
    n = len(cols)
    if f.kind == "logit":
        P = probs(f, cols).astype(np.float64)
        W = P[:, :n] / (1 - P[:, :n])
        D = W.T @ P / P[:, :n].sum(0)[:, None]
        D[np.arange(n), np.arange(n)] = 0
        return D
    U = np.c_[f.U[:, cols], f.u0]
    o = np.argsort(-U, 1)[:, :2]
    first, second = o[:, 0], o[:, 1]
    D = np.zeros((n, n + 1))
    m = first < n
    np.add.at(D, (first[m], second[m]), 1.0)
    return D / np.maximum(D.sum(1, keepdims=True), 1)


def own_value(f, own, comp, mg, extra=None):
    """Own profit per shopper for each subset in `own` (list of column lists), competitors `comp` always on."""
    if f.kind == "argmax":
        c = np.maximum(f.U[:, comp].max(1), f.u0)
        out = []
        for cols in own:
            cols = list(cols) + ([extra] if extra is not None else [])
            Uo = f.U[:, cols]
            i = Uo.argmax(1)
            ub = Uo[np.arange(len(Uo)), i]
            out.append(float(np.where(ub > c, mg[cols][i], 0.0).mean()))
        return np.array(out)
    base = f.E[:, comp].sum(1) + f.e0
    out = []
    for cols in own:
        cols = list(cols) + ([extra] if extra is not None else [])
        Eo = f.E[:, cols]
        out.append(float(((Eo * mg[cols]).sum(1) / (Eo.sum(1) + base)).mean()))
    return np.array(out)


def launch_parts(f, own, comp, cand, mg):
    """Incremental own profit and cannibalization fraction of adding cand to own."""
    v0, v1 = own_value(f, [own], comp, mg)[0], own_value(f, [own], comp, mg, extra=cand)[0]
    P0 = probs(f, own + comp)
    P1 = probs(f, own + comp + [cand])
    s0, s1 = P0.mean(0), P1.mean(0)
    no = len(own)
    vol = s1[-2]                                                 # cand is the last product column
    canni = float((s0[:no].sum() - s1[:no].sum()) / vol) if vol > 0 else 0.0
    return dict(gain=v1 - v0, canni=canni, cand_share=float(vol))


def run(truth, rep):
    o = OUT / f"{truth}_r{rep}"
    w = t41.world()
    combos, _, mg = t41.columns()
    n = len(w["shelf"])
    shelf = list(range(n))
    brd, flv, pk = (combos[:n, a] for a in range(3))          # world() combos are (brand, flavor, pack)
    same = {name: (v[:, None] == v[None, :]) for name, v in (("flavor", flv), ("brand", brd), ("pack", pk))}
    T = t41.truth_scorer(truth)
    Dt = diversion(T, shelf)
    brands = {b: [j for j in shelf if brd[j] == b] for b in range(6)}
    tb = {}
    for b, own in brands.items():
        comp = [j for j in shelf if j not in own]
        subs = [list(c) for c in combinations(own, KEEP_OWN)]
        tv = own_value(T, subs, comp, mg)
        cand = n + 5 * b + 2                                     # brand b's candidate at its base price
        tb[b] = dict(subs=subs, values=tv.tolist(), launch=launch_parts(T, own, comp, cand, mg))
    del T
    arms, _ = t41.std_scorers(o)
    arms["choson"], _ = t41.choson_scorer(o)
    res = dict(truth=truth, rep=rep, truth_div={k: float((Dt[:, :n] * same[k]).sum(1).mean()) for k in same} |
               dict(none=float(Dt[:, n].mean())), arms={})
    for name in list(arms):
        f = arms.pop(name)
        D = diversion(f, shelf)
        r = dict(div={k: float((D[:, :n] * same[k]).sum(1).mean()) for k in same} | dict(none=float(D[:, n].mean())),
                 tv=float(0.5 * np.abs(D - Dt).sum(1).mean()), brands={})
        for b, own in brands.items():
            comp = [j for j in shelf if j not in own]
            v = own_value(f, tb[b]["subs"], comp, mg)
            i = int(v.argmax())
            best = max(tb[b]["values"])
            cand = n + 5 * b + 2
            r["brands"][b] = dict(regret=100 * (best - tb[b]["values"][i]) / best,
                                  forecast=100 * (v[i] / tb[b]["values"][i] - 1),
                                  launch=launch_parts(f, own, comp, cand, mg), launch_true=tb[b]["launch"])
        res["arms"][name] = r
        print(f"{truth} r{rep} {name:10s} diversion TV {r['tv']:.3f}  same flavor {r['div']['flavor']:.3f} "
              f"(truth {res['truth_div']['flavor']:.3f})  brand {r['div']['brand']:.3f} "
              f"({res['truth_div']['brand']:.3f})  pack {r['div']['pack']:.3f} ({res['truth_div']['pack']:.3f})  "
              f"cut regret {np.mean([x['regret'] for x in r['brands'].values()]):.2f}", flush=True)
        del f
    (o / "partb.json").write_text(json.dumps(res, indent=1))


def summary():
    out = {}
    for truth in t41.TRUTHS:
        rs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{truth}_r*/partb.json"))]
        if not rs:
            continue
        print(f"\n{truth}: {len(rs)} surveys x 60 removals; brand owner: x 6 brands")
        td = {k: np.mean([r["truth_div"][k] for r in rs]) for k in ("flavor", "brand", "pack", "none")}
        print(f"  truth      diversion to same flavor {td['flavor']:.3f}  brand {td['brand']:.3f}  pack {td['pack']:.3f}"
              f"  none {td['none']:.3f}")
        rows = {}
        for a in ("choson",) + t41.ARMS_STD:
            A = [r["arms"][a] for r in rs]
            dv = {k: np.mean([x["div"][k] for x in A]) for k in td}
            tvd = [x["tv"] for x in A]
            reg = [np.mean([b["regret"] for b in x["brands"].values()]) for x in A]
            fc = [np.mean([abs(b["forecast"]) for b in x["brands"].values()]) for x in A]
            ce = [np.mean([abs(b["launch"]["canni"] - b["launch_true"]["canni"]) for b in x["brands"].values()]) for x in A]
            ge = [np.mean([abs(b["launch"]["gain"] / b["launch_true"]["gain"] - 1) for b in x["brands"].values()])
                  for x in A]
            cb = [np.mean([b["launch"]["canni"] - b["launch_true"]["canni"] for b in x["brands"].values()]) for x in A]
            rows[a] = dict(div=dv, tv=float(np.mean(tvd)), tv_per=tvd, cut_regret=float(np.mean(reg)), cut_per=reg,
                           cut_forecast_abs=float(np.mean(fc)), canni_abs_err=float(np.mean(ce)),
                           canni_bias=float(np.mean(cb)), gain_abs_err=float(np.mean(ge)))
            print(f"  {a:10s} diversion to same flavor {dv['flavor']:.3f}  brand {dv['brand']:.3f}  pack {dv['pack']:.3f}"
                  f"  none {dv['none']:.3f} | misplaced {np.mean(tvd):.3f} | cut regret {np.mean(reg):.2f}, "
                  f"|forecast| {np.mean(fc):.1f}% | launch: cannibalization err {100 * np.mean(ce):.1f} pts "
                  f"(bias {100 * np.mean(cb):+.1f}), |gain error| {100 * np.mean(ge):.0f}%")
        true_canni = np.mean([b["launch_true"]["canni"] for r in rs for b in r["arms"]["choson"]["brands"].values()])
        print(f"  true cannibalization of the launch (share of its volume from the brand's own products): "
              f"{100 * true_canni:.1f}%")
        out[truth] = dict(truth_div=td, rows=rows, true_canni=float(true_canni))
    (OUT / "partb_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "summary"])
    ap.add_argument("--runs", default="uneven:0")
    a = ap.parse_args()
    if a.stage == "run":
        for t, r in t41.parse_runs(a.runs):
            run(t, r)
    else:
        summary()
