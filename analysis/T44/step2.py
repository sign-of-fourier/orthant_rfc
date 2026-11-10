"""T44 Step 2: test next in a large space (1,240 configurations) with a market gap shared by brand / flavor / pack.

See TEST.md "Step 2 pre-registration". Stand-alone conversion (product alone vs none) in closed form per parameter
draw: Phi(m / sqrt(v)), m = (x_j - x_none) b, v = x_d' Omega x_d + 2 sum(s2) (product's level + own shocks vs the
none shock, whose variance is sum(s2)).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr, ndtri

sys.path.insert(0, str(Path(__file__).parent))
import t44  # noqa: E402
from conjoint.cbc import mnp  # noqa: E402
from conjoint.cbc.simulator import Simulator  # noqa: E402

HERE = Path(__file__).parent
TAUS, KS, WORLDS, R, HB_GAP = (0.05, 0.10, 0.20), (5, 10), 200, 2000, 20
PRICES = np.round(np.arange(1.49, 2.9901, 0.05), 2)
COST = {"250ml can": 1.00, "500ml can": 1.40}


def load(fdir, truth_path):
    fdir = Path(fdir)
    with np.load(fdir / "arrays.npz") as z:
        hb = z["hb_draws"].astype(np.float64)
    return Simulator(json.loads((fdir / "result.json").read_text()), hb_draws=hb,
                     truth=json.loads(Path(truth_path).read_text()), n_draws=R)


def candidates(sim):
    d = {a.name: a for a in sim.design.attributes}
    out = [dict(brand=b, flavor=f, pack=k, price=float(p)) for b in d["brand"].levels for f in d["flavor"].levels
           for k in d["pack"].levels for p in PRICES]
    return out


def conv_closed(X, Xn, b, Om, s2):
    """X (C, P), Xn (P,) none row; b (D, P), Om (D, P, P) or None, s2 (D, A+1) -> (D, C) conversions."""
    Xd = X - Xn
    m = b @ Xd.T
    v = 2 * s2.sum(1, keepdims=True)
    if Om is not None:
        v = v + np.einsum("cp,dpq,cq->dc", Xd, Om, Xd)
    return ndtr(m / np.sqrt(v))


def model_conv(sim, X, Xn):
    b, L, s2 = mnp.unpack(torch.as_tensor(sim.theta), sim.design.n_params, sim.spec)
    Om = None if L is None else (L @ L.transpose(-1, -2)).numpy()
    return conv_closed(X, Xn, b.numpy(), Om, s2.numpy())                       # (1 + R, C)


def truth_conv(sim, X, Xn):
    t = sim.truth
    return conv_closed(X, Xn, t["b"].numpy(), t["Om"].numpy(), t["s2"].numpy())[0]


def hb_conv(sim, X, Xn):
    out = []
    for h in sim.hb:                                                           # (N, P) per draw
        v, v0 = h @ X.T, h @ Xn
        out.append((1 / (1 + np.exp(v0[:, None] - v))).mean(0))
    return np.array(out)                                                       # (S, C)


def gap_index(cands, sim):
    d = {a.name: [str(l) for l in a.levels] for a in sim.design.attributes}
    off = {"brand": 0, "flavor": len(d["brand"]), "pack": len(d["brand"]) + len(d["flavor"])}
    G = np.zeros((len(cands), off["pack"] + len(d["pack"])))
    for i, c in enumerate(cands):
        for a in ("brand", "flavor", "pack"):
            G[i, off[a] + d[a].index(str(c[a]))] = 1
    return G                                                                   # (C, levels): which shocks apply


def with_gap(conv, G, tau, rng, reps=1):
    """conv (D, C) -> (D * reps, C) with a gap draw per row."""
    z = ndtri(np.clip(np.repeat(conv, reps, 0), 1e-9, 1 - 1e-9))
    g = tau * rng.standard_normal((len(z), G.shape[1])) @ G.T
    return ndtr(z + g)


def greedy(L, k, objective):
    """L (D, C) lifts over the bar per draw. Add the best, then swaps (one pass per slot until no gain)."""
    Lp = np.clip(L, 0, None) if objective == "ei" else (L > 0).astype(np.float64)

    def val(S):
        return Lp[:, S].max(1).mean()
    S, cur = [], np.zeros(len(L))
    for _ in range(k):
        g = np.maximum(cur[:, None], Lp).mean(0)
        g[S] = -1
        j = int(np.argmax(g))
        S.append(j)
        cur = np.maximum(cur, Lp[:, j])
    best = val(S)
    for _ in range(3):
        improved = False
        for i in range(k):
            rest = S[:i] + S[i + 1:]
            base = Lp[:, rest].max(1)
            g = np.maximum(base[:, None], Lp).mean(0)
            g[rest] = -1
            j = int(np.argmax(g))
            if g[j] > best + 1e-12 and j != S[i]:
                S[i], best, improved = j, float(g[j]), True
        if not improved:
            break
    return S


def run_fit(name, sim, rng):
    cands = candidates(sim)
    Xall, _ = sim.code(cands)
    X, Xn = Xall[:-1], Xall[-1]
    margin = np.array([c["price"] - COST[c["pack"]] for c in cands])
    G = gap_index(cands, sim)
    cm, ct, ch = model_conv(sim, X, Xn), truth_conv(sim, X, Xn), hb_conv(sim, X, Xn)
    vm_point, vh_point = margin * cm[0], margin * ch.mean(0)
    # controls: the 3 shelf products at shelf price with the highest fitted profit per shopper
    shelf = sim.design.meta["shelf"]
    key = {(c["brand"], c["flavor"], c["pack"], round(c["price"], 2)): i for i, c in enumerate(cands)}
    shelf_idx = [key[(p["brand"], p["flavor"], p["pack"], round(float(p["price"]), 2))] for p in shelf]
    controls = sorted(shelf_idx, key=lambda i: -vm_point[i])[:3]
    bf = np.array([hash((c["brand"], c["flavor"])) for c in cands])
    rows = []
    for tau in TAUS:
        Vm_gap = margin * with_gap(cm[1:], G, tau, rng)                         # (R, C)
        Vm_nogap = margin * cm[1:]
        Vh_gap = margin * with_gap(ch, G, tau, rng, HB_GAP)                     # (S * 20, C)
        Vt = margin * with_gap(np.tile(ct, (WORLDS, 1)), G, tau, rng)           # (W, C) market truth per world
        for c in controls:
            for k in KS:
                def topk(v):
                    o = np.argsort(-v)
                    return [int(j) for j in o if j != c][:k]

                def topk_div(v):
                    S, seen = [], set()
                    for j in np.argsort(-v):
                        if j != c and bf[j] not in seen:
                            S.append(int(j)); seen.add(bf[j])
                        if len(S) == k:
                            break
                    return S
                Lg = Vm_gap - Vm_gap[:, [c]]
                own = (Lg > 0).mean(0)
                own[c] = -1
                arms = dict(topk_point=topk(vm_point), topk_diverse=topk_div(vm_point),
                            topk_own=topk(own), ei=greedy(Lg, k, "ei"), pi=greedy(Lg, k, "pi"),
                            ei_nogap=greedy(Vm_nogap - Vm_nogap[:, [c]], k, "ei"),
                            hb_topk_point=topk(vh_point), hb_ei=greedy(Vh_gap - Vh_gap[:, [c]], k, "ei"))
                Lt = Vt - Vt[:, [c]]                                            # (W, C) market lift
                best_w = np.delete(Lt, c, 1).max(1)
                r = dict(fit=name, tau=tau, control=c, k=k,
                         worlds_with_winner=float((best_w > 0).mean()), arms={})
                for a, S in arms.items():
                    bl = Lt[:, S].max(1)
                    r["arms"][a] = dict(S=S, holds=(bl > 0).tolist(), lift=bl.tolist(), regret=(best_w - bl).tolist(),
                                        n_brand_flavor=int(len(set(bf[S]))))
                rows.append(r)
    return rows


def summarize(rows):
    rng = np.random.default_rng(7)
    fits = sorted({r["fit"] for r in rows})
    out = {}
    for tau in TAUS:
        for k in KS:
            R_ = [r for r in rows if r["tau"] == tau and r["k"] == k]
            arms = list(R_[0]["arms"])
            o = dict(worlds_with_winner=float(np.mean([r["worlds_with_winner"] for r in R_])))
            for a in arms:
                o[a] = dict(holds=100 * float(np.mean([np.mean(r["arms"][a]["holds"]) for r in R_])),
                            lift_c=100 * float(np.mean([np.mean(r["arms"][a]["lift"]) for r in R_])),
                            regret_c=100 * float(np.mean([np.mean(r["arms"][a]["regret"]) for r in R_])),
                            brand_flavors=float(np.mean([r["arms"][a]["n_brand_flavor"] for r in R_])))
            for a, b in [("ei", "topk_point"), ("ei", "topk_diverse"), ("ei", "hb_ei"), ("ei", "ei_nogap"),
                         ("pi", "topk_point")]:
                per = {f: [np.mean(r["arms"][a]["holds"]) - np.mean(r["arms"][b]["holds"]) for r in R_ if r["fit"] == f]
                       for f in fits}
                perl = {f: [np.mean(r["arms"][a]["lift"]) - np.mean(r["arms"][b]["lift"]) for r in R_ if r["fit"] == f]
                        for f in fits}

                def stat(p, F):
                    return np.mean([x for f in F for x in p[f]])
                bh = [stat(per, rng.choice(fits, len(fits))) for _ in range(2000)]
                bl = [stat(perl, rng.choice(fits, len(fits))) for _ in range(2000)]
                o[f"{a}-{b}"] = dict(holds_pts=[100 * stat(per, fits), *(100 * np.percentile(bh, [2.5, 97.5]))],
                                     lift_c=[100 * stat(perl, fits), *(100 * np.percentile(bl, [2.5, 97.5]))])
            out[f"tau{tau}_k{k}"] = o
    return out


def main():
    rng = np.random.default_rng(0)
    sim0 = t44.load()
    fitdirs = [("full", t44.FIT, t44.DS / "truth.json")] + [
        (d.name, d, HERE / "data" / d.name / "truth.json") for d in sorted((HERE / "fits").iterdir())]
    rows = []
    del sim0
    for name, fdir, tp in fitdirs:
        sim = load(fdir, tp)
        rows += run_fit(name, sim, rng)
        print(name, "done", flush=True)
    s = summarize(rows)
    (HERE / "out" / "step2.json").write_text(json.dumps(dict(summary=s), indent=1))
    for key, o in s.items():
        print(f"\n{key}: worlds with a winner {o['worlds_with_winner']:.2f}")
        for a, v in o.items():
            if isinstance(v, dict) and "holds" in v:
                print(f"  {a:14s} holds {v['holds']:5.1f}%  lift {v['lift_c']:6.2f}c  regret {v['regret_c']:5.2f}c"
                      f"  brand-flavors {v['brand_flavors']:.1f}")
        for a, v in o.items():
            if isinstance(v, dict) and "holds_pts" in v:
                print(f"  {a:22s} holds {v['holds_pts'][0]:+5.1f} [{v['holds_pts'][1]:+.1f}, {v['holds_pts'][2]:+.1f}] pts"
                      f"  lift {v['lift_c'][0]:+.2f} [{v['lift_c'][1]:+.2f}, {v['lift_c'][2]:+.2f}]c")


if __name__ == "__main__":
    main()
