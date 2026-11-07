"""T43: a consumer decision tree vs none. TEST.md.

Arms per survey (T41's 60-product world, `uneven` and the `tree` guard):
  choson           the product's fit (no tree; learns brand / flavor / pack switching)
  hb               HB logit, share of preference (no tree)
  nl:<tree>        pooled nested logit fitted to the choices by ML, nests from the tree
  hbnl:<tree>      HB respondent means in a nested-logit simulator with the tree's nests; nest scales and overall scale
                   tuned on the 6 holdout tasks (as RFC is tuned)
Trees: the 6 orders of brand (B), flavor (F), pack (P); "BFP" = brand first, then flavor within brand, then pack.

    python t43.py run --runs uneven:0        # one survey per process (memory)
    python t43.py summary
"""
import argparse
import json
import math
import sys
import time
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch

T41 = Path(__file__).resolve().parent.parent / "T41"
sys.path.insert(0, str(T41))
import t41      # noqa: E402
import t41b     # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
ATTR = "BFP"
NLEV = (6, 6, 2)
TREES = ["".join(p) for p in permutations(ATTR)]
USUAL = "BFP"                                       # the tree a category manager would most likely draw
GRID_LAM = [1.0, 0.8, 0.6, 0.45, 0.3]
GRID_MU = [1.0, 0.75, 0.5, 0.3]                     # as a fraction of lambda
GRID_G = [0.6, 0.8, 1.0, 1.25, 1.6]
torch.set_num_threads(2)


def groups(combos, tree):
    """top-nest and sub-nest ids of products (n, 3) under a tree order."""
    a1, a2 = ATTR.index(tree[0]), ATTR.index(tree[1])
    top = combos[:, a1]
    sub = combos[:, a1] * NLEV[a2] + combos[:, a2]
    return top, sub


def nl_probs(V, v0, combos, tree, lam, mu):
    """Three-level nested logit (top nest, sub-nest, product; none its own nest). V (R, n), v0 (R,) -> (R, n + 1).
    lam: top-nest scale, mu: sub-nest scale (mu <= lam <= 1); lam = mu = 1 is the plain logit."""
    top, sub = groups(combos, tree)
    us, si = np.unique(sub, return_inverse=True)
    ut, ti = np.unique(top, return_inverse=True)
    sub_top = np.zeros(len(us), int)
    sub_top[si] = ti
    c = np.maximum(V.max(1), v0)[:, None]
    a = np.exp((V - c) / mu)                                       # (R, n)
    S = np.zeros((len(V), len(us)))
    np.add.at(S.T, si, a.T)                                        # sub-nest sums
    I = np.log(np.maximum(S, 1e-300))                              # inclusive values (scaled by 1 / mu)
    e = np.exp(mu * I / lam)                                       # (R, M)
    E = np.zeros((len(V), len(ut)))
    np.add.at(E.T, sub_top, e.T)
    Jt = np.log(np.maximum(E, 1e-300))
    top_w = np.exp(lam * Jt)                                       # (R, T)
    w0 = np.exp(v0[:, None] - c)
    den = top_w.sum(1, keepdims=True) + w0
    p_top = top_w / den
    p_sub = e / E[:, sub_top]
    p_prod = a / S[:, si]
    P = p_prod * p_sub[:, si] * p_top[:, sub_top[si]]
    return np.c_[P, (w0 / den)[:, 0]]


class Probs:
    """A probability arm: rows of utilities V (R, C) over all columns, v0 (R,), and a tree (None = plain logit)."""
    kind = "probs"

    def __init__(self, V, v0, combos, tree=None, lam=1.0, mu=1.0):
        self.V, self.v0, self.combos, self.tree, self.lam, self.mu = V, v0, combos, tree, lam, mu

    def probs(self, cols):
        cols = list(cols)
        if self.tree is None or (self.lam == 1 and self.mu == 1):
            U = np.c_[self.V[:, cols], self.v0]
            P = np.exp(U - U.max(1, keepdims=True))
            return P / P.sum(1, keepdims=True)
        return nl_probs(self.V[:, cols], self.v0, self.combos[cols], self.tree, self.lam, self.mu)


def probs(f, cols):
    return f.probs(cols) if f.kind == "probs" else t41b.probs(f, cols)


def diversion(f, cols):
    if f.kind != "probs":
        return t41b.diversion(f, cols)
    n = len(cols)
    s = probs(f, cols).mean(0)
    D = np.zeros((n, n + 1))
    for j in range(n):
        rest = [c for i, c in enumerate(cols) if i != j]
        s2 = probs(f, rest).mean(0)
        g = s2 - np.delete(s, j)
        D[j, [k for k in range(n + 1) if k != j]] = g / s[j]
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
    no = len(own)
    vol = s1[-2]
    return dict(gain=v1 - v0, canni=float((s0[:no].sum() - s1[:no].sum()) / vol) if vol > 0 else 0.0, cand_share=float(vol))


# ---------------------------------------------------------------------------
# pooled nested logit by ML (torch), on the survey's choices
# ---------------------------------------------------------------------------
def survey_arrays(o):
    import pandas as pd
    d = t41.design()
    df = pd.read_csv(o / "responses.csv")
    df = df.sort_values(["resp", "task", "alt"])
    n_alt = df.alt.max()
    T = len(df) // n_alt
    from conjoint.cbc.data import CbcData
    D = CbcData.from_long(df, d)
    X = D.X.reshape(-1, D.X.shape[2], D.X.shape[3])                   # (tasks, J', P)
    y = D.y.reshape(-1)
    bi = {b: i for i, b in enumerate(t41.BRANDS)}
    fi = {f: i for i, f in enumerate(t41.FLAVORS)}
    pi = {p: i for i, p in enumerate(t41.PACKS)}
    prod = df[df.alt < n_alt]
    cmb = np.stack([prod.brand.map(bi), prod.flavor.map(fi), prod.pack.map(pi)], 1).reshape(T, n_alt - 1, 3)
    return X, y, cmb


def fit_nl(o, tree):
    X, y, cmb = survey_arrays(o)
    Tn, J1, P = X.shape
    J = J1 - 1
    top, sub = groups(cmb.reshape(-1, 3), tree)
    G1, G2 = NLEV[ATTR.index(tree[0])], NLEV[ATTR.index(tree[0])] * NLEV[ATTR.index(tree[1])]
    task = np.repeat(np.arange(Tn), J)
    gi_sub = torch.as_tensor(task * G2 + sub)
    gi_top = torch.as_tensor(task * G1 + top)
    sub_top = torch.as_tensor(np.arange(G2) // NLEV[ATTR.index(tree[1])])
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y)
    chosen_prod = yt < J
    b = torch.zeros(P, dtype=torch.float64, requires_grad=True)
    ab = torch.tensor([1.5, 1.5], dtype=torch.float64, requires_grad=True)

    def nll():
        lam = torch.sigmoid(ab[0]) * 0.97 + 0.03
        mu = lam * (torch.sigmoid(ab[1]) * 0.97 + 0.03)
        V = Xt @ b                                                   # (T, J')
        c = V.max(1, keepdim=True).values.detach()
        Vp = (V[:, :J] - c).reshape(-1)
        a = torch.exp(Vp / mu)
        S = torch.zeros(Tn * G2, dtype=torch.float64).index_add_(0, gi_sub, a)
        logS = torch.log(S.clamp_min(1e-300))
        e = torch.exp(mu * logS / lam) * (S > 0)
        E = torch.zeros(Tn * G1, dtype=torch.float64).index_add_(0, torch.as_tensor(np.repeat(np.arange(Tn), G2) * G1) + sub_top.repeat(Tn), e)
        logE = torch.log(E.clamp_min(1e-300))
        topw = torch.exp(lam * logE) * (E > 0)
        den = topw.reshape(Tn, G1).sum(1) + torch.exp(V[:, J] - c[:, 0])
        # chosen probability
        ll = torch.zeros(Tn, dtype=torch.float64)
        k = torch.where(chosen_prod)[0]
        ki = k * J + yt[k]
        gs, gt = gi_sub[ki], gi_top[ki]
        ll_prod = Vp[ki] / mu - logS[gs] + mu * logS[gs] / lam - logE[gt] + lam * logE[gt] - torch.log(den[k])
        ll = ll.index_put((k,), ll_prod)
        kn = torch.where(~chosen_prod)[0]
        ll = ll.index_put((kn,), V[kn, J] - c[kn, 0] - torch.log(den[kn]))
        return -ll.sum()

    opt = torch.optim.LBFGS([b, ab], lr=1, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = nll()
        L.backward()
        return L
    t0 = time.time()
    opt.step(closure)
    lam = float(torch.sigmoid(ab[0]) * 0.97 + 0.03)
    mu = lam * float(torch.sigmoid(ab[1]) * 0.97 + 0.03)
    return dict(b=b.detach().numpy().tolist(), lam=lam, mu=mu, nll=float(nll()), seconds=time.time() - t0)


# ---------------------------------------------------------------------------
# HB + tree simulator, nest scales tuned on the holdout tasks
# ---------------------------------------------------------------------------
def holdout_mae(f_rows, o, tree, lam, mu, g):
    d = t41.design()
    h = np.load(o / "holdout.npz")
    err = []
    for i in range(t41.N_HOLD):
        X = t41.x_products(d, h["combos"][i], h["prices"][i])
        V = f_rows @ X.T / g
        v0 = f_rows[:, -1] / g
        P = nl_probs(V, v0, h["combos"][i], tree, lam, mu) if tree else Probs(V, v0, None).probs(range(V.shape[1]))
        err.append(np.abs(P.mean(0) - h["obs"][i]).mean())
    return float(np.mean(err))


def tune_hbnl(B, o, tree):
    best = None
    for lam in GRID_LAM:
        for mf in GRID_MU:
            for g in GRID_G:
                m = holdout_mae(B, o, tree, lam, lam * mf, g)
                if best is None or m < best[3]:
                    best = (lam, lam * mf, g, m)
    return dict(lam=best[0], mu=best[1], g=best[2], mae=best[3])


# ---------------------------------------------------------------------------
def run(truth, rep):
    o = t41.OUT / f"{truth}_r{rep}"
    od = OUT / f"{truth}_r{rep}"
    od.mkdir(parents=True, exist_ok=True)
    w = t41.world()
    combos, prices, mg = t41.columns()
    d = t41.design()
    Xc = t41.x_products(d, combos, prices)
    n = len(w["shelf"])
    shelf = list(range(n))
    flv, brd, pk = (combos[:n, a] for a in (1, 0, 2))
    same = {"flavor": flv[:, None] == flv[None], "brand": brd[:, None] == brd[None], "pack": pk[:, None] == pk[None]}
    brands = {b: [j for j in shelf if brd[j] == b] for b in range(6)}

    # truth
    T = t41.truth_scorer(truth)
    Dt = t41b.diversion(T, shelf)
    tb = {}
    for b, own in brands.items():
        comp = [j for j in shelf if j not in own]
        subs = [list(c) for c in combinations(own, t41b.KEEP_OWN)]
        tb[b] = dict(subs=subs, values=own_value(T, subs, comp, mg).tolist(),
                     launch=launch_parts(T, own, comp, n + 5 * b + 2, mg))
    del T

    # arms
    arms, meta = {}, {}
    B, _ = t41.hb_rows(o)
    arms["hb"] = lambda: Probs(B @ Xc.T, B[:, -1], combos)
    meta["hb"] = dict(holdout_mae=holdout_mae(B, o, None, 1, 1, 1))
    for tree in TREES:
        fp = od / f"nl_{tree}.json"
        if not fp.exists():
            fp.write_text(json.dumps(fit_nl(o, tree)))
        nl = json.loads(fp.read_text())
        bb = np.array(nl["b"])[None]
        meta[f"nl:{tree}"] = dict(lam=nl["lam"], mu=nl["mu"], nll=nl["nll"], seconds=nl["seconds"],
                                  holdout_mae=holdout_mae(bb, o, tree, nl["lam"], nl["mu"], 1.0))
        arms[f"nl:{tree}"] = (lambda bb=bb, nl=nl, tree=tree:
                              Probs(bb @ Xc.T, bb[:, -1], combos, tree, nl["lam"], nl["mu"]))
        tu = tune_hbnl(B, o, tree)
        meta[f"hbnl:{tree}"] = dict(lam=tu["lam"], mu=tu["mu"], g=tu["g"], holdout_mae=tu["mae"])
        arms[f"hbnl:{tree}"] = (lambda tu=tu, tree=tree:
                                Probs(B @ Xc.T / tu["g"], B[:, -1] / tu["g"], combos, tree, tu["lam"], tu["mu"]))
        print(f"{truth} r{rep} {tree}: nl lam {nl['lam']:.2f} mu {nl['mu']:.2f} ({nl['seconds']:.0f} s), "
              f"hbnl lam {tu['lam']:.2f} mu {tu['mu']:.2f} g {tu['g']}", flush=True)
    arms["choson"] = lambda: t41.choson_scorer(o)[0]

    res = dict(truth=truth, rep=rep, truth_div={k: float((Dt[:, :n] * same[k]).sum(1).mean()) for k in same},
               meta=meta, arms={})
    for name, mk in arms.items():
        t0 = time.time()
        f = mk()
        D = diversion(f, shelf)
        r = dict(div={k: float((D[:, :n] * same[k]).sum(1).mean()) for k in same},
                 tv=float(0.5 * np.abs(D - Dt).sum(1).mean()), brands={})
        for b, own in brands.items():
            comp = [j for j in shelf if j not in own]
            v = own_value(f, tb[b]["subs"], comp, mg)
            i = int(v.argmax())
            best = max(tb[b]["values"])
            r["brands"][b] = dict(regret=100 * (best - tb[b]["values"][i]) / best,
                                  forecast=100 * (v[i] / tb[b]["values"][i] - 1),
                                  launch=launch_parts(f, own, comp, n + 5 * b + 2, mg), launch_true=tb[b]["launch"])
        res["arms"][name] = r
        print(f"{truth} r{rep} {name:10s} TV {r['tv']:.3f} same brand {r['div']['brand']:.3f} "
              f"({res['truth_div']['brand']:.3f}) flavor {r['div']['flavor']:.3f} ({res['truth_div']['flavor']:.3f}) "
              f"[{time.time() - t0:.0f} s]", flush=True)
        del f
    (od / "result.json").write_text(json.dumps(res, indent=1))


def summary():
    out = {}
    for truth in ("uneven", "tree"):
        rs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{truth}_r*/result.json"))]
        if not rs:
            continue
        print(f"\n{truth}: {len(rs)} surveys")
        td = {k: np.mean([r["truth_div"][k] for r in rs]) for k in ("brand", "flavor", "pack")}
        print("  truth      same brand %.3f flavor %.3f pack %.3f" % (td["brand"], td["flavor"], td["pack"]))
        rows = {}
        for a in rs[0]["arms"]:
            A = [r["arms"][a] for r in rs]
            row = dict(
                div={k: float(np.mean([x["div"][k] for x in A])) for k in td},
                tv=float(np.mean([x["tv"] for x in A])),
                canni_err=float(np.mean([abs(b["launch"]["canni"] - b["launch_true"]["canni"]) for x in A for b in x["brands"].values()])),
                canni=float(np.mean([b["launch"]["canni"] for x in A for b in x["brands"].values()])),
                gain_err=float(np.mean([abs(b["launch"]["gain"] / b["launch_true"]["gain"] - 1) for x in A for b in x["brands"].values()])),
                cut_regret=float(np.mean([b["regret"] for x in A for b in x["brands"].values()])),
                cut_fc=float(np.mean([abs(b["forecast"]) for x in A for b in x["brands"].values()])),
                holdout_mae=float(np.mean([r["meta"].get(a, {}).get("holdout_mae", np.nan) for r in rs])),
                lam=[r["meta"].get(a, {}).get("lam") for r in rs], mu=[r["meta"].get(a, {}).get("mu") for r in rs])
            rows[a] = row
            print(f"  {a:10s} brand {row['div']['brand']:.3f} flavor {row['div']['flavor']:.3f} pack {row['div']['pack']:.3f}"
                  f" | misplaced {row['tv']:.3f} | canni {100 * row['canni']:.1f}% (err {100 * row['canni_err']:.1f})"
                  f" gain err {100 * row['gain_err']:.0f}% | cut regret {row['cut_regret']:.2f} fc {row['cut_fc']:.1f}%"
                  f" | holdout MAE {100 * row['holdout_mae']:.2f}")
        true_canni = float(np.mean([b["launch_true"]["canni"] for r in rs for b in r["arms"]["choson"]["brands"].values()]))
        print(f"  true cannibalization {100 * true_canni:.1f}%")
        # which tree a practitioner would pick (best holdout), per survey and per kind
        picks = {}
        for kind in ("nl", "hbnl"):
            picks[kind] = []
            for r in rs:
                cand = {t: r["meta"][f"{kind}:{t}"]["holdout_mae"] for t in TREES}
                bt = min(cand, key=cand.get)
                picks[kind].append(dict(rep=r["rep"], tree=bt, tv=r["arms"][f"{kind}:{bt}"]["tv"]))
            print(f"  {kind} tree picked by holdout per survey: {[p['tree'] for p in picks[kind]]}, "
                  f"its misplaced {np.mean([p['tv'] for p in picks[kind]]):.3f}")
        out[truth] = dict(truth_div=td, rows=rows, true_canni=true_canni, picks=picks)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "summary", "nltest"])
    ap.add_argument("--runs", default="uneven:0")
    a = ap.parse_args()
    if a.stage == "run":
        for t, r in t41.parse_runs(a.runs):
            run(t, r)
    elif a.stage == "nltest":
        o = t41.OUT / "uneven_r0"
        for tree in ("BFP", "FBP"):
            print(tree, {k: (round(v, 3) if isinstance(v, float) else None) for k, v in fit_nl(o, tree).items()})
    else:
        summary()
