"""T44 Step 0: test next and recommend on the showcase fit (TEST.md). Local, CPU, no refits.

Q1 recommend: slate of k from the 20 showcase SKUs; value = take rate (1 - none share, slate only on the shelf).
Q2 test next: arm = product alone vs none; win = true conversion > control's + delta; the chance a batch holds a
winner over the fit's posterior draws (a count over shared draws).
"""
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/projects/conjoint/src")
from conjoint.cbc import mnp  # noqa: E402
from conjoint.cbc.ranging import _all_ranges  # noqa: E402
from conjoint.cbc.simulator import Simulator  # noqa: E402

FIT = Path("/var/lib/choson/fits/c12dc088b25c")
DS = Path("/var/lib/choson/projects/d592e47ede71/datasets/7c39a24107f1")
OUT = Path(__file__).parent / "out"
KS1, KS2, DELTAS = (3, 4, 5, 6), (3, 4, 5), (0.0, 0.01)


def load():
    with np.load(FIT / "arrays.npz") as z:
        hb = z["hb_draws"]
    truth = json.loads((DS / "truth.json").read_text())
    return Simulator(json.loads((FIT / "result.json").read_text()), hb_draws=hb, truth=truth)


def shoppers(sim, b, L, s2, attrs, R, seed):
    """(U (R, n) utilities of the shelf products, u0 (R,) none) at one parameter set; independent shocks."""
    d = sim.design
    rng = np.random.default_rng(seed)
    beta = b + (rng.standard_normal((R, d.n_params)) @ L.T if L is not None else 0.0)
    X, prof = SHELF_X, SHELF_PROF
    U = beta @ X.T + np.sqrt(s2[-1]) * rng.standard_normal((R, len(X)))
    names = [a.name for a in d.attributes]
    for i, a in enumerate(attrs):
        nl = len(d.attributes[names.index(a)].levels)
        U += (np.sqrt(s2[i]) * rng.standard_normal((R, nl)))[:, prof[:, names.index(a)]]
    u0 = beta[:, -1] + np.sqrt(s2.sum()) * rng.standard_normal(R)
    return U, u0


def model_params(sim, row=0):
    b, L, s2 = mnp.unpack(torch.as_tensor(sim.theta[row:row + 1]), sim.design.n_params, sim.spec)
    return b[0].numpy(), (None if L is None else L[0].numpy()), s2[0].numpy(), sim.spec.shares


def truth_params(sim):
    t = sim.truth
    return t["b"][0].numpy(), np.sqrt(t["Om"][0].numpy()), t["s2"][0].numpy(), t["shares"]


def mask(idx, n=20):
    m = np.zeros(n, bool)
    m[list(idx)] = True
    return m


def take(U, u0, m):
    """(R,) 0/1: the shopper takes something from slate m."""
    return (U[:, m].max(1) > u0).astype(np.float64)


def ci(x):
    se = x.std(ddof=1) / math.sqrt(len(x))
    return [float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)]


def dup_pairs(idx):
    s = [SKUS[i] for i in idx]
    return dict(brand=sum(a[0] == b[0] for a, b in combinations(s, 2)),
                flavor=sum(a[1] == b[1] for a, b in combinations(s, 2)))


def q1(sim):
    n = 20
    ones, allc = np.ones(n), np.ones(n, bool)
    Ut_search, u0t_search = shoppers(sim, *truth_params(sim), 20_000, 11)
    Ut, u0t = shoppers(sim, *truth_params(sim), 200_000, 12)                    # scoring shoppers
    Um, u0m = shoppers(sim, *model_params(sim), 20_000, 0)
    best_t = _all_ranges(Ut_search, u0t_search, ones, allc, list(range(n)), [], [], list(KS1), n)
    best_m = _all_ranges(Um, u0m, ones, allc, list(range(n)), [], [], list(KS1), n)
    # HB logit: share of preference on respondent means, every slate (exhaustive)
    hbm = sim.hb.mean(0)
    V, v0 = hbm @ SHELF_X.T, hbm @ NONE_X
    top = np.maximum(V.max(1), v0)
    E, e0 = np.exp(V - top[:, None]), np.exp(v0 - top)
    alone_m = (Um > u0m[:, None]).mean(0)
    alone_h = (E / (E + e0[:, None])).mean(0)
    res = []
    for k in KS1:
        hb_best, hb_val = None, -1
        for c in combinations(range(n), k):
            s = E[:, c].sum(1)
            v = (s / (s + e0)).mean()
            if v > hb_val:
                hb_best, hb_val = c, v
        arms = dict(
            truth_best=np.flatnonzero(best_t[k][0][1]).tolist(),
            chosun_set=np.flatnonzero(best_m[k][0][1]).tolist(),
            chosun_topk=np.argsort(-alone_m)[:k].tolist(),
            hb_set=list(hb_best),
            hb_topk=np.argsort(-alone_h)[:k].tolist())
        ind = {a: take(Ut, u0t, mask(ix)) for a, ix in arms.items()}
        row = dict(k=k, arms={a: dict(products=[NAMES[i] for i in ix], true_take=ci(ind[a]), dup=dup_pairs(ix),
                                      regret=ci(ind["truth_best"] - ind[a]))
                              for a, ix in arms.items()},
                   set_vs_topk_chosun=ci(ind["chosun_set"] - ind["chosun_topk"]),
                   set_vs_topk_hb=ci(ind["hb_set"] - ind["hb_topk"]),
                   chosun_vs_hb_set=ci(ind["chosun_set"] - ind["hb_set"]))
        res.append(row)
        print(f"Q1 k={k}: take truth-best {row['arms']['truth_best']['true_take'][0]:.4f} | "
              + " | ".join(f"{a} {row['arms'][a]['true_take'][0]:.4f} dup{row['arms'][a]['dup']}" for a in arms
                           if a != "truth_best"), flush=True)
    return res


def conversions(sim):
    """(model (201, 20), hb (S + 1, 20), truth (20,)) stand-alone conversion = 1 - none share, product alone."""
    m, h, t = [], [], []
    for p in PRODUCTS:
        X, prof = sim.code([p])
        m.append(sim.model_shares(X, prof)[:, 0])
        hs = sim.hb_shares(X)[:, 0]
        h.append(np.concatenate([[hs.mean()], hs]))
        t.append(float(sim.truth_shares(X, prof)[0, 0]))
    return np.array(m).T, np.array(h).T, np.array(t)


def q2(sim):
    pm, ph, pt = conversions(sim)
    order = np.argsort(pm[0])
    controls = order[[6, 8, 10, 12, 14]].tolist()                                # ~30th-70th percentile
    diag = dict(point=pm[0].tolist(), post_sd=pm[1:].std(0).tolist(), truth=pt.tolist(),
                hb_point=ph[0].tolist(), hb_sd=ph[1:].std(0).tolist())
    C = np.corrcoef(pm[1:].T)
    same_b = [C[i, j] for i, j in combinations(range(20), 2) if SKUS[i][0] == SKUS[j][0]]
    same_f = [C[i, j] for i, j in combinations(range(20), 2) if SKUS[i][1] == SKUS[j][1]]
    other = [C[i, j] for i, j in combinations(range(20), 2) if SKUS[i][0] != SKUS[j][0] and SKUS[i][1] != SKUS[j][1]]
    diag["post_corr"] = dict(same_brand=float(np.median(same_b)), same_flavor=float(np.median(same_f)),
                             neither=float(np.median(other)))
    print(f"Q2 conversions: point {pm[0].min():.3f}-{pm[0].max():.3f}, posterior SD "
          f"{pm[1:].std(0).min():.4f}-{pm[1:].std(0).max():.4f}; corr {diag['post_corr']}", flush=True)
    decisions = []
    for c in controls:
        cand = [j for j in range(20) if j != c]
        for dl in DELTAS:
            win_m = pm[1:, cand] > pm[1:, [c]] + dl                              # (draws, 19)
            win_h = ph[1:, cand] > ph[1:, [c]] + dl
            own_m, own_h = win_m.mean(0), win_h.mean(0)
            true_win = pt[cand] > pt[c] + dl
            inreach = int(((own_m > .05) & (own_m < .95)).sum())
            for k in KS2:
                def joint(W):
                    best, bv = None, -1
                    for s in combinations(range(len(cand)), k):
                        v = W[:, s].any(1).mean()
                        if v > bv:
                            best, bv = s, v
                    return list(best), float(bv)
                jm, jmv = joint(win_m)
                jh, jhv = joint(win_h)
                arms = dict(chosun_joint=jm, chosun_topk_own=np.argsort(-own_m, kind="stable")[:k].tolist(),
                            chosun_topk_point=np.argsort(-pm[0, cand])[:k].tolist(),
                            hb_joint=jh, hb_topk_point=np.argsort(-ph[0, cand])[:k].tolist())
                row = dict(control=NAMES[c], delta=dl, k=k, in_reach=inreach, n_true_winners=int(true_win.sum()),
                           chance_joint=dict(chosun=jmv, hb=jhv), arms={})
                for a, s in arms.items():
                    row["arms"][a] = dict(products=[NAMES[cand[i]] for i in s],
                                          p_any_model=float(win_m[:, s].any(1).mean()),
                                          holds_true_winner=bool(true_win[s].any()),
                                          best_true_lift=float(pt[[cand[i] for i in s]].max() - pt[c]),
                                          dup=dup_pairs([cand[i] for i in s]))
                decisions.append(row)
            print(f"Q2 control {NAMES[c]} d={dl}: in reach {inreach}/19, true winners {int(true_win.sum())}",
                  flush=True)
    return diag, decisions


def main():
    global SKUS, NAMES, PRODUCTS, SHELF_X, SHELF_PROF, NONE_X
    t0 = time.time()
    sim = load()
    shelf = sim.design.meta["shelf"]
    PRODUCTS = shelf
    SKUS = [(p["brand"], p["flavor"], p["pack"]) for p in shelf]
    NAMES = [f"{b} {f} {k.split()[0]}" for b, f, k in SKUS]
    X, prof = sim.code(shelf)
    SHELF_X, SHELF_PROF, NONE_X = X[:-1], prof, X[-1]
    OUT.mkdir(exist_ok=True)
    r1 = q1(sim)
    diag, r2 = q2(sim)
    (OUT / "step0.json").write_text(json.dumps(dict(q1=r1, q2_diag=diag, q2=r2, seconds=time.time() - t0), indent=1))
    print(f"done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
