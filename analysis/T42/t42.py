"""T42: shelf shares at large J: GHK (the simulator's method) vs the engine vs shared-draw simulation.

Shares under the fitted correlated-error model on T41 survey 0 (production fit d6c2c84cdb4a, point estimate):
P(U_j > U_k for all k), an orthant of dimension J' - 1 (J products + none). Reference: GHK with 4 independently
scrambled Sobol sets of 16,384 (65,536 draws; its own SE reported). Arms: GHK 1,024 (today), engine order 0 / 1 /
2-smooth, shared-draw simulation of 100,000 shoppers. Also a drop (product 0 off): diversion TV vs the reference.

    python t42.py [J ...]
"""
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/projects/conjoint/src")
sys.path.insert(0, "/home/ubuntu/projects/boaz/modal")
from conjoint.cbc import mnp                         # noqa: E402
from conjoint.cbc.simulator import Simulator         # noqa: E402
import orthant                                       # noqa: E402

torch.set_num_threads(2)
FIT = "/var/lib/choson/fits/d6c2c84cdb4a/"
SHELF = "/tmp/claude-1000/-home-ubuntu-projects-conjoint/2d7e9a7e-ee13-49c8-b3fe-c76a634b6384/scratchpad/shelf60.json"
OUT = "/home/ubuntu/projects/orthant_rfc/analysis/T42/out"

S = Simulator(json.load(open(FIT + "result.json")), n_draws=0)
shelf = json.load(open(SHELF))
perm = np.random.default_rng(42).permutation(60)       # subsets mix brands / flavors / packs
shelf = [shelf[i] for i in perm]


def moments(products):
    X, prof = S.code(products)
    Xt = torch.as_tensor(X)
    Sm = torch.as_tensor(mnp.share_mats(S.design, prof[None, None], S.spec.shares)[:, 0, 0])
    mu = (S.b[0] @ Xt.T).numpy()
    C = torch.einsum("a,aij->ij", S.s2[0], Sm)
    if S.Om is not None:
        C = C + Xt @ S.Om[0] @ Xt.T
    return mu, C.numpy()


def diffs(mu, C):
    """per product j: mean and covariance of U_j - U_k (k != j); share_j = P(all > 0)."""
    J1 = len(mu)
    m, V = [], []
    for j in range(J1):
        D = np.zeros((J1 - 1, J1))
        D[:, j] = 1
        D[np.arange(J1 - 1), [k for k in range(J1) if k != j]] = -1
        m.append(D @ mu)
        V.append(D @ C @ D.T)
    return np.array(m), np.array(V)


def ghk(mu, C, M, seed):
    m, V = diffs(mu, C)
    d = m.shape[1]
    w = torch.quasirandom.SobolEngine(max(d - 1, 1), scramble=True, seed=seed).draw(M, dtype=torch.float64)[None]
    out = []
    for a in range(0, len(m), 4):                      # a few products at a time (memory)
        L = torch.linalg.cholesky(torch.as_tensor(V[a:a + 4]))
        lw = mnp.ghk(torch.as_tensor(m[a:a + 4])[:, None, :], L, w.expand(len(L), -1, -1))
        out.append((torch.logsumexp(lw, 1) - math.log(M)).exp().numpy())
    return np.concatenate(out)


def engine(mu, C, order, smooth=False):
    m, V = diffs(mu, C)
    # P(D U > 0) = P(-(D U) <= 0): X = -(D U) ~ N(-m, V), upper 0
    return np.asarray(orthant.cdf(np.zeros_like(m), V, mean=-m, order=order, smooth=smooth))


def simulate(mu, C, R=100_000, seed=7):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(C + 1e-12 * np.eye(len(C)))
    cnt = np.zeros(len(mu))
    for k in range(0, R, 20_000):
        U = mu + rng.standard_normal((min(20_000, R - k), len(mu))) @ L.T
        cnt += np.bincount(U.argmax(1), minlength=len(mu))
    return cnt / R, (L, rng)


def sim_drop(mu, C, R=100_000, seed=7):
    """the same simulated shoppers with product 0 off the shelf (common draws, as the product's drop would be)."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(C + 1e-12 * np.eye(len(C)))
    cnt = np.zeros(len(mu) - 1)
    for k in range(0, R, 20_000):
        U = mu + rng.standard_normal((min(20_000, R - k), len(mu))) @ L.T
        cnt += np.bincount(U[:, 1:].argmax(1), minlength=len(mu) - 1)
    return cnt / R


def norm(p):
    p = np.clip(p, 0, None)
    return p / p.sum()


def run(J):
    res = dict(J=J, d=J)                               # J products + none -> orthant dimension J
    mu, C = moments(shelf[:J])
    mu2, C2 = moments(shelf[1:J])                      # product 0 dropped
    t = time.time()
    refs = np.array([ghk(mu, C, 16384, s) for s in range(4)])
    refs2 = np.array([ghk(mu2, C2, 16384, s) for s in range(4)])
    res["ref_seconds"] = time.time() - t
    ref, ref2 = norm(refs.mean(0)), norm(refs2.mean(0))
    res["ref_raw_sum"] = float(refs.mean(0).sum())
    res["ref_se_max_pts"] = float(100 * (refs.std(0, ddof=1) / 2).max())
    dref = (ref2 - np.delete(ref, 0)) / ref[0]
    ha, hb = norm(refs[:2].mean(0)), norm(refs[2:].mean(0))
    ha2, hb2 = norm(refs2[:2].mean(0)), norm(refs2[2:].mean(0))
    da, db = (ha2 - np.delete(ha, 0)) / ha[0], (hb2 - np.delete(hb, 0)) / hb[0]
    res["ref_drop_tv_noise"] = float(0.5 * 0.5 * np.abs(da - db).sum())   # half-sample TV / 2 ~ full-ref noise
    res["product0_share"] = float(ref[0])
    arms = {"ghk1024": lambda mu, C: ghk(mu, C, 1024, 11),
            "engine_o0": lambda mu, C: engine(mu, C, 0),
            "engine_o1": lambda mu, C: engine(mu, C, 1),
            "engine_fast": lambda mu, C: engine(mu, C, 2, True),
            "sim100k": lambda mu, C: simulate(mu, C)[0]}
    res["arms"] = {}
    for name, f in arms.items():
        t = time.time()
        try:
            raw = f(mu, C)
            sec = time.time() - t
            raw2 = sim_drop(mu, C) if name == "sim100k" else f(mu2, C2)
            p, p2 = norm(raw), norm(raw2)
            dv = (p2 - np.delete(p, 0)) / max(p[0], 1e-12)
            res["arms"][name] = dict(seconds=sec, raw_sum=float(np.sum(raw)), min_raw=float(np.min(raw)),
                                     share_max_err_pts=float(100 * np.abs(p - ref).max()),
                                     share_mean_err_pts=float(100 * np.abs(p - ref).mean()),
                                     share_max_rel_err=float((np.abs(p - ref) / ref).max()),
                                     drop_tv=float(0.5 * np.abs(dv - dref).sum()))
        except Exception as e:                                                   # noqa: BLE001
            res["arms"][name] = dict(error=f"{type(e).__name__}: {e}"[:300])
        print(J, name, res["arms"][name], flush=True)
    print(J, "ref", {k: v for k, v in res.items() if k != "arms"}, flush=True)
    json.dump(res, open(f"{OUT}/J{J}.json", "w"), indent=1)


if __name__ == "__main__":
    for J in map(int, sys.argv[1:] or [10, 20, 40, 60]):
        run(J)
