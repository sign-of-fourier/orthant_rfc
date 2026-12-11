"""T78 step 1, plausibility: the existing CBC pipeline on ballots (each rank a choice from the remaining candidates,
plus "stop" as the none option after a ballot's last rank when it used fewer than 5), then where a dropped candidate's
voters go: model (exploded probit, full voter tastes), HB logit and plain logit, against the truth from held-out
ballots.

    python plaus.py local N            # timing check on N training ballots, one fit, Mamdani dropped
    modal run plaus.py                 # the plausibility run (main, below)

Truth for a dropped candidate X: among test ballots whose first valid choice is X, the share whose next valid choice
is each other candidate, or none (the ballot ends). The models: Simulator.remove on the full slate (diversion of X's
first-choice share), the product's own "What if we drop it?".

Versions per X: "holdout" (train on ballots as they are) and "blind" (every training ballot cut off at X: the ranks
after X, and the stop after it, are removed, so the model never sees where X's voters go).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
CANDS = ["Zohran Kwame Mamdani", "Andrew M. Cuomo", "Brad Lander", "Adrienne E. Adams", "Scott M. Stringer",
         "Zellnor Myrie", "Whitney R. Tilson", "Michael Blake", "Jessica Ramos", "Paperboy Love Prince",
         "Selma K. Bartholomew"]
DROP = ["Zohran Kwame Mamdani", "Andrew M. Cuomo", "Brad Lander", "Adrienne E. Adams"]
SHORT = {c: c.split()[-1] for c in CANDS}


def ballots(path) -> list[list[int]]:
    """Valid rankings as candidate indices: undervotes skipped, an overvote ends the ballot, repeats once, write-ins
    left out (they were eliminated first)."""
    d = pd.read_csv(path, dtype=str)
    idx = {c: i for i, c in enumerate(CANDS)}
    out = []
    for r in d[["r1", "r2", "r3", "r4", "r5"]].to_numpy():
        b = []
        for v in r:
            if v == "undervote" or v == "Write-in":
                continue
            if v == "overvote":
                break
            if v in idx and idx[v] not in b:
                b.append(idx[v])
        if b:
            out.append(b)
    return out


def to_long(B, cut=None) -> pd.DataFrame:
    """Each rank a task: the remaining candidates + none, the ranked one chosen; after the last rank of a ballot with
    fewer than 5 ranks, a task where none (stop) is chosen. cut: a candidate index; ranks after it are removed and
    so is the stop."""
    rows = []
    for n, b in enumerate(B):
        if cut is not None and cut in b:
            b = b[:b.index(cut) + 1]
            stop = False
        else:
            stop = len(b) < 5
        left = list(range(len(CANDS)))
        for t, c in enumerate(b + ([None] if stop else [])):
            for a, j in enumerate(left):
                rows.append((n, t + 1, a + 1, CANDS[j], int(j == c)))
            rows.append((n, t + 1, len(left) + 1, None, int(c is None)))
            if c is not None:
                left.remove(c)
    return pd.DataFrame(rows, columns=["resp", "task", "alt", "candidate", "chosen"])


def truth(B, x):
    """Next valid choice of ballots ranking x first: share per other candidate (CANDS order without x) + none."""
    nxt = [b[1] if len(b) > 1 else None for b in B if b[0] == x]
    others = [j for j in range(len(CANDS)) if j != x]
    n = len(nxt)
    return np.array([sum(v == j for v in nxt) / n for j in others] + [sum(v is None for v in nxt) / n]), n


RFC_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)   # candidate-error sd (utility units), as T76
RFC_R = 8                                         # error replicates per posterior draw and voter


def hb_sim(sim, hb, x, sd, seed, first_choice=False):
    """HB draws simulated as Sawtooth does: randomized first choice (RFC; Huber, Orme and Miller) with candidate error
    sd (each candidate is its own level of the one attribute, so its error is its own; stop has none) and the Gumbel
    product error integrated exactly (T76 rfc_f); or plain first choice (each voter-draw's top option, no error).
    Same errors with and without x (common random numbers). -> (shares before (J'), diversion from x (J' - 1))."""
    products = [{"candidate": c} for c in CANDS]
    X, _ = sim.code(products)
    H = hb.astype(np.float64)                                   # (S, N, P)
    S, N, _ = H.shape
    J = len(CANDS)
    eps = np.random.default_rng(seed).standard_normal((N, RFC_R, J))
    keep = [j for j in range(J + 1) if j != x]
    bef, aft = np.zeros(J + 1), np.zeros(J)
    for a in range(0, S, 5):
        V = H[a:a + 5] @ X.T                                    # (s, N, J + 1), stop last
        if first_choice:
            for U, acc in ((V, bef), (V[..., keep], aft)):
                acc += np.bincount(U.argmax(-1).ravel(), minlength=U.shape[-1]) / (N * S)
            continue
        U = np.repeat(V[:, :, None, :], RFC_R, 2)
        U[..., :J] += sd * eps[None]
        for W, acc in ((U, bef), (U[..., keep], aft)):
            e = np.exp(W - W.max(-1, keepdims=True))
            acc += (e / e.sum(-1, keepdims=True)).sum((0, 1, 2)) / (N * S * RFC_R)
    return bef, (aft - np.delete(bef, x)) / bef[x]


def fit_and_divert(B_train, x, cut, hb_iters, log=print, gpu=False, deadline=None, target=None, truth=None,
                   dtype="float32"):
    from conjoint.cbc import mnp
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.design import Attribute, Design
    from conjoint.cbc.run import run
    from conjoint.cbc.simulator import Simulator

    des = Design(attributes=[Attribute("candidate", CANDS)], none=True)
    D = CbcData.from_long(to_long(B_train, cut=x if cut else None), des)
    spec = (mnp.MnpSpec(taste="full", shares=(), M=256, device="cuda", dtype=dtype, budget_mb=30000) if gpu
            else mnp.MnpSpec(taste="full", shares=(), M=256))
    t0 = time.time()
    res, _, arrays = run(D, spec, hb_iters=hb_iters, holdout_last=False, log=log, deadline=deadline)
    t_fit = time.time() - t0
    sim = Simulator(res, hb_draws=arrays.get("hb_draws"), n_draws=50)
    products = [{"candidate": c} for c in CANDS]
    t0 = time.time()
    out = sim.remove(products, x, models=("model", "hb_logit", "logit"))
    t_sim = time.time() - t0
    div = {m: [d["est"] for d in v["diversion"]] for m, v in out["models"].items()}
    rfc = {}
    hb = arrays.get("hb_draws")
    if hb is not None:
        div["hb_fc"] = hb_sim(sim, hb, x, 0, seed=1, first_choice=True)[1].tolist()
        runs = {sd: hb_sim(sim, hb, x, sd, seed=1) for sd in RFC_GRID}
        # practitioner: sd tuned to a separate sample's first-choice shares (the one full slate it has)
        fit_t = {sd: float(np.mean(np.abs(b - target))) for sd, (b, _) in runs.items()}
        sd_t = min(fit_t, key=fit_t.get)
        div["hb_rfc"] = runs[sd_t][1].tolist()
        # oracle: sd tuned on the truth being scored (a best case no study has)
        fit_o = {sd: float(np.mean(np.abs(d - truth))) for sd, (_, d) in runs.items()}
        sd_o = min(fit_o, key=fit_o.get)
        div["hb_rfc_oracle"] = runs[sd_o][1].tolist()
        rfc = dict(sd_tuned=sd_t, sd_oracle=sd_o, tune_mae=fit_t, oracle_mae=fit_o)
    return div, dict(fit_s=round(t_fit, 1), sim_s=round(t_sim, 1), ll=res["fit"].get("ll"), rfc=rfc, dtype=dtype,
                     timings=res["fit"].get("timings") or res.get("timings"), cut=res["fit"].get("cut_short"),
                     warnings=res["fit"].get("warnings", []))


def score(div, tr):
    """mae / max: over the 10 other candidates + no further choice. cand: among candidates only (both sides
    renormalised without no further choice; the H1 primary metric from the main run on)."""
    out = {}
    for m, d in div.items():
        d = np.array(d)
        dc, tc = d[:-1] / d[:-1].sum(), tr[:-1] / tr[:-1].sum()
        out[m] = dict(mae=float(np.mean(np.abs(d - tr))), max=float(np.max(np.abs(d - tr))),
                      cand=float(np.mean(np.abs(dc - tc))))
    return out


def one(job):
    """One fit: job = {seed, n_train, x, cut, hb_iters}; returns diversions, truth and errors."""
    rng = np.random.default_rng(job["seed"])
    B = ballots(job["path"])
    order = rng.permutation(len(B))
    train = [B[i] for i in order[:job["n_train"]]]
    test = [B[i] for i in order[job["n_train"]:job["n_train"] + job["n_test"]]]
    x = CANDS.index(job["x"])
    tr, n = truth(test, x)
    tune = [B[i] for i in order[job["n_train"] + job["n_test"]:job["n_train"] + job["n_test"] + 5000]]
    target = np.bincount([b[0] for b in tune], minlength=len(CANDS) + 1) / len(tune)
    kw = dict(log=job.get("log") and print or (lambda *a: None), gpu=job.get("gpu", False),
              deadline=job.get("deadline"), target=target, truth=tr)
    try:
        div, info = fit_and_divert(train, x, job["cut"], job["hb_iters"], **kw)
    except Exception as e:                       # float32 Cholesky failure (T78 plausibility): redo in float64
        if "cholesky" not in repr(e).lower() and "positive-definite" not in repr(e).lower():
            raise
        div, info = fit_and_divert(train, x, job["cut"], job["hb_iters"], dtype="float64", **kw)
    return dict(job={k: v for k, v in job.items() if k not in ("path", "log")}, truth=tr.tolist(), n_truth=n, diversion=div,
                errors=score(div, tr), info=info)


if __name__ == "__main__" and sys.argv[1:2] == ["local"]:
    N = int(sys.argv[2])
    job = dict(path=str(HERE / "data" / "mayor2025.csv.gz"), seed=0, n_train=N, n_test=50000, x=DROP[0],
               cut=False, hb_iters=int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
    t0 = time.time()
    r = one(job)
    others = [SHORT[c] for c in CANDS if c != job["x"]] + ["none"]
    print(json.dumps(r["info"]), f"total {time.time() - t0:.0f}s")
    print("dest      truth  " + "  ".join(f"{m:>8s}" for m in r["diversion"]))
    for k, o in enumerate(others):
        print(f"{o:9s} {100 * r['truth'][k]:5.1f}  " + "  ".join(f"{100 * d[k]:8.1f}" for d in r["diversion"].values()))
    print({m: round(100 * e["mae"], 2) for m, e in r["errors"].items()}, "mean abs error, pts")
