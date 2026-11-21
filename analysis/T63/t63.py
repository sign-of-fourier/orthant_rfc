"""T63: very large menus (k = 60-100), PPL vs HB serial cross-effects (TEST.md). Reuses T39's truths and arms.

    cd analysis/T63 && PYTHONPATH=~/projects/conjoint/src:../T39 python t63.py tiny      # local wiring check
    cd analysis/T63 && PYTHONPATH=~/projects/conjoint/src:../T39 modal run t63.py::step0  # timing at k = 100
    cd analysis/T63 && PYTHONPATH=~/projects/conjoint/src:../T39 modal run t63.py::grid   # scoped grid, 88 jobs
    cd analysis/T63 && PYTHONPATH=~/projects/conjoint/src:../T39 python t63.py summary    # out/summary.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import t39

HERE = Path(__file__).resolve().parent

try:
    import modal
    app = modal.App("orthant-rfc-t63")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3",
                          "multivariate-probit==0.2.3")
             .add_local_python_source("conjoint", "t39"))
except ImportError:
    app = None


def turf_greedy(b, k, size=4):
    """Greedy reach set from packed bitsets b (k, W): add the item that raises reach most."""
    chosen, cur = [], np.zeros(b.shape[1], np.uint64)
    for _ in range(size):
        gains = [t39._cnt(cur | b[j]) if j not in chosen else -1 for j in range(k)]
        j = int(np.argmax(gains))
        chosen.append(j)
        cur = cur | b[j]
    return chosen, cur


def decisions(Y, anchor, exhaustive_turf=None):
    """T39's decisions; TURF-4 greedy when k > 60 (exhaustive_turf overrides). Greedy decisions are scored by the
    truth's reach of the chosen set, so 'reach4' holds the chosen set's reach under this sample and 'reach4_set' the set."""
    S, V, k = Y.shape
    ex = (k <= 60) if exhaustive_turf is None else exhaustive_turf
    if ex:
        return t39.decisions(Y, anchor)
    import itertools
    b0, b1, bany = t39._packed(Y[:, 0]), t39._packed(Y[:, 1]), t39._packed(Y.any(1))
    pairs = list(itertools.combinations(range(k), 2))
    marg = t39._cnt(b0) / S
    joint2 = np.array([t39._cnt(b0[i] & b0[j]) for i, j in pairs]) / S
    triples = list(itertools.combinations(range(k), 3))
    joint3 = np.empty(len(triples))
    for n, (i, j, l) in enumerate(triples):
        joint3[n] = t39._cnt(b0[i] & b0[j] & b0[l])
    joint3 /= S
    s4, _ = turf_greedy(b0, k)
    s4p, _ = turf_greedy(bany, k)
    others = [j for j in range(k) if j != anchor]
    addon = np.array([t39._cnt(b0[anchor] & b0[j]) for j in others]) / S / max(marg[anchor], 1e-12)
    retarget = np.array([t39._cnt(b0[anchor] & b1[j]) for j in others]) / S / max(marg[anchor], 1e-12)
    xjoint = np.array([[t39._cnt(b0[i] & b1[j]) for j in range(k)] for i in range(k)]) / S
    return dict(marg=marg, joint2=joint2, joint3=joint3, turf4_set=np.array(s4), turf4p_set=np.array(s4p),
                addon=addon, retarget=retarget, xjoint=xjoint)


def fit_scx_selected(logp, Y, z=1.96, C=100.0):
    """Serial cross-effects as practised: the pooled ridge fit, then cross-price and chain terms kept only where
    |coef / se| > z (se from the inverse curvature), refitted with the dropped terms held at 0."""
    from scipy.optimize import minimize
    from scipy.special import expit
    N, T, k = Y.shape
    full = t39.fit_scx_pooled(logp, Y, C=C)
    order = full["order"]
    feats = t39.scx_design(logp, Y, order)
    Yf = Y.reshape(-1, k).astype(float)
    coefs, kept = [], 0
    for pos, j in enumerate(order):
        X = np.column_stack([np.ones(len(Yf)), feats[pos]])
        w = full["coefs"][pos]
        p = expit(X @ w)
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(np.r_[0.0, np.full(X.shape[1] - 1, 1 / C)])
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 1e-12, None))
        keep = np.abs(w / se) > z
        keep[0] = keep[1 + j] = True                                   # intercept and own price always in
        idx = np.flatnonzero(keep)
        Xk, y = X[:, idx], Yf[:, j]

        def f(v):
            zz = Xk @ v
            pen = 0.5 / C * (v[1:] ** 2).sum()
            g = Xk.T @ (y - expit(zz))
            g[1:] -= v[1:] / C
            return -((y * zz - np.logaddexp(0, zz)).sum() - pen), -g
        v = minimize(f, w[idx], jac=True, method="L-BFGS-B").x
        out = np.zeros_like(w)
        out[idx] = v
        coefs.append(out)
        kept += len(idx) - 2
    return dict(order=order, coefs=coefs, kept_cross=int(kept))


def hb_arm(logp, Y, arm, iters, seed=0):
    t0 = time.time()
    pooled = {"HB-SCX": lambda: t39.fit_scx_pooled(logp, Y), "HB-SCX-sel": lambda: fit_scx_selected(logp, Y),
              "HB-IL": lambda: t39.fit_il(logp, Y)}[arm]()
    t_pool = time.time() - t0
    hb = t39.fit_hb_scx(logp, Y, pooled, iters=iters, seed=seed)
    k = Y.shape[2]
    d = hb["draws"]
    idx = np.linspace(0, len(d) - 1, min(t39.HB_KEEP_RETURN, len(d))).astype(int)
    return dict(order=pooled["order"].tolist(), coefs=[c.tolist() for c in pooled["coefs"]],
                a_draws=d[idx, :, :k].astype(np.float32), accept=hb["accept"], seconds_hb=hb["seconds"],
                seconds_pooled=t_pool, kept_cross=pooled.get("kept_cross"), iters=iters)


def step0_job(arm, kind="H3", k=100, N=1000, iters=2000, S=t39.S_MODEL, V=t39.V_VISITS):
    """One arm on one dataset: fit seconds, then model sampling + decisions seconds. 'truth' times the truth's
    decisions (S_TRUTH draws) instead."""
    t0 = time.time()
    rng = np.random.default_rng(t39.seed_of("t63", arm, kind, k))
    out = dict(arm=arm, kind=kind, k=k, N=N)
    if arm == "truth":
        Yt = t39.truth_sample(kind, k, t39.S_TRUTH, V, rng)
        out["seconds_sample"] = time.time() - t0
        anchor = int(np.argmax(Yt[:, 0].mean(0)))
        t1 = time.time()
        decisions(Yt, anchor)
        out["seconds_decisions"] = time.time() - t1
        return out
    logp, Y = t39.make_data(kind, k, N, 0)
    if arm == "PPL":
        res = t39.fit_ppl(logp, Y)
        out["seconds_fit"] = res["seconds"]
    else:
        res = hb_arm(logp, Y, arm, iters)
        out.update(seconds_fit=res["seconds_hb"] + res["seconds_pooled"], seconds_pooled=res["seconds_pooled"],
                   seconds_hb=res["seconds_hb"], iters=iters, kept_cross=res["kept_cross"], accept=res["accept"])
    t1 = time.time()
    Ym = t39.model_sample("HB-SCX" if arm.startswith("HB") else arm, res, k, S, V, rng)
    out["seconds_sample"] = time.time() - t1
    t2 = time.time()
    decisions(Ym, int(np.argmax(Ym[:, 0].mean(0))))
    out["seconds_decisions"] = time.time() - t2
    out["seconds_total"] = time.time() - t0
    return out



# --- scoped grid (TEST.md "Settings") ---------------------------------------------------------------------------
CELLS = ((100, 1000), (60, 300))
GRID_REPS = {"H3": 5, "H0": 3, "HLC": 3}
GRID_ARMS = ("PPL", "HB-SCX", "HB-SCX-sel", "HB-IL")
T_HOLD = 4
OUT = HERE / "out"


def make_data(kind, k, N, rep, T=t39.T_MENUS + T_HOLD):
    """T39's data generators with T_HOLD extra menus per person (the last T_HOLD are holdout)."""
    rng = np.random.default_rng(t39.seed_of("t63", kind, k, N, rep))
    if kind != "HLC":
        return t39.simulate(t39.truth(kind, k), N, T=T, seed=int(rng.integers(2 ** 31)))
    tr = t39.hlc_truth(k)
    logp = rng.choice(t39.LOGP, size=(N, T, k))
    u = rng.normal(0, tr["sd"], (N, k))
    Y = np.zeros((N, T, k), dtype=np.int8)
    U = rng.random((N, T, k))
    for j in tr["order"]:
        z = tr["a"][j] + u[:, None, j] + tr["own"] * logp[..., j] + Y.astype(float) @ tr["G"][j]
        Y[..., j] = U[..., j] < 1 / (1 + np.exp(-z))
    return logp, Y


def hb_menu_ll(logp, Y, pooled, draws):
    """Per-menu log-likelihood of a serial-logit HB fit: log of the mean over draws of the menu's likelihood.
    draws (D, N, 2k): intercepts and own prices; cross terms at the pooled values."""
    from scipy.special import logsumexp
    N, T, k = Y.shape
    order, coefs = pooled["order"], pooled["coefs"]
    feats = t39.scx_design(logp, Y, order)
    off = np.zeros((N * T, k))
    for pos, j in enumerate(order):
        w = np.array(coefs[pos], float).copy()
        w[1 + j] = 0.0
        off[:, j] = feats[pos] @ w[1:]
    off = off.reshape(N, T, k)
    out = np.empty((len(draws), N, T))
    for d, B in enumerate(draws.astype(float)):
        z = off + B[:, None, :k] + B[:, None, k:] * logp
        out[d] = (Y * z - np.logaddexp(0, z)).sum(2)
    return logsumexp(out, axis=0) - np.log(len(draws))                     # (N, T)


def ppl_menu_ll(logp, Y, res):
    """Per-menu sum of item marginal log-likelihoods under the PPL fit (population margins; a composite readout)."""
    from scipy.stats import norm
    a, c = np.asarray(res["raw"]["a"]), np.asarray(res["raw"]["c"])
    z = (2 * Y - 1) * (a + c * logp)
    return norm.logcdf(z).sum(2)


def score_greedy(dec, tdec, Yt0):
    """T39's score with TURF-4 chosen greedily: regret is the truth's reach of the model's set vs of the truth's set."""
    out = {}
    for name, key in t39.DECISIONS:
        if name.startswith("turf4"):
            src = t39._packed(Yt0[0] if name == "turf4" else Yt0[1])
            sk = "turf4_set" if name == "turf4" else "turf4p_set"
            reach = lambda s: t39._cnt(src[s[0]] | src[s[1]] | src[s[2]] | src[s[3]])  # noqa: E731
            tv, mv = int(reach(tdec[sk])), int(reach(dec[sk]))        # int: uint64 subtraction wraps
            out[f"{name}_flip"] = bool(set(tdec[sk].tolist()) != set(dec[sk].tolist()))
            out[f"{name}_regret_pct"] = float(100 * max(tv - mv, 0) / tv)   # greedy: a better set is 0 regret
            continue
        v, tv = np.asarray(dec[key]), np.asarray(tdec[key])
        c = int(np.argmax(v))
        out[f"{name}_flip"] = bool(c != int(np.argmax(tv)))
        out[f"{name}_regret_pct"] = float(100 * (tv.max() - tv[c]) / tv.max())
    for key in ("marg", "joint2", "joint3", "xjoint"):
        out[f"{key}_mae_pts"] = float(100 * np.abs(np.asarray(dec[key]) - np.asarray(tdec[key])).mean())
    return out


def grid_job(arm, kind, k, N, rep, iters=t39.HB_ITERS, S=t39.S_MODEL, S_truth=None):
    """One arm on one dataset: fit on the first 10 menus, score decisions against the truth, menu log-likelihood
    in-sample vs holdout."""
    t0 = time.time()
    S_truth = t39.S_TRUTH if S_truth is None else S_truth
    T = t39.T_MENUS
    logp_all, Y_all = make_data(kind, k, N, rep)
    logp, Y = logp_all[:, :T], Y_all[:, :T]
    out = dict(arm=arm, kind=kind, k=k, N=N, rep=rep)
    if arm == "PPL":
        res = t39.fit_ppl(logp, Y)
        ll = ppl_menu_ll(logp_all, Y_all, res)
        out["seconds_fit"] = res["seconds"]
    else:
        t1 = time.time()
        pooled = {"HB-SCX": lambda: t39.fit_scx_pooled(logp, Y), "HB-SCX-sel": lambda: fit_scx_selected(logp, Y),
                  "HB-IL": lambda: t39.fit_il(logp, Y)}[arm]()
        hb = t39.fit_hb_scx(logp, Y, pooled, iters=iters)
        d = hb["draws"]
        idx = np.linspace(0, len(d) - 1, min(t39.HB_KEEP_RETURN, len(d))).astype(int)
        ll = hb_menu_ll(logp_all, Y_all, pooled, d[idx])
        res = dict(order=list(pooled["order"]), coefs=[np.asarray(c) for c in pooled["coefs"]],
                   a_draws=d[idx, :, :k].astype(np.float32))
        del d, hb
        out.update(seconds_fit=time.time() - t1, kept_cross=pooled.get("kept_cross"))
    out["ll_in"], out["ll_hold"] = float(ll[:, :T].mean()), float(ll[:, T:].mean())
    rng_t = np.random.default_rng(t39.seed_of("truth", kind, k))
    Yt = t39.truth_sample(kind, k, S_truth, t39.V_VISITS, rng_t)
    anchor = int(np.argmax(Yt[:, 0].mean(0)))
    tdec = decisions(Yt, anchor)
    rng = np.random.default_rng(t39.seed_of("model", kind, k, N, rep))           # common random numbers
    Ym = t39.model_sample("PPL" if arm == "PPL" else "HB-SCX", res, k, S, t39.V_VISITS, rng)
    dec = decisions(Ym, anchor)
    if k <= 60:
        out.update(t39.score(dec, tdec))
    else:
        out.update(score_greedy(dec, tdec, (Yt[:, 0], Yt.any(1))))
    out["seconds_total"] = time.time() - t0
    return out


def grid_jobs():
    return [(arm, kind, k, N, rep) for k, N in CELLS for kind, n in GRID_REPS.items() for rep in range(n)
            for arm in GRID_ARMS]


def summary():
    import pandas as pd
    rows = [json.loads(f.read_text()) for f in sorted((OUT / "scores").glob("*.json"))]
    df = pd.DataFrame([r for r in rows if "error" not in r])
    for c in ("turf4_regret_pct", "turf4_period_regret_pct"):     # first-run uint64 wrap (model's greedy set had
        df.loc[df[c] > 100, c] = 0.0                              # the higher true reach): regret 0, as fixed above
    errs = [r for r in rows if "error" in r]
    decs = [d for d, _ in t39.DECISIONS]
    L = [f"# T63 scoped grid: summary\n", f"jobs scored {len(df)} of {len(grid_jobs())}; failed {len(errs)}"]
    for r in errs:
        L.append(f"- failed: {r['arm']} {r['kind']} k={r['k']} N={r['N']} rep={r['rep']}: {r['error'][:120]}")
    key = ["kind", "k", "N", "rep"]
    long = df.melt(id_vars=key + ["arm"], value_vars=[f"{d}_regret_pct" for d in decs], var_name="dec",
                   value_name="regret")
    long["dec"] = long.dec.str.replace("_regret_pct", "")
    for k, N in CELLS:
        c = long[(long.k == k) & (long.N == N)]
        L.append(f"\n## k = {k}, N = {N}\n")
        L.append("Mean regret % (material flips / decisions)\n")
        L.append("| truth | " + " | ".join(GRID_ARMS) + " |")
        L.append("|---|" + "---|" * len(GRID_ARMS))
        for kind in GRID_REPS:
            cells = []
            for arm in GRID_ARMS:
                x = c[(c.kind == kind) & (c.arm == arm)]
                cells.append(f"{x.regret.mean():.2f} ({int((x.regret > t39.MATERIAL).sum())}/{len(x)})" if len(x) else "-")
            L.append(f"| {kind} | " + " | ".join(cells) + " |")
        h3 = c[c.kind == "H3"].pivot_table(index=key + ["dec"], columns="arm", values="regret").reset_index()
        need = {"PPL", "HB-SCX", "HB-SCX-sel"}
        if need <= set(h3.columns):
            h3 = h3.dropna(subset=list(need))
            best = {d: min(("HB-SCX", "HB-SCX-sel"), key=lambda a: h3[h3.dec == d][a].mean()) for d in decs}
            h3["inc"] = [r[best[r["dec"]]] for _, r in h3.iterrows()]
            h3["diff"] = h3["inc"] - h3["PPL"]                                   # > 0: PPL better
            res = [(d, *t39._paired(h3[h3.dec == d]["diff"].values)) for d in decs]
            adj = t39._holm([r[4] for r in res])
            L.append("\nMain (H3): incumbent - PPL regret, pts (> 0: PPL better)\n")
            L.append("| decision | incumbent | gap | 95% CI | p | Holm p | flips >0.5 PPL / inc | call |")
            L.append("|---|---|---|---|---|---|---|---|")
            for (d, m, lo, hi, p), a in zip(res, adj):
                x = h3[h3.dec == d]
                fp, fi = int((x.PPL > t39.MATERIAL).sum()), int((x.inc > t39.MATERIAL).sum())
                if a < 0.05 and m > 0:
                    call = "MATERIAL WIN" if (m > 0.5 or (fi > 0 and fp <= 0.9 * fi)) else "WIN"
                elif a < 0.05 and m < 0:
                    call = "LOSE"
                elif abs(m) < 0.1:
                    call = "TIE"
                else:
                    call = "inconclusive"
                L.append(f"| {d} | {best[d]} | {m:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.3g} | {a:.3g} | {fp} / {fi} | {call} |")
        cdf = df[(df.k == k) & (df.N == N)].assign(flips=lambda x: x[[f"{d}_flip" for d in decs]].sum(1))
        for kind, other in (("H0", "HB-IL"), ("HLC", "HB-SCX")):        # matched datasets only
            w = cdf[cdf.kind == kind].pivot_table(index="rep", columns="arm", values="flips").dropna(
                subset=["PPL", other])
            L.append(f"{chr(10) if kind == 'H0' else ''}- Guard {kind}: flips PPL {int(w.PPL.sum())} vs {other} "
                     f"{int(w[other].sum())} on {len(w)} matched datasets (limit +24)")
        cc = df[(df.k == k) & (df.N == N)].assign(gap=lambda x: x.ll_in - x.ll_hold)
        L.append("\nIn-sample - holdout log-likelihood per menu (each arm on its own scale: HB arms exact menu "
                 "likelihood, PPL item margins)\n")
        L.append("| truth | " + " | ".join(GRID_ARMS) + " |")
        L.append("|---|" + "---|" * len(GRID_ARMS))
        for kind in GRID_REPS:
            L.append(f"| {kind} | " + " | ".join(f"{cc[(cc.kind == kind) & (cc.arm == a)].gap.mean():+.3f}"
                                               for a in GRID_ARMS) + " |")
        L.append("\n|dP| pts, H3\n")
        L.append("| metric | " + " | ".join(GRID_ARMS) + " |")
        L.append("|---|" + "---|" * len(GRID_ARMS))
        h = df[(df.k == k) & (df.N == N) & (df.kind == "H3")]
        for m in ("joint2_mae_pts", "xjoint_mae_pts"):
            L.append(f"| {m} | " + " | ".join(f"{h[h.arm == a][m].mean():.3f}" for a in GRID_ARMS) + " |")
    text = "\n".join(L)
    (OUT / "summary.md").write_text(text)
    print(text)

if app is not None:
    @app.function(image=image, cpu=4, memory=8192, timeout=3600)
    def step0_remote(arm):
        import torch
        torch.set_num_threads(4)
        return step0_job(arm)

    @app.local_entrypoint()
    def step0():
        """Timing at k = 100, H3, N = 1,000: PPL, the three HB arms (2,000 iterations, x10 for 20,000), the truth's
        decisions. 5 Modal CPU containers x 3,600 s at most."""
        arms = ("PPL", "HB-SCX", "HB-SCX-sel", "HB-IL", "truth")
        calls = [(a, step0_remote.spawn(a)) for a in arms]
        res = []
        for a, c in calls:
            try:
                r = c.get()
            except Exception as e:
                r = dict(arm=a, error=f"{type(e).__name__}: {str(e)[:300]}")
            res.append(r)
            print(json.dumps(r), flush=True)
            (HERE / "out_step0.json").write_text(json.dumps(res, indent=1))


    def _grid_run(job):
        import torch
        torch.set_num_threads(4)
        return grid_job(*job)

    @app.function(image=image, cpu=4, memory=8192, timeout=2400, retries=0)
    def grid_ppl100(job):
        return _grid_run(job)

    @app.function(image=image, cpu=4, memory=8192, timeout=1000, retries=0)
    def grid_hb100(job):
        return _grid_run(job)

    @app.function(image=image, cpu=4, memory=8192, timeout=600, retries=0)
    def grid_60(job):
        return _grid_run(job)

    @app.local_entrypoint()
    def grid():
        """Scoped grid, 88 containers. Timeouts: k = 100 PPL 2,400 s, HB 1,000 s; k = 60 600 s; no retries.
        Maximum 85,800 container-seconds x $0.0000702 = about $6.02."""
        (OUT / "scores").mkdir(parents=True, exist_ok=True)
        calls = []
        for job in grid_jobs():
            arm, kind, k, N, rep = job
            f = OUT / "scores" / f"{kind}_{k}_{N}_{rep}_{arm}.json"
            if f.exists():
                continue
            fn = grid_60 if k == 60 else (grid_ppl100 if arm == "PPL" else grid_hb100)
            calls.append((job, f, fn.spawn(job)))
        print(f"spawned {len(calls)}", flush=True)
        for job, f, c in calls:
            try:
                r = c.get()
            except Exception as e:
                arm, kind, k, N, rep = job
                r = dict(arm=arm, kind=kind, k=k, N=N, rep=rep, error=f"{type(e).__name__}: {str(e)[:300]}")
            f.write_text(json.dumps(r, indent=1))
            print(json.dumps({x: r.get(x) for x in ("arm", "kind", "k", "N", "rep", "seconds_total", "error")}),
                  flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["tiny"]:
    t39.S_TRUTH = 4000
    for arm in ("PPL", "HB-SCX", "HB-SCX-sel", "HB-IL"):
        print(json.dumps(step0_job(arm, k=12, N=60, iters=200, S=2000)), flush=True)
    print(json.dumps(step0_job("truth", k=12)), flush=True)
    print(json.dumps(step0_job("PPL", k=70, N=40, S=2000)), flush=True)   # greedy TURF path

if __name__ == "__main__" and sys.argv[1:] == ["tinygrid"]:
    for arm in GRID_ARMS:
        for kind in ("H3", "HLC"):
            print(json.dumps(grid_job(arm, kind, 12, 60, 0, iters=200, S=2000, S_truth=4000)), flush=True)
    print(json.dumps(grid_job("HB-SCX", "H3", 70, 40, 0, iters=50, S=2000, S_truth=4000)), flush=True)  # greedy path

if __name__ == "__main__" and sys.argv[1:] == ["summary"]:
    summary()
