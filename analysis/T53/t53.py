"""T53: latent class probit (C2) vs latent class logit, on a known segmented truth. Modal CPU (the box is shared).

    cd analysis/T53 && MODAL_PROFILE=markshipman4273 PYTHONPATH=~/projects/conjoint/src modal run t53.py
    modal run t53.py --surveys 1 --tiny          # wiring check
    python t53.py summary
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SURVEYS = 20
N, T, J = 300, 10, 4
HB_ITERS, M = 20000, 256
SHARES = ("brand", "flavor", "pack")
S_TRUE = 3
PI = np.array([0.5, 0.3, 0.2])
#          Surge Apex  Nova  Berry Citrus Mango 500ml price none
B = np.array([[1.2, 0.2, -0.8, 0.3, -0.2, 0.1, 0.3, -0.8, 0.0],      # brand-led, price-tolerant
              [0.0, 0.0, 0.0, 1.2, -0.6, 0.6, 0.6, -2.2, 0.3],       # flavour seekers, price-sensitive
              [-0.3, 0.5, 0.2, -0.2, 0.0, -0.3, -0.2, -3.0, -0.5]])  # cheapest wins
SD = 0.3                                                             # spread within a class, every taste
SD_C = 0.8                                                           # condition C (registered 2026-11-13): more spread
SH_SHARED = dict(brand=0.15, flavor=0.40, pack=0.10, product=0.35)   # the tutorial's switching
SH_BY = [dict(brand=0.45, flavor=0.10, pack=0.10, product=0.35),     # condition B: each class its own
         dict(brand=0.05, flavor=0.50, pack=0.10, product=0.35),
         SH_SHARED]
SHELF = [dict(brand="Volt", flavor="Berry", pack="250ml can", price=1.99),
         dict(brand="Volt", flavor="Berry", pack="500ml can", price=2.49),     # near-duplicate of the first
         dict(brand="Surge", flavor="Berry", pack="500ml can", price=2.49),
         dict(brand="Surge", flavor="Original", pack="250ml can", price=1.49),
         dict(brand="Apex", flavor="Citrus", pack="250ml can", price=1.49),
         dict(brand="Nova", flavor="Original", pack="500ml can", price=2.99)]

try:
    import modal

    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3", "scikit-learn==1.7.0")
             .add_local_python_source("conjoint"))
    app = modal.App("choson-t53")
except ImportError:
    app = None


def truths(cond):
    from conjoint.cbc.simulate import Truth
    sh = SH_BY if cond == "B" else [SH_SHARED] * S_TRUE
    sd = SD_C if cond == "C" else SD
    return [Truth(b=list(B[s]), sd=[sd] * B.shape[1], shares=dict(sh[s])) for s in range(S_TRUE)]


def survey(cond, seed):
    from conjoint.cbc import simulate as sm
    from conjoint.cbc.data import CbcData

    rng = np.random.default_rng([53, seed])
    d = sm.tutorial_design()
    cls = rng.choice(S_TRUE, N, p=PI)
    prof = sm.random_tasks(rng, d, N, T, J)
    y = np.zeros((N, T), int)
    for s, t in enumerate(truths(cond)):
        m = cls == s
        if m.any():
            y[m], _ = sm.simulate(rng, d, t, prof[m])
    return CbcData(d, prof, y, np.arange(1, N + 1)), cls


def true_class_shares(d, cond, X, prof, rng, R=400_000):
    from conjoint.cbc import simulate as sm
    out = []
    for t in truths(cond):
        Lc = np.linalg.cholesky(sm.error_cov(d, t, prof))
        beta = np.asarray(t.b) + np.asarray(t.sd) * rng.standard_normal((R, len(t.b)))
        u = beta @ X.T + rng.standard_normal((R, X.shape[0])) @ Lc.T
        out.append(np.bincount(u.argmax(1), minlength=X.shape[0]) / R)
    return np.array(out)                                                 # (S_TRUE, J')


def match(true_cls, mem):
    """Classes of a fit -> true classes (Hungarian on the confusion counts). -> perm: fitted class of true class s."""
    from scipy.optimize import linear_sum_assignment
    S = mem.shape[1]
    C = np.zeros((S_TRUE, S))
    for s in range(S_TRUE):
        C[s] = mem[true_cls == s].sum(0)
    r, c = linear_sum_assignment(-C)
    return c[np.argsort(r)]


def score(cond, seed):
    import time

    import torch
    from scipy.special import logsumexp, softmax
    from sklearn.metrics import adjusted_rand_score
    from conjoint.cbc import latent, lclogit, mnp
    from conjoint.cbc.run import run
    from conjoint.cbc.simulator import Simulator

    torch.set_num_threads(4)
    t0 = time.time()
    D, cls = survey(cond, seed)
    d = D.design
    P = d.n_params
    spec = mnp.MnpSpec(taste="diagonal", shares=SHARES, M=M)
    sw = "shared"
    res, resp, arrays = run(D, spec, hb_iters=HB_ITERS, log=lambda *_: None, classes=dict(S=S_TRUE, switching=sw))
    res = json.loads(json.dumps(res))
    out = dict(cond=cond, seed=seed, converged=res["fit"]["converged"], lc_converged=res["classes"]["fit"]["converged"])
    Df, last, has = D.split_last()
    th1 = np.array(res["params"]["theta"]["est"])
    post = resp[d.names].to_numpy(float)
    lcp = {S_TRUE: dict(res=res["classes"], mem=resp[[f"p(class {s + 1})" for s in range(S_TRUE)]].to_numpy())}
    # BIC over S (condition A), or the by-class switching fit (condition B)
    extra = {"A": [(2, "shared"), (4, "shared")], "B": [(S_TRUE, "by class")], "C": []}[cond]
    fits = {}
    for S, swx in extra:
        f = latent.fit(Df, spec, S, th1, post, switching=swx, log=lambda *_: None)
        fits[(S, swx)] = f
    bic = {1: res["classes"]["fit"]["one_class"]["bic"], S_TRUE: res["classes"]["fit"]["bic"]}
    bic.update({S: f["bic"] for (S, swx), f in fits.items() if swx == "shared"})
    out["bic_probit"] = bic
    # latent class logit, S = 1..4 for BIC, S_TRUE for the comparisons
    Xf, yf, af = Df.X, Df.y_fit, Df.avail
    lcl = {S: lclogit.fit(Xf, yf, af, S, seed=seed) for S in (2, 3, 4)}
    mnl1 = res["baselines"]["logit"]["ll"]
    k = P
    out["bic_logit"] = {1: -2 * mnl1 + k * math.log(N), **{S: lcl[S]["bic"] for S in lcl}}
    # holdout: P(last choice | other tasks)
    rows = np.flatnonzero(has)
    yh = D.y[rows, last[rows]]
    Xh, ah = D.X[rows, last[rows]], D.avail[rows, last[rows]]
    ll = lambda p: float(np.log(np.clip(p[np.arange(len(yh)), yh] / p.sum(1), 1e-12, None)).sum())
    hit = lambda p: float((p.argmax(1) == yh).mean())
    ho = res["fit"]["holdout"]
    h = dict(probit1=dict(ll=ho["model"]["ll"], hit=ho["model"]["hit_rate"]),
             hb=dict(ll=ho["hb_logit"]["ll"], hit=ho["hb_logit"]["hit_rate"]),
             lc_probit=dict(ll=res["classes"]["fit"]["holdout"]["ll"], hit=res["classes"]["fit"]["holdout"]["hit_rate"]))
    pl = lclogit.holdout_probs(Xf[rows], yf[rows], af[rows], Xh, ah, lcl[S_TRUE]["B"], lcl[S_TRUE]["pi"])
    h["lc_logit"] = dict(ll=ll(pl), hit=hit(pl))
    if cond == "B":
        f = fits[(S_TRUE, "by class")]
        pb = latent.holdout_probs(D, spec, f["layout"], f["theta"])[rows]
        h["lc_probit_by_class"] = dict(ll=ll(pb), hit=hit(pb))
    out["holdout"] = h
    # class recovery
    mem_p, mem_l = lcp[S_TRUE]["mem"], lcl[S_TRUE]["membership"]
    perm_p, perm_l = match(cls, mem_p), match(cls, mem_l)
    out["ari"] = dict(lc_probit=float(adjusted_rand_score(cls, mem_p.argmax(1))),
                      lc_logit=float(adjusted_rand_score(cls, mem_l.argmax(1))))
    sizes = res["classes"]["classes"]
    out["size"] = dict(
        lc_probit=dict(err=float(np.abs([sizes[perm_p[s]]["size"]["est"] - PI[s] for s in range(S_TRUE)]).mean()),
                       cover=float(np.mean([sizes[perm_p[s]]["size"]["lo"] <= PI[s] <= sizes[perm_p[s]]["size"]["hi"]
                                            for s in range(S_TRUE)]))),
        lc_logit=dict(err=float(np.abs(lcl[S_TRUE]["pi"][perm_l] - PI).mean())))
    bp = np.array([[sizes[perm_p[s]]["b"][n]["est"] for n in d.names] for s in range(S_TRUE)])
    out["b_mae"] = dict(lc_probit=float(np.abs(bp - B).mean()))       # logit b is on its own scale: not compared
    # class shares and population shares on SHELF
    sim0 = Simulator(res, n_draws=200)
    X, prof = sim0.code(SHELF)
    tr = true_class_shares(d, cond, X, prof, np.random.default_rng([53, seed, 1]))
    pop_true = PI @ tr
    cs = dict(lc_probit=[], lc_logit=[])
    cover = []
    pop_p = 0
    for s in range(S_TRUE):
        sim = Simulator(res, n_draws=200, group=f"class {perm_p[s] + 1}")
        sh = sim.model_shares(X, prof)
        lo, hi = np.percentile(sh[1:], [2.5, 97.5], 0)
        cs["lc_probit"].append(float(np.abs(sh[0] - tr[s]).mean()))
        cover.append(float(((lo <= tr[s]) & (tr[s] <= hi)).mean()))
        cs["lc_logit"].append(float(np.abs(softmax(X @ lcl[S_TRUE]["B"][perm_l[s]]) - tr[s]).mean()))
    for s in range(S_TRUE):
        pop_p = pop_p + sizes[s]["size"]["est"] * Simulator(res, n_draws=1, group=f"class {s + 1}").model_shares(X, prof)[0]
    pop_l = sum(lcl[S_TRUE]["pi"][s] * softmax(X @ lcl[S_TRUE]["B"][s]) for s in range(S_TRUE))
    pop_1 = sim0.model_shares(X, prof)[0]
    hb = arrays["hb_draws"].astype(np.float64)
    pop_hb = softmax(np.einsum("jp,snp->snj", X, hb), -1).mean((0, 1))
    out["class_shares"] = dict(lc_probit=float(np.mean(cs["lc_probit"])), lc_logit=float(np.mean(cs["lc_logit"])),
                               lc_probit_cover=float(np.mean(cover)))
    out["pop_shares"] = {k: float(np.abs(v - pop_true).mean()) for k, v in
                         dict(lc_probit=pop_p, lc_logit=pop_l, probit1=pop_1, hb=pop_hb).items()}
    # duplicate pair: the near-duplicate's share taken from its twin (Volt Berry 250 vs 500), class error on the pair
    if cond == "B":
        f = fits[(S_TRUE, "by class")]
        mem_b = f["membership"]
        perm_b = match(cls, mem_b)
        lay = f["layout"]
        rb = dict(classes=[dict(size=dict(est=float(lay.pi(f["theta"])[s])), respondents=0, label=f"class {s + 1}")
                           for s in range(S_TRUE)], S=S_TRUE, switching="by class",
                  theta=dict(est=f["theta"].tolist(), cov=f["V"].tolist()))
        resb = dict(res, classes=rb)
        e = []
        for s in range(S_TRUE):
            sh = Simulator(resb, n_draws=1, group=f"class {perm_b[s] + 1}").model_shares(X, prof)[0]
            e.append(float(np.abs(sh - tr[s]).mean()))
        out["class_shares"]["lc_probit_by_class"] = float(np.mean(e))
        out["ari"]["lc_probit_by_class"] = float(adjusted_rand_score(cls, mem_b.argmax(1)))
        out["bic_by_class"] = dict(shared=res["classes"]["fit"]["bic"], by_class=f["bic"])
    out["seconds"] = time.time() - t0
    out["lc_seconds"] = res["classes"]["fit"]["seconds"]
    return out


if app is not None:
    @app.function(image=image, cpu=4, memory=8192, timeout=4 * 3600)
    def one(cond, seed, tiny=False, mid=False):
        global N, T, HB_ITERS, M
        if tiny:
            N, T, HB_ITERS, M = 80, 5, 1000, 32
        if mid:                                                           # full size, fewer draws: a sanity check
            HB_ITERS, M = 5000, 64
        return score(cond, seed)

    @app.local_entrypoint()
    def main(surveys: int = SURVEYS, tiny: bool = False, conds: str = "AB", mid: bool = False):
        calls = [one.spawn(c, s + dict(A=0, B=100, C=200)[c] + (900 if mid else 0), tiny, mid)
                 for c in conds for s in range(surveys)]
        out = []
        for c in calls:
            try:
                out.append(c.get())
            except Exception as e:
                print("survey failed:", type(e).__name__, str(e)[:300], flush=True)
        if tiny or mid:
            print(json.dumps(out, indent=1)[:9000])
            return
        tag = "" if conds == "AB" else "_" + conds.lower()
        (HERE / f"out{tag}.json").write_text(json.dumps(out, indent=1))
        summary(out, tag)


def ci(x):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [round(float(x.mean()), 4), round(float(x.mean() - 1.96 * se), 4), round(float(x.mean() + 1.96 * se), 4)]


def summary(out, tag=""):
    res = {}
    for cond in ("A", "B", "C"):
        o = [r for r in out if r["cond"] == cond]
        if not o:
            continue
        x = dict(n=len(o), seconds=round(float(np.mean([r["seconds"] for r in o]))),
                 lc_seconds=round(float(np.mean([r["lc_seconds"] for r in o]))),
                 converged=sum(r["converged"] and r["lc_converged"] for r in o))
        meths = list(o[0]["holdout"])
        x["holdout_ll"] = {m: ci([r["holdout"][m]["ll"] for r in o]) for m in meths}
        x["holdout_hit"] = {m: ci([r["holdout"][m]["hit"] for r in o]) for m in meths}
        x["holdout_ll_diff_vs_lc_logit"] = {m: ci([r["holdout"][m]["ll"] - r["holdout"]["lc_logit"]["ll"] for r in o])
                                            for m in meths if m != "lc_logit"}
        x["ari"] = {m: ci([r["ari"][m] for r in o]) for m in o[0]["ari"]}
        x["ari_diff"] = ci([r["ari"]["lc_probit"] - r["ari"]["lc_logit"] for r in o])
        x["size_err"] = {m: ci([r["size"][m]["err"] for r in o]) for m in ("lc_probit", "lc_logit")}
        x["size_cover"] = ci([r["size"]["lc_probit"]["cover"] for r in o])
        x["b_mae"] = ci([r["b_mae"]["lc_probit"] for r in o])
        x["class_shares"] = {m: ci([r["class_shares"][m] for r in o]) for m in o[0]["class_shares"]}
        x["class_shares_diff"] = ci([r["class_shares"]["lc_probit"] - r["class_shares"]["lc_logit"] for r in o])
        x["pop_shares"] = {m: ci([r["pop_shares"][m] for r in o]) for m in o[0]["pop_shares"]}
        x["pop_shares_diff_vs_lc_logit"] = ci([r["pop_shares"]["lc_probit"] - r["pop_shares"]["lc_logit"] for r in o])
        pick = lambda b: min(b, key=lambda k: b[k])
        x["bic_picks"] = {m: {str(S): sum(int(pick(r[m])) == S for r in o) for S in (1, 2, 3, 4)}
                          for m in ("bic_probit", "bic_logit")}
        if cond == "B":
            x["by_class_vs_shared"] = dict(
                holdout_ll=ci([r["holdout"]["lc_probit_by_class"]["ll"] - r["holdout"]["lc_probit"]["ll"] for r in o]),
                class_shares=ci([r["class_shares"]["lc_probit_by_class"] - r["class_shares"]["lc_probit"] for r in o]),
                bic_prefers_by_class=sum(r["bic_by_class"]["by_class"] < r["bic_by_class"]["shared"] for r in o))
        res[cond] = x
    print(json.dumps(res, indent=1))
    (HERE / f"summary{tag}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "summary":
    summary(json.loads((HERE / "out.json").read_text()))
