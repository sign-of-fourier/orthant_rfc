"""T60: probit best-worst MaxDiff vs HB best-worst logit on near-duplicate items (TEST.md). Modal CPU.

    PYTHONPATH=~/projects/conjoint/src modal run t60.py            # 3 truths x 3 seeds, one container each
    python t60.py summary
    PYTHONPATH=~/projects/conjoint/src python t60.py tiny          # local wiring check (tiny sizes)
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
J, A, T, N, VERSIONS = 16, 4, 12, 500, 100
TWINS = [(0, 1), (2, 3), (4, 5)]
GROUP = np.array([0, 0, 1, 1, 2, 2] + list(range(3, 13)))       # twins share a level; every other item its own
GUMBEL_VAR = np.pi ** 2 / 6
TRUTHS = ("null", "twin", "twin_taste")
SEEDS = (1, 2, 3)
POP = 200_000

try:
    import modal
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("orthant-rfc-t60")
except ImportError:
    app = None


# ---------------------------------------------------------------------------- truth
def truth(kind, seed):
    """Mean utilities, taste Cholesky, twin shock variance. Not the probit's form: Gumbel errors plus a heavy-tailed
    (t, 3 df) shock shared by each twin pair."""
    rng = np.random.default_rng(1000 + seed)
    alpha = rng.normal(-0.3, 1, J)
    for (a, b), m in zip(TWINS, (1.0, 0.6, 0.2)):                  # twins among the popular items, as in real lists
        alpha[a], alpha[b] = m, m + rng.normal(0, 0.2)
    C = np.eye(J)
    if kind == "twin_taste":
        for a, b in TWINS:
            C[a, b] = C[b, a] = 0.6
    return dict(alpha=alpha, L=np.linalg.cholesky(C), shock=0.0 if kind == "null" else GUMBEL_VAR)


def errors(rng, shape, tr):
    e = rng.gumbel(size=shape + (J,))
    if tr["shock"]:
        c = rng.standard_t(3, size=shape + (len(TWINS),)) * np.sqrt(tr["shock"] / 3)    # t3 variance is 3
        for k, (a, b) in enumerate(TWINS):
            e[..., a] += c[..., k]
            e[..., b] += c[..., k]
    return e


def survey(tr, seed, n=N, t=T):
    from conjoint.maxdiff.data import MdData
    from conjoint.maxdiff.design import generate
    rng = np.random.default_rng(seed)
    V = generate(J, A, t, versions=VERSIONS, seed=seed)
    shown = V[np.arange(n) % VERSIONS]                                       # (n, t, A)
    beta = tr["alpha"] + rng.standard_normal((n, J)) @ tr["L"].T
    u = beta[:, None, :] + errors(rng, (n, t), tr)                          # one draw per set: best and worst share it
    us = np.take_along_axis(u, shown, 2)
    best = us.argmax(-1)
    uw = us.copy()
    np.put_along_axis(uw, best[..., None], np.inf, -1)
    worst = uw.argmin(-1)
    return MdData(items=[f"i{j}" for j in range(J)], shown=shown, best=best, worst=worst, resp_ids=np.arange(n))


# ---------------------------------------------------------------------------- readouts
def diversions(choose):
    """choose(offered index array) -> shares (len offered). Per twin item i: share of i over all J, and the share of
    i's choosers that move to its twin when i is removed."""
    full = choose(np.arange(J))
    out = {}
    for a, b in TWINS:
        for i, tw in ((a, b), (b, a)):
            off = np.array([j for j in range(J) if j != i])
            s = choose(off)
            out[i] = dict(share=float(full[i]), to_twin=float((s[list(off).index(tw)] - full[tw]) / full[i]))
    return full, out


def first_choice(U):
    def f(off):
        return np.bincount(U[:, off].argmax(-1), minlength=len(off)) / len(U)
    return f


def truth_readout(tr, seed):
    rng = np.random.default_rng(7000 + seed)
    beta = tr["alpha"] + rng.standard_normal((POP, J)) @ tr["L"].T
    return diversions(first_choice(beta + errors(rng, (POP,), tr)))


def probit_readout(th, spec, seed, pop=POP):
    import torch
    from conjoint.cbc import mnp
    P = J - 1
    b, L, s2 = mnp.unpack(torch.as_tensor(th), P, spec)
    b = np.r_[b.numpy(), 0.0]
    sd = np.r_[np.diag(L.numpy()), 0.0] if L is not None else np.zeros(J)
    s2 = s2.numpy()
    S = s2[-1] * np.eye(J)
    if spec.shares:
        S = S + s2[0] * (GROUP[:, None] == GROUP[None, :])
    rng = np.random.default_rng(8000 + seed)
    U = b + rng.standard_normal((pop, J)) * sd + rng.standard_normal((pop, J)) @ np.linalg.cholesky(S).T
    return diversions(first_choice(U)), dict(share_group=float(s2[0] / s2.sum()) if spec.shares else 0.0)


def hb_readout(draws):
    """The product's share of preference: each person's logit share among the offered items, averaged over draws."""
    from scipy.special import softmax
    U = np.concatenate([draws, np.zeros(draws.shape[:-1] + (1,))], -1)        # item J-1 is the reference
    return diversions(lambda off: softmax(U[..., off], -1).mean((0, 1)))


# ---------------------------------------------------------------------------- one survey
class ProbitData:
    """MaxDiff best / worst tasks in the shape the CBC probit reads: worst tasks are -X over the set minus the best;
    'group' is an attribute used only for the error shares (twins share a level)."""
    def __init__(self, D):
        self.X, self.y_fit, self.avail = D.design()
        sh = np.concatenate([D.shown, D.shown], 1)
        self.profiles = GROUP[np.where(sh >= 0, sh, 0)][..., None]
        self.design = SimpleNamespace(attributes=[SimpleNamespace(name="group")], none=False)
        self.Z = None


def one(kind, seed, n=N, t=T, hb_iters=20000, M=512, pop=POP):
    import torch
    from conjoint.cbc import mnp
    from conjoint.cbc.hb import fit_hb
    torch.set_num_threads(4)
    tr = truth(kind, seed)
    D = survey(tr, seed, n, t)
    out = dict(truth=kind, seed=seed)
    full, div = truth_readout(tr, seed) if pop == POP else diversions(first_choice(
        tr["alpha"] + np.random.default_rng(0).standard_normal((pop, J)) @ tr["L"].T + errors(np.random.default_rng(1), (pop,), tr)))
    out["truth_shares"], out["truth_div"] = full.tolist(), div
    PD = ProbitData(D)
    for arm, shares in (("probit", ("group",)), ("probit_noshares", ())):
        spec = mnp.MnpSpec(taste="diagonal", shares=shares, M=M, likelihood="task")
        lik = mnp.make_lik(PD, spec)
        t0 = time.time()
        f = mnp.fit(lik, mnp.theta_start(J - 1, spec))
        (fs, dv), extra = probit_readout(f["theta"], spec, seed, pop)
        out[arm] = dict(shares=fs.tolist(), div=dv, seconds=time.time() - t0, converged=f["converged"], **extra)
    X, y, avail = D.design()
    t0 = time.time()
    hb = fit_hb(X, y, iters=hb_iters, seed=seed, avail=avail)
    keep = np.linspace(0, len(hb["draws"]) - 1, 100).round().astype(int)
    fs, dv = hb_readout(np.asarray(hb["draws"][keep], float))
    out["hb"] = dict(shares=fs.tolist(), div=dv, seconds=time.time() - t0)
    return out


if app is not None:
    @app.function(image=image, cpu=4, memory=8192, timeout=1800)
    def run_one(cfg):
        return one(*cfg)

    @app.local_entrypoint()
    def main():
        cfgs = [(k, s) for k in TRUTHS for s in SEEDS]
        res = []
        for c, r in zip(cfgs, run_one.map(cfgs, return_exceptions=True)):
            res.append(dict(truth=c[0], seed=c[1], error=f"{type(r).__name__}: {str(r)[:300]}")
                       if isinstance(r, Exception) else r)
            print(json.dumps({k: v for k, v in res[-1].items() if k in ("truth", "seed", "error")}))
        (HERE / "out.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------- summary
def summary():
    from scipy import stats
    res = [r for r in json.loads((HERE / "out.json").read_text()) if "error" not in r]
    arms = ("probit", "probit_noshares", "hb")
    S = {}
    for kind in TRUTHS:
        rows = [r for r in res if r["truth"] == kind]
        e = {a: [] for a in arms}
        sh = {a: [] for a in arms}
        for r in rows:
            for a in arms:
                e[a] += [abs(r[a]["div"][i]["to_twin"] - r["truth_div"][i]["to_twin"]) * 100 for i in r["truth_div"]]
                sh[a].append(float(np.mean(np.abs(np.array(r[a]["shares"]) - r["truth_shares"]))) * 100)

        def ci(d):
            d = np.asarray(d)
            h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
            return [round(float(d.mean()), 2), round(float(d.mean() - h), 2), round(float(d.mean() + h), 2)]
        S[kind] = dict(
            n_surveys=len(rows),
            truth_to_twin=round(float(np.mean([v["to_twin"] for r in rows for v in r["truth_div"].values()])) * 100, 1),
            est_to_twin={a: round(float(np.mean([v["to_twin"] for r in rows for v in r[a]["div"].values()])) * 100, 1)
                         for a in arms},
            div_abs_err_pts={a: ci(e[a]) for a in arms},
            probit_minus_hb=ci(np.array(e["probit"]) - np.array(e["hb"])),
            probit_minus_noshares=ci(np.array(e["probit"]) - np.array(e["probit_noshares"])),
            share_mae_pts={a: ci(sh[a]) for a in arms},
            share_group=[round(r["probit"]["share_group"], 3) for r in rows],
            seconds={a: round(float(np.mean([r[a]["seconds"] for r in rows])), 0) for a in arms})
    (HERE / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
    elif sys.argv[1:] == ["tiny"]:
        r = one("twin", 1, n=60, t=12, hb_iters=400, M=64, pop=20000)
        print(json.dumps({k: (v if k in ("truth", "seed") else {kk: vv for kk, vv in v.items() if kk != "shares"}
                              if isinstance(v, dict) else None) for k, v in r.items()}, indent=1)[:3000])
