"""T78 converged HB reference (review point 4, 2026-12-09): hierarchical logit fitted by NUTS (NumPyro, JAX on one
H100), same data and choice model as the product's HB logit (each rank a logit choice among the remaining candidates
+ stop; reference coding, Mamdani = 0), non-centred:

    beta_n = alpha + diag(tau) L_corr z_n,  z_n ~ N(0, I)
    alpha_k ~ N(0, 5^2),  tau_k ~ HalfNormal(5),  L_corr ~ LKJCholesky(P, eta = 2)

2 chains (vectorised), 1,000 warm-up + 1,000 draws each, max tree depth 10. Diagnostics: divergences, steps per
draw, R-hat and ESS (numpyro.diagnostics) of every tau, of Var(u_Lander - u_Mamdani) = tau_Lander^2 and of
corr(Lander, Cuomo); transfers from Mamdani from 100 thinned draws (share of preference, as the product's HB),
scored on split 1's 100,000 test ballots.

    modal run nuts.py --n 500 --cut 1            # timing probe: timeout 900 s, at most ~$1.15
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).parent
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("jax[cuda12]", "numpyro", "numpy", "scipy", "pandas")
         .add_local_python_source("conjoint")
         .add_local_file(HERE / "plaus.py", "/root/plaus.py")
         .add_local_file(HERE / "data" / "mayor2025.csv.gz", "/root/mayor2025.csv.gz"))
app = modal.App("t78-nuts", image=image)


def transfers(B_draws, X1, x):
    V = B_draws.astype(np.float64) @ X1.T
    keep = [j for j in range(X1.shape[0]) if j != x]

    def sh(U):
        e = np.exp(U - U.max(-1, keepdims=True))
        return (e / e.sum(-1, keepdims=True)).mean((0, 1))
    bef, aft = sh(V), sh(V[..., keep])
    return (aft - np.delete(bef, x)) / bef[x]


def run(n_train, cut, warmup=1000, samples=1000, chains=2, depth=10, x_name="Zohran Kwame Mamdani", seed=1, thin=1):
    import sys
    import time

    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.diagnostics import summary
    from numpyro.infer import MCMC, NUTS

    sys.path.insert(0, "/root")
    import plaus
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.design import Attribute, Design

    rng = np.random.default_rng(seed)                     # the main run's split `seed`
    Bal = plaus.ballots("/root/mayor2025.csv.gz")
    order = rng.permutation(len(Bal))
    train = [Bal[i] for i in order[:n_train]]
    test = [Bal[i] for i in order[n_train:n_train + 100000]]
    x = plaus.CANDS.index(x_name)
    des = Design(attributes=[Attribute("candidate", plaus.CANDS)], none=True)
    D = CbcData.from_long(plaus.to_long(train, cut=x if cut else None), des)
    X = jnp.asarray(D.X, jnp.float32)
    y = jnp.asarray(D.y_fit, jnp.int32)
    neg = jnp.asarray(np.where(D.avail, 0.0, -1e9), jnp.float32)
    N, _, _, P = D.X.shape

    def model():
        alpha = numpyro.sample("alpha", dist.Normal(0.0, 5.0).expand([P]).to_event(1))
        tau = numpyro.sample("tau", dist.HalfNormal(5.0).expand([P]).to_event(1))
        Lc = numpyro.sample("Lc", dist.LKJCholesky(P, concentration=2.0))
        z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([N, P]).to_event(2))
        beta = alpha + z @ (tau[:, None] * Lc).T
        V = jnp.einsum("ntjp,np->ntj", X, beta) + neg
        lp = jnp.take_along_axis(V, y[..., None], 2)[..., 0] - jax.nn.logsumexp(V, 2)
        numpyro.factor("ll", lp.sum())          # padded tasks: forced choice, contributes 0

    t0 = time.time()
    mcmc = MCMC(NUTS(model, max_tree_depth=depth), num_warmup=warmup, num_samples=samples, num_chains=chains,
                chain_method="vectorized", progress_bar=False, thinning=thin)
    mcmc.run(jax.random.PRNGKey(0), extra_fields=("diverging", "num_steps"))
    secs = time.time() - t0
    s = mcmc.get_samples(group_by_chain=True)
    ex = mcmc.get_extra_fields(group_by_chain=True)
    tau, Lc = np.asarray(s["tau"]), np.asarray(s["Lc"])
    iL, iC = 1, 0                                         # columns: Cuomo, Lander, ... (Mamdani is the reference)
    Sig = np.einsum("cskl,csml->cskm", tau[..., :, None] * Lc, tau[..., :, None] * Lc)
    derived = {"var_L_minus_M": Sig[..., iL, iL], "var_C_minus_M": Sig[..., iC, iC],
               "corr_L_C": Sig[..., iL, iC] / np.sqrt(Sig[..., iL, iL] * Sig[..., iC, iC])}
    summ = summary({**{f"tau_{k}": tau[..., k] for k in range(P)}, **derived}, group_by_chain=True)
    diag = {k: dict(mean=float(v["mean"]), r_hat=float(v["r_hat"]), n_eff=float(v["n_eff"])) for k, v in summ.items()}
    # transfers from 100 thinned draws over both chains
    alpha, z = np.asarray(s["alpha"]), np.asarray(s["z"])
    C, S = tau.shape[:2]
    pick = [(c, k) for c in range(C) for k in np.linspace(0, S - 1, 100 // C).astype(int)]
    B = np.stack([alpha[c, k] + z[c, k] @ (tau[c, k][:, None] * Lc[c, k]).T for c, k in pick])
    X1 = np.asarray(D.X[0, 0], np.float64)
    tr, _ = plaus.truth(test, x)
    div = transfers(B, X1, x)
    err = plaus.score({"nuts": div.tolist()}, tr)["nuts"]
    return dict(N=n_train, cut=bool(cut), x=x_name, seed=seed, thin=thin,
                seconds=round(secs, 1), warmup=warmup, samples=samples, chains=chains,
                divergences=int(np.asarray(ex["diverging"]).sum()),
                steps_mean=float(np.asarray(ex["num_steps"]).mean()),
                steps_max=int(np.asarray(ex["num_steps"]).max()), max_steps=2 ** depth - 1,
                diag=diag, truth=tr.tolist(), div=div.tolist(), err=err,
                versions=dict(jax=jax.__version__, numpyro=numpyro.__version__, device=str(jax.devices()[0])))


@app.function(gpu="H100", timeout=900)
def probe(n_train, cut):
    return run(n_train, cut)


@app.local_entrypoint()
def main(n: int = 500, cut: int = 1):
    r = probe.remote(n, cut)
    (HERE / f"nuts_{n}_{'blind' if cut else 'holdout'}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ("diag", "truth", "div")}, indent=1))
    for k, v in r["diag"].items():
        print(f"  {k:14s} mean {v['mean']:8.3f}  r_hat {v['r_hat']:.3f}  n_eff {v['n_eff']:.0f}")


@app.function(gpu="H100", timeout=1800)
def fit_long(args):
    return run(*args)


@app.local_entrypoint()
def batch():
    """2,000 blind, 5,000 blind, 5,000 holdout: timeout 1,800 s each, at most 3 x 1,800 s x $4.60/h = $6.90."""
    jobs = [(2000, 1), (5000, 1), (5000, 0)]
    for (n, cut), r in zip(jobs, fit_long.map(jobs, return_exceptions=True)):
        name = f"nuts_{n}_{'blind' if cut else 'holdout'}"
        if isinstance(r, Exception):
            print(name, "failed:", repr(r)[:200])
            continue
        (HERE / f"{name}.json").write_text(json.dumps(r, indent=1))
        bad = {k: (round(v["r_hat"], 3), round(v["n_eff"])) for k, v in r["diag"].items()
               if v["r_hat"] > 1.01 or v["n_eff"] < 400}
        print(name, r["seconds"], "s, divergences", r["divergences"], "steps", r["steps_mean"],
              "err cand", round(100 * r["err"]["cand"], 2), "| r_hat>1.01 or ess<400:", bad)



@app.function(gpu="H100", timeout=900, max_containers=8)
def fit_grid(job):
    return run(job["n"], 1, warmup=1000, samples=3000, chains=2, x_name=job["x"], seed=job["seed"], thin=3)


@app.local_entrypoint()
def grid():
    """First pass (2026-12-09): blind only, 2,000 and 5,000 ballots, 4 candidates, splits 1-3 = 24 fits, 2 chains x
    (1,000 warm-up + 3,000 draws, every 3rd kept). At most 8 containers; a local `timeout 1200` caps the run:
    at most 8 x 20 min x $4.60/h = $12.30; expected ~$8. Appends to nuts_grid.jsonl as fits finish."""
    drop = ["Zohran Kwame Mamdani", "Andrew M. Cuomo", "Brad Lander", "Adrienne E. Adams"]
    jobs = [dict(n=n, x=x, seed=s) for n in (2000, 5000) for x in drop for s in (1, 2, 3)]
    with open(HERE / "nuts_grid.jsonl", "a") as f:
        for r in fit_grid.map(jobs, return_exceptions=True):
            if isinstance(r, Exception):
                print("failed:", repr(r)[:200], flush=True)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            d = r["diag"]
            print(r["N"], r["x"].split()[-1], r["seed"], r["seconds"], "s div", r["divergences"],
                  "rhat %.3f ess %.0f" % (max(v["r_hat"] for v in d.values()), min(v["n_eff"] for v in d.values())),
                  "cand %.2f" % (100 * r["err"]["cand"]), flush=True)
