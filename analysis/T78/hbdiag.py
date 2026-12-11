"""T78 HB diagnostics (2026-12-09): the product's HB-MNL sampler (conjoint cbc/hb.py, copied here with recording
added, settings unchanged: 20,000 iterations, burn-in 10,000, keep every 10th, float32 on H100, inverse Wishart df
P + 5, identity scale) on the main run's blind Mamdani data, split 1, at 500 / 2,000 / 5,000 ballots. Records D at
every 10th iteration (burn-in included), the log-likelihood, rho, and each voter's acceptance rate after burn-in.
Coding: Mamdani is the reference level (utility 0), so D[k, k] = Var(u_k - u_Mamdani). One H100 per size, timeout
300 s: at most 3 x 300 s x $4.60/h = $1.15.

    cd analysis/T78 && MODAL_PROFILE=markshipman4273 PYTHONPATH=~/projects/conjoint/src modal run hbdiag.py
"""
from __future__ import annotations

import io
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).parent
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3", "scikit-learn==1.7.0")
         .add_local_python_source("conjoint")
         .add_local_file(HERE / "plaus.py", "/root/plaus.py")
         .add_local_file(HERE / "data" / "mayor2025.csv.gz", "/root/mayor2025.csv.gz"))
app = modal.App("t78-hbdiag", image=image)


def sampler(X, y, avail, iters=20000, keep=10, seed=0, device="cuda", dtype="float32", bkeep=0):
    """cbc/hb.py fit_hb, unchanged arithmetic, plus recording."""
    import torch
    from conjoint.cbc.hb import wishart

    dt, dev = getattr(torch, dtype), torch.device(device)
    g = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt = torch.as_tensor(X, dtype=dt, device=dev)
    yt = torch.as_tensor(y, dtype=torch.long, device=dev)
    neg = torch.as_tensor(np.where(avail, 0.0, -np.inf), dtype=dt, device=dev)
    n, _, _, P = Xt.shape
    burn = iters // 2

    def loglik(B):
        V = torch.einsum("ntjp,np->ntj", Xt, B) + neg
        return (V.gather(2, yt[..., None])[..., 0] - torch.logsumexp(V, 2)).sum(1)

    nu = P + 5
    Vp = nu * torch.eye(P, dtype=dt, device=dev)
    B = torch.zeros(n, P, dtype=dt, device=dev)
    alpha = torch.zeros(P, dtype=dt, device=dev)
    D = torch.eye(P, dtype=dt, device=dev)
    rho, ll = 0.1, loglik(B)
    Ds, lls, rhos, accs = [], [], [], []
    acc_n = torch.zeros(n, dtype=dt, device=dev)
    Bd = []
    done = 0
    for it in range(iters):
        L = torch.linalg.cholesky(D)
        Di = torch.cholesky_inverse(L)
        prop = B + rho * torch.randn(n, P, dtype=dt, device=dev, generator=g) @ L.T
        llp = loglik(prop)
        dq = lambda x: (((x - alpha) @ Di) * (x - alpha)).sum(1)  # noqa: E731
        acc = torch.log(torch.rand(n, dtype=dt, device=dev, generator=g)) < llp - ll - 0.5 * (dq(prop) - dq(B))
        B = torch.where(acc[:, None], prop, B)
        ll = torch.where(acc, llp, ll)
        a = acc.to(dt).mean().item()
        if it < burn:
            rho *= 1.1 if a > 0.3 else 0.9
        else:
            acc_n += acc.to(dt)
        alpha = B.mean(0) + torch.linalg.cholesky(D / n) @ torch.randn(P, dtype=dt, device=dev, generator=g)
        R = B - alpha
        W = wishart(rng, nu + n, np.linalg.inv((Vp + R.T @ R).cpu().numpy()))
        D = torch.cholesky_inverse(torch.linalg.cholesky(torch.as_tensor(W, dtype=dt, device=dev)))
        if bkeep and it >= burn and it % bkeep == 0:
            Bd.append(B.cpu().numpy().astype(np.float32))
        if it % keep == 0:
            Ds.append(D.cpu().numpy())
            lls.append(ll.sum().item())
            rhos.append(rho)
            accs.append(a)
        done = it + 1
    return dict(D=np.stack(Ds), ll=np.array(lls), rho=np.array(rhos), acc=np.array(accs),
                acc_voter=(acc_n / (iters - burn)).cpu().numpy(), iters_done=done, burn=burn, keep=keep,
                B_draws=np.stack(Bd) if Bd else np.zeros(0))


@app.function(gpu="H100", timeout=300)
def diag(n_train):
    import sys
    import time
    sys.path.insert(0, "/root")
    import plaus
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.design import Attribute, Design

    rng = np.random.default_rng(1)                 # split 1 of the main run
    Bal = plaus.ballots("/root/mayor2025.csv.gz")
    order = rng.permutation(len(Bal))
    train = [Bal[i] for i in order[:n_train]]
    x = plaus.CANDS.index("Zohran Kwame Mamdani")
    des = Design(attributes=[Attribute("candidate", plaus.CANDS)], none=True)
    D = CbcData.from_long(plaus.to_long(train, cut=x), des)
    t0 = time.time()
    out = sampler(D.X, D.y_fit, D.avail)
    out["seconds"] = time.time() - t0
    out["tasks"] = D.task_mask.sum(1)
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    return buf.getvalue()


def transfers(B_draws, X1, x):
    """HB share-of-preference diversion from candidate x (reference coding row of X1), averaged over voters and
    draws: (J' - 1,) in CANDS-without-x order + stop."""
    V = B_draws.astype(np.float64) @ X1.T                       # (S, N, J')
    keep = [j for j in range(X1.shape[0]) if j != x]
    def sh(U):
        e = np.exp(U - U.max(-1, keepdims=True))
        return (e / e.sum(-1, keepdims=True)).mean((0, 1))
    bef, aft = sh(V), sh(V[..., keep])
    return (aft - np.delete(bef, x)) / bef[x]


@app.function(gpu="H100", timeout=600)
def long(cut, n_train=5000, iters=200000):
    """Long chain (T78 review point 1-2): D every 100 iterations, voter draws every 1,000 after burn-in, transfers
    from those draws and from the draws of the first 10,000 post-burn iterations, scored on split 1's test ballots."""
    import sys
    import time
    sys.path.insert(0, "/root")
    import plaus
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.design import Attribute, Design

    rng = np.random.default_rng(1)
    Bal = plaus.ballots("/root/mayor2025.csv.gz")
    order = rng.permutation(len(Bal))
    train = [Bal[i] for i in order[:n_train]]
    test = [Bal[i] for i in order[n_train:n_train + 100000]]
    x = plaus.CANDS.index("Zohran Kwame Mamdani")
    des = Design(attributes=[Attribute("candidate", plaus.CANDS)], none=True)
    D = CbcData.from_long(plaus.to_long(train, cut=x if cut else None), des)
    t0 = time.time()
    out = sampler(D.X, D.y_fit, D.avail, iters=iters, keep=100, bkeep=1000)
    out["seconds"] = time.time() - t0
    out["tasks"] = D.task_mask.sum(1)
    X1 = np.asarray(D.X[0, 0], np.float64)                      # task 1: all 11 candidates + stop
    tr, _ = plaus.truth(test, x)
    div = transfers(out["B_draws"], X1, x)
    div10 = transfers(out["B_draws"][:10], X1, x)
    out.update(truth=tr, div=div, div_first10k=div10,
               err=plaus.score({"hb": div.tolist(), "hb10k": div10.tolist()}, tr))
    out["err"] = np.array([out["err"]["hb"]["cand"], out["err"]["hb"]["mae"], out["err"]["hb10k"]["cand"],
                           out["err"]["hb10k"]["mae"]])
    del out["B_draws"]
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    return buf.getvalue()


@app.local_entrypoint()
def long_main():
    for cut, b in zip((True, False), long.map([True, False])):
        name = "blind" if cut else "holdout"
        (HERE / f"hblong_{name}.npz").write_bytes(b)
        print(name, "saved")


@app.local_entrypoint()
def main():
    for n, b in zip((500, 2000, 5000), diag.map([500, 2000, 5000])):
        (HERE / f"hbdiag_{n}.npz").write_bytes(b)
        print(n, "saved")
