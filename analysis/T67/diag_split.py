"""T67 diagnostic: which half of the analytic score F'/F carries the bias on the failing lumpy case?

At the GHK reference estimate, the score is rebuilt with the numerator (Plackett sub-probabilities) and the
denominator (P) each taken from the engine or from GHK (M = 16,384), and the one-step distance of each variant's
root from the reference is reported in SE units. Also: the engine at its default order 2 (not smooth).

    python diag_split.py [blocks] [corr]      # default the failing case: "3,3" "0.7,0.0,0.0"
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/projects/boaz/modal")
import orthant  # noqa: E402
import t67  # noqa: E402

M_SUB = 16384


def ghk_cdf(u, S, M=M_SUB, seed=3):
    """Orthant probability by GHK (torch, randomized QMC), no gradient."""
    n, d = u.shape
    if d == 0:
        return np.ones(n)
    out = np.empty(n)
    base = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(M, dtype=torch.float64)
    shift = torch.rand((n, d), generator=torch.Generator().manual_seed(seed + 1), dtype=torch.float64)
    U, C_all = torch.as_tensor(u), torch.linalg.cholesky(torch.as_tensor(S))
    for a in range(0, n, 100):
        r = slice(a, min(a + 100, n))
        C, uu = C_all[r], U[r]
        w = torch.remainder(base[None] + shift[r][:, None, :], 1.0)
        z, lp = [], torch.zeros(w.shape[:2], dtype=torch.float64)
        for i in range(d):
            mu = sum(z[k] * C[:, i, k, None] for k in range(i)) if i else 0.0
            pi = torch.special.ndtr((uu[:, i, None] - mu) / C[:, i, i, None]).clamp_min(1e-300)
            lp = lp + torch.log(pi)
            if i < d - 1:
                z.append(torch.special.ndtri((w[:, :, i] * pi).clamp(1e-300, 1 - 1e-16)))
        out[r] = (torch.logsumexp(lp, 1) - math.log(M)).exp().numpy()
    return out


def eng_with(**kw):
    def f(u, S):
        if u.shape[1] == 0:
            return np.ones(len(u))
        if u.shape[1] == 1:
            from scipy.special import ndtr
            return ndtr(u[:, 0] / np.sqrt(S[:, 0, 0]))
        return orthant.cdf(u, S, **kw)
    return f


def path_den(up, cov, q=2):
    """P by the path integral from the equicorrelated matrix (boaz/modal prototypes/fast_order1/p_lumpy.py)."""
    sys.path.insert(0, "/home/ubuntu/projects/boaz/modal/prototypes/fast_order1")
    from p_lumpy import p_path
    return p_path(*orthant.to_correlation(up, cov), q)


def cheap_den(kw, q=2, gh0=27):
    """Cheaper path F (boaz/modal prototypes/fast_order1/p_cheap.py)."""
    sys.path.insert(0, "/home/ubuntu/projects/boaz/modal/prototypes/fast_order1")
    from p_cheap import p_cheap
    return lambda up, cov: p_cheap(*orthant.to_correlation(up, cov), q, kw, gh0)


def score(m, th, X, Mr, num_fn, den_fn):
    t67._eng = num_fn                                   # sub-probabilities in orthant_grad
    up, cov = m.problems(th, X, Mr)
    _, g, G = t67.orthant_grad((up, cov))
    p = den_fn(up, cov)
    out = np.empty((len(up), m.p))
    out[:, :t67.P] = -np.einsum("nk,nkj,njp->np", g, Mr, X)
    A = np.einsum("nkj,nkl,nlm->njm", Mr, G, Mr)[:, 1:, 1:]
    out[:, t67.P:] = np.einsum("nij,kij->nk", A, m.dS(th))
    return out / p[:, None]


def main():
    blocks = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "3,3").split(",")]
    corr = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0.7,0.0,0.0").split(",")]
    J, N = sum(blocks) + 1, 1000
    torch.set_num_threads(2)
    m = t67.Model(J, blocks)
    X, y, th_true = t67.simulate(m, N, None, 1, corr)
    Mr = m.Mrows(y)
    th0 = th_true + 0.1 * np.random.default_rng(101).standard_normal(m.p)
    th_g = t67.GHK(m, X, Mr, 1024).lbfgs(th0)[0]
    g_ref = t67.GHK(m, X, Mr, 4096, seed=11)
    th_r = g_ref.lbfgs(th_g)[0]
    Gr = g_ref.scores(th_r)
    se = np.sqrt(np.diag(np.linalg.inv(Gr.T @ Gr)))
    names = ["b1", "b2", "b3"] + [f"within{k + 1}" for k in range(len(blocks))] + ["cross"]
    print(f"J={J} blocks={blocks} corr={corr}; reference {np.round(th_r, 3).tolist()}")

    smooth, order2 = eng_with(order=2, dup_corr=0.0, smooth=True), eng_with(order=2, dup_corr=0.0)
    variants = {
        "engine / engine (as in T67)": (smooth, smooth),
        "engine num / GHK den": (smooth, ghk_cdf),
        "GHK num / engine den": (ghk_cdf, smooth),
        "GHK / GHK (control)": (ghk_cdf, ghk_cdf),
        "engine order 2, not smooth": (order2, order2),
        "engine num / path P den": (smooth, path_den),
        "engine num / cheap path 390": (smooth, cheap_den(dict(order=1, dup_corr=0.0))),
        "engine num / cheap path 230": (smooth, cheap_den(dict(order=1, dup_corr=0.0, gh_nodes=13,
                                                                 gh_nodes_corr=9), gh0=13)),
    }
    if len(sys.argv) > 3 and sys.argv[3] == "cheap":
        variants = {k: v for k, v in variants.items() if "path" in k or "as in T67" in k or "control" in k}
    res = {}
    for nm, (fn_n, fn_d) in variants.items():
        Gs = score(m, th_r, X, Mr, fn_n, fn_d)
        z = np.linalg.solve(Gs.T @ Gs, Gs.sum(0)) / se
        res[nm] = z.round(4).tolist()
        print(f"{nm:28s} one-step (SE): max {np.abs(z).max():.3f} | " +
              " ".join(f"{n} {v:+.3f}" for n, v in zip(names, z)), flush=True)
    f = Path(__file__).parent / "out" / f"diag_split_b{'-'.join(map(str, blocks))}_c{'_'.join(map(str, corr))}.json"
    f.write_text(json.dumps(dict(blocks=blocks, corr=corr, names=names, onestep_se=res), indent=1))


if __name__ == "__main__":
    main()
