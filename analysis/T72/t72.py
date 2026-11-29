"""T72 (stylized): T71's product-line problem with the uncertainty taken from a conjoint fit.

A brand places d products (SKUs) at points x_i in [0, 1]^2 (attribute 1 = e.g. sweetness, attribute 2 = price tier).
Conjoint fit: 3 segments, quadratic ideal-point part-worths beta_s on f(x) = [1, x1, x2, x1^2, x2^2, x1 x2], logit
choice among the d products plus an outside option.
  path-size logit    u_is = beta_s f(x_i) - ln sum_j exp(-|x_i - x_j|^2 / (2 SIM_ELL^2)): without it plain logit's IIA
                     rewards stacking clones on one spot (each clone sells as much as one product would)
  forecast sales     s_i(x) = M sum_s w_s P_is(x; beta_hat_s)
  forecast error     e ~ N(0, G V G' + diag((c s_i)^2)),  G = d s / d beta (delta method), V = posterior covariance
                     of the part-worths; c s_i = per-SKU launch noise (distribution, execution)
  maximize           sum_i margin(x_i) s_i(x),  margin = 1 + 0.5 x2
  subject to         P(s_i + e_i >= h for every i) >= 0.90   ("every SKU clears the retailer's velocity hurdle")
The covariance moves with the design through G. Optimizer, arms and reference are T71's (imported).

    python t72.py check    # correlation structure and hurdle calibration
    python t72.py tiny
    python t72.py run      # -> out/results.csv, out/summary.md
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "T71"))
import t71  # noqa: E402

OUT = Path(__file__).parent / "out"
M = 100.0
W = np.array([0.40, 0.35, 0.25])
IDEALS = np.array([[0.25, 0.30], [0.70, 0.65], [0.40, 0.80]])
GAMMA = 6.0
APPETITE = np.array([1.0, 0.8, 0.6])           # utility at the segment's ideal point vs outside option 0
LAUNCH_CV = 0.15
SIM_ELL = 0.1                                   # path-size correction: near-clones split demand (no IIA clone bonus)
H_OF_D = {16: 0.10, 32: 0.31, 48: 0.025}      # ~0.5 x min sales at the unconstrained optimum (check): P there 0.38-0.55, max P 1.0


def beta_hat():
    """u_s(x) = a_s - GAMMA |x - c_s|^2 written on f(x) = [1, x1, x2, x1^2, x2^2, x1 x2]."""
    B = np.zeros((3, 6))
    for s, (c, a) in enumerate(zip(IDEALS, APPETITE)):
        B[s] = [a - GAMMA * (c ** 2).sum(), 2 * GAMMA * c[0], 2 * GAMMA * c[1], -GAMMA, -GAMMA, 0.0]
    return B


def posterior_cov(seed=72):
    """Block-diagonal V (one 6 x 6 block per segment), the shape a fitted study's covariance would have."""
    rng = np.random.default_rng(seed)
    blocks = []
    for s in range(3):
        A = rng.normal(0, 1, (6, 6))
        C = A @ A.T / 6 + 0.5 * np.eye(6)
        sd = np.array([0.25, 0.6, 0.6, 0.6, 0.6, 0.6]) * (1.0 + 0.3 * s)   # smaller segments estimated worse
        Dg = np.diag(sd / np.sqrt(np.diag(C)))
        blocks.append(Dg @ C @ Dg)
    V = np.zeros((18, 18))
    for s, b in enumerate(blocks):
        V[6 * s:6 * s + 6, 6 * s:6 * s + 6] = b
    return V


BETA = beta_hat()
V = posterior_cov()
LAST = {}


class Independence:
    """Product of the separate probabilities: ignores every correlation."""
    def __call__(self, up, cov):
        from scipy.special import ndtr
        return ndtr(up / np.sqrt(np.diagonal(cov, 0, -2, -1))).prod(-1)


class CondDraws:
    """The strong draws method: fixed scrambled-Sobol part-worth draws beta = L_V z (K = 18), and given beta the
    launch noise is independent, so P(all | beta) = prod_i Phi((s_i - h - g_i beta) / (c s_i)) exactly. Smooth and
    unbiased under the forecast model (the delta-method error). Needs G and sales: read from the model() call that
    built this batch (the optimizer calls model, then the evaluator)."""
    def __init__(self, N, seed=1):
        from scipy.stats import norm, qmc
        self.Z = norm.ppf(qmc.Sobol(18, scramble=True, seed=seed).random(N))
        self.LV = np.linalg.cholesky(V)

    def __call__(self, up, cov):
        from scipy.special import ndtr
        G, sales = LAST["G"], LAST["sales"]
        assert G.shape[:-1] == up.shape, "stale G"
        A = G @ self.LV                                                                  # (n, d, 18)
        sd = LAUNCH_CV * sales
        return np.array([ndtr((up[i] - self.Z @ A[i].T) / sd[i]).prod(1).mean() for i in range(len(up))])


def features(x):
    x1, x2 = x[..., 0], x[..., 1]
    return np.stack([np.ones_like(x1), x1, x2, x1 ** 2, x2 ** 2, x1 * x2], -1)          # (..., d, 6)


def model(x):
    """x (..., d, 2) -> forecast sales (..., d), covariance (..., d, d)."""
    F = features(x)
    d2 = ((x[..., :, None, :] - x[..., None, :, :]) ** 2).sum(-1)
    path_size = -np.log(np.exp(-d2 / (2 * SIM_ELL ** 2)).sum(-1))                        # (..., d), 0 if isolated
    u = np.einsum("...dk,sk->...sd", F, BETA) + path_size[..., None, :]                  # (..., 3, d)
    eu = np.exp(u)
    P = eu / (1.0 + eu.sum(-1, keepdims=True))                                           # (..., 3, d)
    sales = M * np.einsum("s,...sd->...d", W, P)
    Fbar = np.einsum("...sd,...dk->...sk", P, F)                                         # (..., 3, 6)
    G = M * W[:, None, None] * P[..., None] * (F[..., None, :, :] - Fbar[..., :, None, :])   # (..., 3, d, 6)
    G = np.moveaxis(G, -3, -2).reshape(*G.shape[:-3], G.shape[-2], 18)                  # (..., d, 18)
    LAST["G"], LAST["sales"] = G, sales                                                    # for the draws arm
    Sig = G @ V @ np.swapaxes(G, -1, -2)
    d = x.shape[-2]
    Sig = Sig + np.eye(d) * (LAUNCH_CV * sales[..., :, None]) ** 2
    return sales, Sig


def objective_value(x, sales):
    return float(((1.0 + 0.5 * x[..., 1]) * sales).sum())


def threshold(d):
    return H_OF_D[d]


def arms(d):
    """T71's arms minus the two it settled: Plackett gradient (5-12x FD time) and MC with an indicator (infeasible).
    With --rerun48: also minus smooth (optimistic, no convergence at d = 48), plus GHK-4096 (does more compute fix it?)."""
    out = {k: v for k, v in ARMS71(d).items() if "Plackett" not in k and not k.startswith("MC")}
    if RERUN95:                                    # 95% target: drop the settled/slow arms, add the two rivals
        for k in ("engine smooth", "GHK-256 fixed"):
            out.pop(k, None)
        out["independence"] = Independence
        out["draws-1024 Sobol, conditioned"] = lambda: CondDraws(1024)
        out["draws-4096 Sobol, conditioned"] = lambda: CondDraws(4096)
        return out
    if RERUN48:
        out.pop("engine smooth", None)
        out["GHK-4096 fixed"] = lambda: t71.GHKFixed(d, 4096, seed=1)
    return out


RERUN48 = False
RERUN95 = False


ARMS71 = t71.arms


def patch():
    t71.arms = arms
    t71.model = model
    t71.objective_value = objective_value
    t71.threshold = threshold
    t71.OUT = OUT
    t71.T_OF_D = H_OF_D


def check(ds=(16, 32, 48)):
    from scipy.optimize import minimize
    from multivariate_probit import orthant
    for d in ds:
        x0 = np.random.default_rng([71, d, 0]).uniform(0.05, 0.95, (d, 2))
        ru = minimize(lambda v: -objective_value(v.reshape(d, 2), model(v.reshape(d, 2))[0]), x0.ravel(),
                      method="L-BFGS-B", bounds=[(0, 1)] * (2 * d))
        s, S = model(ru.x.reshape(d, 2))
        R = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
        off = R[np.triu_indices(d, 1)]
        print(f"d={d}: unconstrained obj {-ru.fun:.2f}, sales {s.min():.2f}-{s.max():.2f}, corr min {off.min():.2f} "
              f"max {off.max():.2f}, share negative {np.mean(off < 0):.2f}")
        for q in (0.3, 0.5, 0.7, 0.8):
            h = q * s.min()

            def f(v):
                ss, SS = model(v.reshape(d, 2))
                return -np.log(max(float(orthant.cdf(ss - h, SS)), 1e-300))
            r = minimize(f, x0.ravel(), method="L-BFGS-B", bounds=[(0, 1)] * (2 * d), options=dict(maxiter=300))
            print(f"   h = {h:.3f} ({q} x min sales): P at unconstrained opt {float(orthant.cdf(s - h, S)):.3f}, "
                  f"max P {np.exp(-r.fun):.3f}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    if cmd == "check":
        check()
    else:
        patch()
        OUT.mkdir(exist_ok=True)
        if cmd == "tiny":
            t71.MAXITER = 30
            t71.run(ds=(16,), seeds=1, only=("engine high", "GHK-256 fixed"))
        elif cmd == "run":
            t71.run()
        elif cmd == "rerun48":                     # 10 starts at d = 48 -> out/rerun48/
            RERUN48 = True
            t71.OUT = OUT / "rerun48"
            t71.OUT.mkdir(exist_ok=True)
            t71.run(ds=(48,), seeds=10)
        elif cmd in ("rerun95", "tiny95"):         # same at target 0.95 (hurdle unchanged) -> out/rerun95/
            RERUN95 = True
            t71.ALPHA = 0.05
            t71.OUT = OUT / ("rerun95" if cmd == "rerun95" else "tiny95")
            t71.OUT.mkdir(exist_ok=True)
            if cmd == "tiny95":
                t71.MAXITER = 5
            t71.run(ds=(48,), seeds=10 if cmd == "rerun95" else 1)
