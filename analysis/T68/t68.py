"""T68: engine 0.3.5 vs batched OVUS and GHK, time and error per orthant by d (TEST.md).

    python t68.py ref                 # rows + reference GHK (M = 2^16 / 2^15, 8 scramblings) -> out/ref_<kind>_<d>.npz
    python t68.py time --threads 1    # time and error of every method -> out/time_t<threads>.csv
    python t68.py summary             # -> out/summary.md
    add --drawn to any command        # choices drawn from the model, results under out/drawn/
    python t68.py tiny                # wiring check: d = 6, 50 rows, small reference

Needs multivariate-probit 0.3.5 with a key ($ORTHANT_KEY or ~/.orthant/key); the script never reads or prints it.
"""
import os
import sys

THREADS = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "1"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = THREADS

import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

OUT = Path(__file__).parent / "out"
DRAWN = "--drawn" in sys.argv                                              # choices drawn from the model (out/drawn/)
if DRAWN:
    OUT = OUT / "drawn"
DS = (6, 8, 12, 16, 24, 32, 48, 64)
KINDS = ("random", "grouped")
REPS = 5
GHK_CTX_M = 1024
ENGINE = ("low", "high", "highest", "surgical", "ovus")
SURGICAL_MAX_D = 12


def rows_for(d):
    return 1000 if d <= 16 else 300


def ref_m(d):
    return 2 ** 15 if d >= 48 else 2 ** 16


# ---------------------------------------------------------------------------------------------------------------
# Problems: MNP choice orthants, P = Phi_d(upper; Sigma), Sigma = D Omega D' (differenced against the chosen one)
# ---------------------------------------------------------------------------------------------------------------
def omega(rng, J, kind):
    if kind == "random":
        A = rng.standard_normal((J, J))
        return A @ A.T / J + 0.5 * np.eye(J)
    lv = [rng.integers(0, n, J) for n in (4, 4, 2)]                     # flavor, brand, pack
    same = [(l[:, None] == l[None, :]).astype(float) for l in lv]
    return 0.25 * np.eye(J) + 0.40 * same[0] + 0.20 * same[1] + 0.15 * same[2]


def problems(d, kind, n, seed):
    if DRAWN:
        return problems_drawn(d, kind, n, seed)
    rng = np.random.default_rng([68, d, KINDS.index(kind), seed])
    J = d + 1
    D = np.hstack([np.ones((d, 1)), -np.eye(d)])                           # eps_0 - eps_j <= v_0 - v_j ... sign below
    up, cov = np.empty((n, d)), np.empty((n, d, d))
    for i in range(n):
        v = rng.standard_normal(J)
        # chosen = 0: U_0 > U_j  <=>  e_j - e_0 < v_0 - v_j; the vector (e_j - e_0)_j has covariance D' Omega D with
        # D' = -D (same covariance), so Sigma = D Omega D'
        up[i] = v[0] - v[1:]
        cov[i] = D @ omega(rng, J, kind) @ D.T
    return up, cov


def problems_drawn(d, kind, n, seed):
    """As problems(), but the chosen alternative is drawn from the model, c = argmax(v + eps), eps ~ N(0, Omega),
    so rows are weighted as in real MNP data (problems() always chooses alternative 0, over-weighting tiny P)."""
    rng = np.random.default_rng([681, d, KINDS.index(kind), seed])
    J = d + 1
    up, cov = np.empty((n, d)), np.empty((n, d, d))
    for i in range(n):
        Om, v = omega(rng, J, kind), rng.standard_normal(J)
        c = int(np.argmax(v + rng.multivariate_normal(np.zeros(J), Om)))
        o = [j for j in range(J) if j != c]
        M = np.zeros((d, J)); M[np.arange(d), o] = 1.0; M[:, c] = -1.0       # rows e_j - e_c <= v_c - v_j
        up[i], cov[i] = v[c] - v[o], M @ Om @ M.T
    return up, cov


# ---------------------------------------------------------------------------------------------------------------
# GHK (reference and context arm): ascending-limit order, scrambled Sobol, chunked to bound memory
# ---------------------------------------------------------------------------------------------------------------
def ghk(up, cov, M, seed=0, row_chunk=64, draw_chunk=4096):
    n, d = up.shape
    sd = np.sqrt(np.einsum("nii->ni", cov))
    order = np.argsort(up / sd, axis=1)
    a = np.take_along_axis(up, order, 1)
    S = np.take_along_axis(np.take_along_axis(cov, order[:, :, None], 1), order[:, None, :], 2)
    L = np.linalg.cholesky(S)
    U = qmc.Sobol(d, scramble=True, seed=seed).random(M)
    out = np.empty(n)
    for r0 in range(0, n, row_chunk):
        Lc, ac = L[r0:r0 + row_chunk], a[r0:r0 + row_chunk]
        tot = np.zeros(Lc.shape[0])
        for m0 in range(0, M, draw_chunk):
            u = U[m0:m0 + draw_chunk]                                       # (m, d)
            z = np.zeros((Lc.shape[0], u.shape[0], d))
            w = np.ones((Lc.shape[0], u.shape[0]))
            for k in range(d):
                mu = z[:, :, :k] @ Lc[:, k, :k][:, :, None] if k else 0.0
                b = (ac[:, k][:, None] - (mu[..., 0] if k else 0.0)) / Lc[:, k, k][:, None]
                p = ndtr(b)
                w *= p
                if k < d - 1:
                    z[:, :, k] = ndtri(np.clip(u[None, :, k] * p, 1e-300, 1 - 1e-16))
            tot += w.sum(1)
        out[r0:r0 + row_chunk] = tot / M
    return out


def reference(up, cov, M, k=8):
    reps = np.stack([ghk(up, cov, M // k, seed=1000 + s) for s in range(k)])
    return reps.mean(0), reps.std(0, ddof=1) / np.sqrt(k)


def build_ref(ds=DS, n_of=rows_for, m_of=ref_m):
    OUT.mkdir(exist_ok=True)
    for kind in KINDS:
        for d in ds:
            f = OUT / f"ref_{kind}_{d}.npz"
            if f.exists():
                continue
            t = time.time()
            up, cov = problems(d, kind, n_of(d), 0)
            P, se = reference(up, cov, m_of(d))
            np.savez(f, up=up, cov=cov, P=P, se=se)
            print(f"ref {kind} d={d}: {time.time() - t:.0f} s, median P {np.median(P):.3g}, median SE {np.median(se):.2g}",
                  flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Timing and error
# ---------------------------------------------------------------------------------------------------------------
def engine():
    from multivariate_probit import __version__, orthant
    if orthant.tier == "free":
        sys.exit("no engine key: set $ORTHANT_KEY or ~/.orthant/key (the free build runs d <= 3 only)")
    return __version__, orthant


def timed(fn):
    fn()                                                                    # warm-up
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        P = fn()
        ts.append(time.perf_counter() - t)
    return np.asarray(P, dtype=float), np.array(ts)


def errors(P, ref):
    P = np.clip(P, 1e-300, 1)
    dP = np.abs(P - ref)
    dl = np.abs(np.log(P) - np.log(ref))
    return float(np.median(dP)), float(np.quantile(dl, 0.9))


def run_time(ds=DS, tag=None):
    import pandas as pd
    ver, orthant = engine()
    rows = []
    for kind in KINDS:
        for d in ds:
            z = np.load(OUT / f"ref_{kind}_{d}.npz")
            up, cov, ref, se = z["up"], z["cov"], z["P"], z["se"]
            n = len(ref)
            arms = {f"engine {r}": (lambda r=r: orthant.cdf(up, cov, resolution=r))
                    for r in ENGINE if r != "surgical" or d <= SURGICAL_MAX_D}
            arms[f"ghk {GHK_CTX_M}"] = lambda: ghk(up, cov, GHK_CTX_M, seed=7)
            for name, fn in arms.items():
                P, ts = timed(fn)
                med_dP, q90_dlog = errors(P, ref)
                rows.append(dict(kind=kind, d=d, threads=int(THREADS), method=name.replace("engine ovus", "ovus"),
                                 version=ver, rows=n, us_med=1e6 * np.median(ts) / n, us_min=1e6 * ts.min() / n,
                                 us_max=1e6 * ts.max() / n, med_abs_dP=med_dP, q90_abs_dlogP=q90_dlog,
                                 ref_med_se=float(np.median(se)), ref_med_P=float(np.median(ref))))
                print(f"{kind:8s} d={d:2d} t={THREADS} {rows[-1]['method']:16s} {rows[-1]['us_med']:9.1f} us/row  "
                      f"|dP| {med_dP:.1e}  q90|dlogP| {q90_dlog:.1e}", flush=True)
    f = OUT / f"time_t{THREADS}{tag or ''}.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    return f


def summary():
    import pandas as pd
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("time_t*.csv")) if "tiny" not in f.name])
    lines = ["# T68 summary" + (" (drawn choices)" if DRAWN else ""), "", "µs per row (median of 5; min-max), median |dP|, 90th pct |d log P|; reference SE.", ""]
    for (kind, t), g in df.groupby(["kind", "threads"]):
        lines += [f"## {kind}, {t} thread(s)", "", "| d | method | µs/row | min-max | median abs dP | q90 abs dlogP | ref SE |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in g.sort_values(["d", "method"]).iterrows():
            lines.append(f"| {r.d} | {r.method} | {r.us_med:.1f} | {r.us_min:.1f}-{r.us_max:.1f} | {r.med_abs_dP:.1e} | "
                         f"{r.q90_abs_dlogP:.1e} | {r.ref_med_se:.1e} |")
        lines += ["", "| d | engine vs OVUS (high) | (highest) |", "|---|---|---|"]
        for d, gd in g.groupby("d"):
            o = gd[gd.method == "ovus"].iloc[0]
            call = []
            for r in ("engine high", "engine highest"):
                e = gd[gd.method == r].iloc[0]
                call.append("engine faster" if e.us_max < o.us_min else "OVUS faster" if o.us_max < e.us_min else "same")
                call[-1] += f" ({o.us_med / e.us_med:.2g}x)"
            lines.append(f"| {d} | {call[0]} | {call[1]} |")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ref":
        build_ref()
    elif cmd == "time":
        run_time()
    elif cmd == "summary":
        summary()
    elif cmd == "tiny":
        OUT = OUT / "tiny"
        build_ref(ds=(6,), n_of=lambda d: 50, m_of=lambda d: 2 ** 12)
        up, cov = problems(6, "random", 5, 0)
        lo = ghk(up, cov, 2 ** 14, seed=1)
        print("ghk check (2^14 vs 2^12 x 8):", np.round(lo, 4), np.round(reference(up, cov, 2 ** 12)[0], 4))
        if "--engine" in sys.argv:
            run_time(ds=(6,), tag="_tiny")
    else:
        sys.exit(__doc__)
