"""T80 speed test: time to one P at |dP| <= ~1e-3, orthant dimension d grown by taking k single outages jointly
(k outages -> d = 74k, no screening, every method gets the same orthant). 200 MW/site, rho 0.3."""
import time, numpy as np
from scipy.stats import multivariate_normal as mvn
from multivariate_probit import orthant
from grid import *; from methods import *
g = build(wind_mw=200, rho=0.3)
P = assemble(g, (1,), screen_z=np.inf); Azall = zspace(P["A"], P["Sigma"])
order = list(range(1, P["n_cont"]))
def med(f, n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
    return r, float(np.median(ts))
for k in (1, 2, 5, 10, 13, 20, 37):
    r = np.isin(P["cid"], order[:k]); Az, b = Azall[r], P["b"][r]; d = len(b); C = Az @ Az.T
    ref = genz(Az, b, n=2**14, reps=10)[0]
    row = [f"k={k:2d} d={d:4d} P={ref:.4f}"]
    tests = {
        "mvndst": (lambda: mvn.cdf(b, np.zeros(d), C, allow_singular=True, maxpts=2*10**4, abseps=1e-3, releps=0)) if d <= 1000 else None,
        "MC 1e5 (factor form)": lambda: float((np.random.default_rng(1).standard_normal((10**5, Az.shape[1])) @ Az.T <= b).all(1).mean()),
        "ovus": lambda: orthant.cdf(b, C, resolution="ovus"),
        "high dc0": lambda: orthant.cdf(b, C, resolution="high", dup_corr=0.0),
        "high": lambda: orthant.cdf(b, C, resolution="high"),
    }
    for name, f in tests.items():
        if f is None: row.append(f"{name} n/a"); continue
        p, t = med(f, 1 if name == "mvndst" and d > 300 else 3)
        row.append(f"{name} {t:.3f}s{'' if abs(p-ref) <= 1e-3 else f' FAIL {abs(p-ref):.0e}'}")
    print(" | ".join(row), flush=True)
