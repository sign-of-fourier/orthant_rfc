"""Does the engine already merge exact duplicates at dup_corr=0? Time full doubled N-1 orthant vs pre-merged."""
import time, numpy as np
from multivariate_probit import orthant
from grid import *; from methods import *
g = build(wind_mw=200, rho=0.3); P = assemble(g, (1,), screen_z=np.inf); Az = zspace(P["A"], P["Sigma"]); b = P["b"]
sd = np.linalg.norm(Az, axis=1); keep = sd > 1e-9; Az, b, sd = Az[keep], b[keep], sd[keep]
U = Az / sd[:, None]; zlim = b / sd
# exact +1 merge: group rows with identical unit vectors, keep min standardized limit
key = np.round(U, 10); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
G = inv.max() + 1; Um = np.zeros((G, U.shape[1])); zm = np.full(G, np.inf)
for i, gi in enumerate(inv): Um[gi] = U[i]; zm[gi] = min(zm[gi], zlim[i])
ref = genz(Az, b, n=2**14, reps=10)[0]
for name, (u, c) in {"full": (b, Az @ Az.T), "pre-merged": (zm, Um @ Um.T)}.items():
    for _ in range(2): t0 = time.perf_counter(); p = orthant.cdf(u, c, resolution="high", dup_corr=0.0); t = time.perf_counter() - t0
    print(f"{name}: d={len(u)} P={p:.6f} |dP|={abs(p-ref):.0e} t={t:.2f}s", flush=True)
