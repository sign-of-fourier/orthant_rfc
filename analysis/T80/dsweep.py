"""Grow the orthant by loosening the z screen (same event, more rows): N-1 joint, W=200."""
import sys, numpy as np
from grid import *; from methods import *
rho = 0.3
g = build(wind_mw=200, rho=rho)
for zc in (8, 12, 20, 40):
    P = assemble(g, (1,), screen_z=zc); Az = zspace(P["A"], P["Sigma"]); b = P["b"]
    (ref, se), tr = timed(genz, Az, b, n=2**14, reps=10)
    out = [f"z<{zc}: d={len(b)} genz P={ref:.6f} se={se:.0e} {tr:.2f}s"]
    for res in ("ovus", "high", "highest"):
        (p, _), t = timed(engine, Az, b, resolution=res)
        out.append(f"{res} |dP|={abs(p-ref):.1e} {t:.2f}s")
    (p, s2), t = timed(srd, Az, b, K=1024, qmc_dirs=True); out.append(f"srd |dP|={abs(p-ref):.1e} {t:.2f}s")
    print(" | ".join(out), flush=True)
