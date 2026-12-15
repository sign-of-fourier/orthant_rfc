"""T80 Gate 0 smoke: N-1 joint and N-2 per-contingency, all methods, one box (CPU)."""
import json, sys
import numpy as np
from grid import *; from methods import *
W = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
res = {}
for rho in (0.3, 0.7):
    g = build(wind_mw=W, rho=rho)
    P = assemble(g, (1,)); Az = zspace(P["A"], P["Sigma"]); b = P["b"]
    print(f"W={W} rho={rho} N-1 joint: rows {len(b)} of {P['n_all']}, {P['n_cont']} cases, dropped <= {P['dropped_bound']:.0e}")
    (ref, rse), tr = timed(genz, Az, b, n=2**16, reps=10)
    print(f"  reference genz 2^16x10  P={ref:.6f} se={rse:.1e} {tr:.1f}s")
    rows = []
    for name, fn, kw in [("genz 2^12x10", genz, dict(n=2**12)), ("crn 1e5", crn, dict(K=10**5)), ("crn 1e6", crn, dict(K=10**6)),
                         ("srd rand 1024x10", srd, dict(K=1024)), ("srd sobol 1024x10", srd, dict(K=1024, qmc_dirs=True)),
                         ("engine high", engine, {}), ("engine highest", engine, dict(resolution="highest")), ("engine ovus", engine, dict(resolution="ovus"))]:
        (p, se), t = timed(fn, Az, b, **kw)
        print(f"  {name:20s} |dP|={abs(p-ref):.1e} se={se:.1e} t={t:.3f}s")
        rows.append(dict(method=name, P=p, se=se, absdP=abs(p - ref), t=t))
    # N-2 per contingency (base + N-1 + N-2 cases), cases with a deterministic violation (row z<0) excluded
    Q = assemble(g, (1, 2))
    bad = set(Q["cid"][Q["z"] < 0])
    keep = ~np.isin(Q["cid"], list(bad))
    _, gid = np.unique(Q["cid"][keep], return_inverse=True)
    Azq, bq = zspace(Q["A"][keep], Q["Sigma"]), Q["b"][keep]
    print(f"  N-2 per-case: {gid.max()+1} cases kept ({len(bad)} deterministic violators out), {len(bq)} rows, max rows/case {np.bincount(gid).max()}")
    (refq, _), tr = timed(genz, Azq, bq, n=2**14, reps=10, groups=gid)
    print(f"  reference genz 2^14x10 {tr:.1f}s; min P {refq.min():.4f}, cases P<0.99: {(refq<0.99).sum()}")
    rq = []
    for name, fn, kw in [("crn 1e5", crn, dict(K=10**5)), ("srd sobol 1024x10", srd, dict(K=1024, qmc_dirs=True)),
                         ("engine high", engine, {}), ("engine highest", engine, dict(resolution="highest")), ("engine ovus", engine, dict(resolution="ovus"))]:
        (p, se), t = timed(fn, Azq, bq, groups=gid, **kw)
        e = np.abs(p - refq)
        print(f"  {name:20s} max|dP|={e.max():.1e} mean={e.mean():.1e} t={t:.2f}s")
        rq.append(dict(method=name, max_absdP=e.max(), mean_absdP=e.mean(), t=t))
    res[rho] = dict(joint_ref=ref, joint=rows, n2=rq, n2_cases=int(gid.max() + 1))
json.dump(res, open(f"out/smoke_W{int(W)}.json", "w"), indent=1, default=float)
