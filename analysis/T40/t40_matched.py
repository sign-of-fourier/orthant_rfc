"""T40 follow-up · time to a target error, per row: engine (order 0 / 1 / 2), OVUS, GHK (batched, draws swept).

    cd analysis/T40 && PYTHONPATH=~/projects/conjoint/src python t40_matched.py

Same 6 cells and 200 rows as t40.py (problems and reference cached in out/cells.npz). GHK here is a row-batched
torch version with a per-row variable order (limits ascending, standardized) and one shared scrambled Sobol set;
M swept 16-4,096, two scrambles. Targets: max |ΔP| over the 200 rows ≤ 0.05 and ≤ 0.01 pts. Time: best of 3 after
a warm-up, µs per row. Writes out/t40_matched.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from t40 import CELLS, ENG, T10, cell_problem

HERE = Path(__file__).resolve().parent
TARGETS = (5e-4, 1e-4)                                    # 0.05 and 0.01 pts
MS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def problems():
    f = HERE / "out" / "cells.npz"
    if f.exists():
        z = np.load(f)
        return {key: (z[f"{key}_a"], z[f"{key}_S"], z[f"{key}_ref"]) for key in (f"{c}_{k}" for c, k in CELLS)}
    out, save = {}, {}
    for kind, k in CELLS:
        a, S, _ = cell_problem(kind, k)
        ref, _ = T10.ghk_ref(a, S)
        key = f"{kind}_{k}"
        out[key] = (a, S, np.exp(ref))
        save.update({f"{key}_a": a, f"{key}_S": S, f"{key}_ref": np.exp(ref)})
    np.savez(f, **save)
    return out


def ghk_batched(a, S, M, seed=0):
    """P(X <= a), X ~ N(0, S): all rows at once, per-row order by standardized limit, shared scrambled Sobol."""
    from torch.special import log_ndtr, ndtri
    a, S = torch.as_tensor(a), torch.as_tensor(S)
    B, d = a.shape
    order = (a / S.diagonal(dim1=1, dim2=2).sqrt()).argsort(dim=1)
    a = a.gather(1, order)
    S = S.gather(1, order[:, :, None].expand(B, d, d)).gather(2, order[:, None, :].expand(B, d, d))
    L = torch.linalg.cholesky(S)
    u = torch.quasirandom.SobolEngine(d - 1, scramble=True, seed=seed).draw(M, dtype=torch.float64)
    logp = torch.zeros(B, M, dtype=torch.float64)
    Z = torch.zeros(B, M, d, dtype=torch.float64)
    for j in range(d):
        c = a[:, j, None] - (Z[:, :, :j] @ L[:, j, :j, None])[..., 0] if j else a[:, j, None].expand(B, M)
        lp = log_ndtr(c / L[:, j, j, None])
        logp = logp + lp
        if j < d - 1:
            Z[:, :, j] = ndtri((u[None, :, j] * lp.exp()).clamp(1e-300, 1 - 1e-16))
    return logp.exp().mean(1).numpy()


def main():
    torch.set_num_threads(1)
    out = {}
    for key, (a, S, ref) in problems().items():
        rows = {}

        def run(name, fn):
            v, sec = T10.timed(fn)
            e = np.abs(np.asarray(v, float) - ref)
            rows[name] = dict(us=1e6 * sec / len(a), max_pts=100 * float(e.max()), med_pts=100 * float(np.median(e)))

        for o in (0, 1, 2):
            run(f"engine order {o}", lambda o=o: ENG.cdf(a, S, order=o))
        run("OVUS", lambda: np.exp(T10.ovus_log(torch.tensor(a), torch.tensor(S)).numpy()))
        for M in MS:
            for seed in (0, 1):
                run(f"GHK M {M} s{seed}", lambda M=M, seed=seed: ghk_batched(a, S, M, seed))
            r0, r1 = rows.pop(f"GHK M {M} s0"), rows.pop(f"GHK M {M} s1")
            rows[f"GHK M {M}"] = dict(us=min(r0["us"], r1["us"]), max_pts=max(r0["max_pts"], r1["max_pts"]),
                                      med_pts=max(r0["med_pts"], r1["med_pts"]))
        out[key] = rows
        print(f"\n## {key} (k = {a.shape[1]})\n| method | µs / row | max |ΔP| pts | median |ΔP| pts |\n|---|---|---|---|")
        for m, q in rows.items():
            print(f"| {m} | {q['us']:.0f} | {q['max_pts']:.4f} | {q['med_pts']:.5f} |")
        for t in TARGETS:
            ok = [(q["us"], m) for m, q in rows.items() if q["max_pts"] <= 100 * t]
            best = min(ok) if ok else None
            print(f"- target max ≤ {100 * t:.2f} pts: " + (f"fastest {best[1]} at {best[0]:.0f} µs/row" if best else "none")
                  + "; meets: " + ", ".join(f"{m} ({u:.0f})" for u, m in sorted(ok)))
        sys.stdout.flush()
    (HERE / "out" / "t40_matched.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
