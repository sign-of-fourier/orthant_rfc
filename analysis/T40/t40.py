"""T40 · Per-row MBC pattern probabilities at small k: engine vs OVUS vs GHK draws.

    cd analysis/T40 && PYTHONPATH=~/projects/conjoint/src python t40.py

Each holdout menu has its own index (its prices), so P(observed pattern) is one k-dim orthant per row:
upper s * eta, correlation diag(s) C diag(s), s = 2y - 1, with eta and C (unit-diagonal total latent correlation,
taste + occasion) from T39's PPL fit. 200 menus per cell, truths H1 / H3, k = 6 / 8 / 12, N = 1,000, rep 0.
Reference: GHK, scrambled Sobol 2^15 x 8 (T10). Writes out/t40.json and prints the tables.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "T39"))
sys.path.insert(0, str(HERE.parent / "T10"))
sys.path.insert(0, str(Path.home() / "projects" / "boaz" / "modal"))
import orthant as ENG  # noqa: E402  engine reference build (order 0 / 1 / 2)
import ovus_vs_engine as T10  # noqa: E402
import t39  # noqa: E402

NROW = 200
CELLS = [(kind, k) for kind in ("H1", "H3") for k in (6, 8, 12)]


def cell_problem(kind, k, N=1000, rep=0):
    logp, Y = t39.make_data(kind, k, N, rep)
    res = t39.fit_ppl(logp, Y)
    raw = res["raw"]
    Om, R = np.asarray(res["Om"]), np.asarray(res["R"])
    sd = np.sqrt(np.diag(Om + R))
    C = (Om + R) / np.outer(sd, sd)                          # total latent correlation within a menu
    a, c = np.asarray(raw["a"]), np.asarray(raw["c"])
    rng = np.random.default_rng(40)
    n, t = rng.integers(0, N, NROW), rng.integers(0, Y.shape[1], NROW)
    eta = a + c * logp[n, t]
    s = 2.0 * Y[n, t].astype(float) - 1.0
    return s * eta, s[:, :, None] * C[None] * s[:, None, :], res["seconds"]


def main():
    out = {}
    for kind, k in CELLS:
        a, S, fit_sec = cell_problem(kind, k)
        ref, ref_se = T10.ghk_ref(a, S)
        meth = {
            "engine order 1": lambda: ENG.cdf(a, S, order=1),
            "engine order 2": lambda: ENG.cdf(a, S, order=2),
            "engine released (high)": lambda: T10.rfc._LOCAL.cdf(a, S, resolution="high"),
            "OVUS (batched)": lambda: np.exp(T10.ovus_log(torch.tensor(a), torch.tensor(S)).numpy()),
            "GHK M = 256": lambda: np.exp(T10.ghk_ref(a, S, M=256, reps=1)[0]),
            "GHK M = 1,024": lambda: np.exp(T10.ghk_ref(a, S, M=1024, reps=1)[0]),
            "GHK M = 4,096": lambda: np.exp(T10.ghk_ref(a, S, M=4096, reps=1)[0]),
        }
        cell = dict(k=k, median_P=float(np.exp(np.median(ref))), min_P=float(np.exp(ref.min())),
                    ref_se_logP_max=float(ref_se.max()), fit_seconds=fit_sec)
        print(f"\n## {kind} k = {k}: median P {cell['median_P']:.2e}, min P {cell['min_P']:.1e}, "
              f"reference SE(log P) max {cell['ref_se_logP_max']:.1e}")
        print("| method | µs / orthant | |ΔP| median | |ΔP| max | |Δlog P| median | |Δlog P| max | P ≤ 0 |\n|---|---|---|---|---|---|---|")
        for m, fn in meth.items():
            try:
                v, sec = T10.timed(fn)
            except Exception as e:                               # report, don't hide
                cell[m] = dict(error=repr(e)[:200])
                print(f"| {m} | {cell[m]['error']} |")
                continue
            v = np.asarray(v, float)
            bad = int((v <= 0).sum() + (~np.isfinite(v)).sum())
            lv = np.log(np.clip(v, 1e-300, None))
            pe, le = np.abs(v - np.exp(ref)), np.abs(lv - ref)
            cell[m] = dict(us=1e6 * sec / NROW, dP_med=float(np.median(pe)), dP_max=float(pe.max()),
                           dlogP_med=float(np.median(le)), dlogP_max=float(le.max()), n_nonpos=bad)
            q = cell[m]
            print(f"| {m} | {q['us']:.0f} | {q['dP_med']:.1e} | {q['dP_max']:.1e} | {q['dlogP_med']:.3f} | "
                  f"{q['dlogP_max']:.2f} | {bad} |", flush=True)
        out[f"{kind}_{k}"] = cell
        (HERE / "out" / "t40.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
