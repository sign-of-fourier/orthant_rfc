"""T40 follow-up · orthants only at k = 24: per-row MBC patterns straight from the T39 truth (no fit).

    cd analysis/T40 && PYTHONPATH=~/projects/conjoint/src python t40_k24.py

200 rows: respondent n's first menu from t39.make_data(kind, 24, 200, 0), so each row has its own prices and a
pattern drawn from the truth. Upper s * eta, correlation diag(s) C diag(s), with eta = (alpha + b log p) / sd and C
the truth's within-menu total latent correlation (Om + R standardized). Methods and reference as t40_matched.py;
absolute and log error. Writes out/t40_k24.json.
"""
import json
from pathlib import Path

import numpy as np
import torch

from t40 import ENG, T10, t39
from t40_matched import MS, ghk_batched

HERE = Path(__file__).resolve().parent
K, NROW = 24, 200


def problem(kind):
    tr = t39.truth(kind, K)
    Om, R = np.asarray(tr["Om"]), np.asarray(tr["R"])
    sd = np.sqrt(np.diag(Om + R))
    C = (Om + R) / np.outer(sd, sd)
    logp, Y = t39.make_data(kind, K, NROW, 0)
    eta = (np.asarray(tr["alpha"]) + tr["b"] * logp[:, 0]) / sd
    s = 2.0 * Y[:, 0].astype(float) - 1.0
    return s * eta, s[:, :, None] * C[None] * s[:, None, :]


def main():
    torch.set_num_threads(1)
    out = {}
    for kind in ("H1", "H3"):
        a, S = problem(kind)
        lref, ref_se = T10.ghk_ref(a, S)
        ref = np.exp(lref)
        rows = {}

        def run(name, fn):
            v, sec = T10.timed(fn)
            v = np.asarray(v, float)
            e = np.abs(v - ref)
            le = np.abs(np.log(np.clip(v, 1e-300, None)) - lref)
            rows[name] = dict(us=1e6 * sec / NROW, max_pts=100 * float(e.max()), med_pts=100 * float(np.median(e)),
                              max_log=float(le.max()), med_log=float(np.median(le)), n_nonpos=int((v <= 0).sum()))

        for o in (0, 1, 2):
            run(f"engine order {o}", lambda o=o: ENG.cdf(a, S, order=o))
        run("OVUS", lambda: np.exp(T10.ovus_log(torch.tensor(a), torch.tensor(S)).numpy()))
        for M in MS:
            for seed in (0, 1):
                run(f"GHK M {M} s{seed}", lambda M=M, seed=seed: ghk_batched(a, S, M, seed))
            r0, r1 = rows.pop(f"GHK M {M} s0"), rows.pop(f"GHK M {M} s1")
            rows[f"GHK M {M}"] = {q: (min if q == "us" else max)(r0[q], r1[q]) for q in r0}
        out[kind] = dict(median_P=float(np.median(ref)), min_P=float(ref.min()), ref_se_log_max=float(ref_se.max()),
                         rows=rows)
        print(f"\n## {kind} k = {K}: median P {np.median(ref):.1e}, min P {ref.min():.1e}, reference SE(log P) max "
              f"{ref_se.max():.1e}")
        print("| method | µs / row | max |ΔP| pts | median |ΔP| pts | max |Δlog P| | median |Δlog P| | P ≤ 0 |\n|---|---|---|---|---|---|---|")
        for m, q in rows.items():
            print(f"| {m} | {q['us']:.0f} | {q['max_pts']:.2e} | {q['med_pts']:.2e} | {q['max_log']:.3f} | "
                  f"{q['med_log']:.4f} | {q['n_nonpos']} |", flush=True)
    (HERE / "out" / "t40_k24.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
