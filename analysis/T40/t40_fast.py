"""T40 follow-up · the fast engine (orthant.cdf(smooth=True)) on the same orthants as t40_matched.py and t40_k24.py.

    cd analysis/T40 && PYTHONPATH=~/projects/conjoint/src python t40_fast.py

Rows: the 6 cached cells (out/cells.npz) and the k = 24 rows of t40_k24.py (reference cached in out/k24.npz on first
run). Methods: engine order 2 as run before (default dup_corr), order 2 with dup_corr = 0, smooth order 1, smooth
order 2 (the fast engine), and OVUS again for a same-session timing anchor. Writes out/t40_fast.json.
"""
import json
from pathlib import Path

import numpy as np
import torch

from t40 import ENG, T10
from t40_k24 import problem
from t40_matched import problems

HERE = Path(__file__).resolve().parent


def k24():
    f = HERE / "out" / "k24.npz"
    if f.exists():
        z = np.load(f)
        return {f"{c}_24": (z[f"{c}_a"], z[f"{c}_S"], z[f"{c}_ref"]) for c in ("H1", "H3")}
    out, save = {}, {}
    for c in ("H1", "H3"):
        a, S = problem(c)
        lref, _ = T10.ghk_ref(a, S)
        out[f"{c}_24"] = (a, S, np.exp(lref))
        save.update({f"{c}_a": a, f"{c}_S": S, f"{c}_ref": np.exp(lref)})
    np.savez(f, **save)
    return out


def main():
    torch.set_num_threads(1)
    out = {}
    for key, (a, S, ref) in {**problems(), **k24()}.items():
        rows = {}
        meth = {
            "engine order 2": lambda: ENG.cdf(a, S, order=2),
            "engine order 2, dup_corr 0": lambda: ENG.cdf(a, S, order=2, dup_corr=0.0),
            "fast engine order 1": lambda: ENG.cdf(a, S, order=1, smooth=True),
            "fast engine (order 2)": lambda: ENG.cdf(a, S, order=2, smooth=True),
            "OVUS": lambda: np.exp(T10.ovus_log(torch.tensor(a), torch.tensor(S)).numpy()),
        }
        for m, fn in meth.items():
            v, sec = T10.timed(fn)
            v = np.asarray(v, float)
            e = np.abs(v - ref)
            le = np.abs(np.log(np.clip(v, 1e-300, None)) - np.log(ref))
            rows[m] = dict(us=1e6 * sec / len(a), max_pts=100 * float(e.max()), med_pts=100 * float(np.median(e)),
                           max_log=float(le.max()), med_log=float(np.median(le)), n_nonpos=int((v <= 0).sum()))
        out[key] = rows
        print(f"\n## {key} (k = {a.shape[1]}, median P {np.median(ref):.1e})\n"
              "| method | µs / row | max |ΔP| pts | median |ΔP| pts | max |Δlog P| | median |Δlog P| | P ≤ 0 |\n"
              "|---|---|---|---|---|---|---|")
        for m, q in rows.items():
            print(f"| {m} | {q['us']:.0f} | {q['max_pts']:.2e} | {q['med_pts']:.2e} | {q['max_log']:.3f} | "
                  f"{q['med_log']:.4f} | {q['n_nonpos']} |", flush=True)
    (HERE / "out" / "t40_fast.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
