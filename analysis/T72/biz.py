"""Business read of the d = 48 rerun (out/rerun48/results.csv): what each method's '90% safe' plan actually delivers.

Per final design, under the true forecast-error distribution (the reference):
  - chance at least one SKU is delisted = 1 - P_ref (signed off: 10%)
  - risk taken on vs signed off          = (1 - P_ref) / 0.10
  - expected SKUs delisted               = sum_i Phi((h - s_i) / sd_i)
  - contribution                         = objective
    python biz.py [rerun48|rerun95]   -> out/<run>/biz.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).parent))
import t72  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "rerun48"            # rerun48 (target 0.90) or rerun95 (0.95)
OUT = Path(__file__).parent / "out" / RUN
ALPHA = 0.05 if RUN == "rerun95" else 0.10
D = 48
H = t72.H_OF_D[D]


def main():
    df = pd.read_csv(OUT / "results.csv")
    exp_del = []
    for xs in df.x:
        x = np.array([float(v) for v in xs.split()]).reshape(D, 2)
        s, S = t72.model(x)
        exp_del.append(float(ndtr((H - s) / np.sqrt(np.diag(S))).sum()))
    df["p_any"] = 1 - df.P_ref
    df["risk_x"] = df.p_any / ALPHA
    df["exp_delisted"] = exp_del
    df["over"] = (df.P_ref < 1 - ALPHA - 0.005).astype(int)                       # misses by more than half a point
    g = df.groupby("arm", sort=False).agg(
        secs=("secs", "median"), p_any=("p_any", "mean"), p_any_max=("p_any", "max"), risk_x=("risk_x", "mean"),
        over=("over", "sum"), exp_del=("exp_delisted", "mean"), obj=("obj", "mean"), n=("seed", "count")).reset_index()
    lines = [f"# T72 d = 48 {RUN}: business read ({int(g.n.max())} starts)", "",
             f"Signed off: at most a {100 * ALPHA:.0f}% chance that any SKU is delisted (P(every SKU clears the hurdle) >= {1 - ALPHA:.2f}).", "",
             "| method | time (median) | chance any SKU delisted (mean, worst) | risk vs signed off | starts missing by > 0.5 pt | expected SKUs delisted | contribution (mean) |",
             "|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r.arm} | {r.secs:.0f} s | {100 * r.p_any:.1f}%, {100 * r.p_any_max:.1f}% | {r.risk_x:.2f}x | "
                     f"{int(r.over)} / {int(r.n)} | {r.exp_del:.3f} | {r.obj:.2f} |")
    (OUT / "biz.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
