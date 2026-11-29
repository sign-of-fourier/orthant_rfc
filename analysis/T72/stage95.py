"""Staged (warm-started) optimization at the 95% target, d = 48, same starts as rerun95 (seeds 0-2).
Each ladder runs SLSQP with the cheapest evaluator from the random start, then restarts the next evaluator from that
plan. Time = sum of stages; the final plan is scored by the T71 reference.
    python stage95.py [seeds]   -> out/stage95/results.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import t72  # noqa: E402

t72.patch()
t71 = t72.t71
t71.ALPHA = 0.05
OUT = t72.OUT / "stage95"
OUT.mkdir(exist_ok=True)
D, H = 48, t72.H_OF_D[48]
LADDERS = {
    "engine low > high > highest": [("low", lambda: t71.engine_arm("low")), ("high", lambda: t71.engine_arm("high")),
                                    ("highest", lambda: t71.engine_arm("highest"))],
    "engine high > highest": [("high", lambda: t71.engine_arm("high")), ("highest", lambda: t71.engine_arm("highest"))],
    "draws 256 > 1024": [("256", lambda: t72.CondDraws(256)), ("1024", lambda: t72.CondDraws(1024))],
}


def main(seeds=3):
    rows = []
    for s in range(seeds):
        x0 = np.random.default_rng([71, D, s]).uniform(0.05, 0.95, (D, 2))
        for name, ladder in LADDERS.items():
            x, tot, its = x0, 0.0, []
            for tag, make in ladder:
                x, secs, _, r = t71.optimize(make(), D, x, H)
                tot += secs
                its.append(f"{tag}:{r.nit}{'*' if r.status == 9 else ''}")
            mu, Sig = t72.model(x)
            Pref, se = t71.reference((mu - H)[None], Sig[None])
            obj = t72.objective_value(x, mu)
            rows.append(dict(seed=s, ladder=name, secs=tot, iters=" ".join(its), obj=obj, P_ref=float(Pref[0])))
            print(f"s={s} {name:28s} {tot:6.1f} s  obj {obj:8.3f}  P_ref {Pref[0]:.4f}  iters {' '.join(its)}", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
