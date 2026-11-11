# T51 · Evaluation-only MVP scoring at 350K rows (2026-11-11)

Design and pre-registered bar: `evaluate.py` docstring. Modal CPU 4 cores. GHK and library arms: `out_t51_ghk.json`;
engine / OVUS arms (rerun after the first run's image lacked `cryptography`, so the paid binary did not bind):
`out_t51_engine.json`, same data, subsample and reference (reference noise identical in both runs).
Error = summed log-likelihood over 350K rows vs GHK M = 65,536 on 2,000 rows (95% CI); median |log error| per row.

| d | engine "highest", dup_corr 0 | engine "high" | OVUS | GHK (state of the art) M = 256 | GHK M = 1,024 | library GHK (extrap.) | library scipy (extrap.) |
|---|---|---|---|---|---|---|---|
| 8 | 23 s, med 0.012, -619 [-1,274, +36] | 7 s, 0.038, -1.2e5 | 2.4 s, 0.0065, +241 [-54, +537] | 15 s, 0.0017, -18 [-64, +28] | 55 s, 0.0005, -12 | 76 s, 0.0002, +4 | 57 min |
| 12 | 36 s, 0.083, -1.7e6 | 11 s, 0.133, -1.2e6 | 4.4 s, 0.011, +26 [-348, +400] | 24 s, 0.0027, -17 [-87, +52] | 99 s, 0.0008, -13 | 127 s, 0.0004, -25 | 98 min |
| 16 | 35 s, 0.232, -9.2e6 | 10 s, 0.249, -6.1e6 | 4.2 s, 0.016, -385 [-895, +125] | 41 s, 0.0043, -73 [-179, +32] | 147 s, 0.0013, +5 | 160 s, 0.0011, +54 | 2.5 h |
| 24 | 78 s, 0.651, -4.3e7 | 24 s, 0.514, -1.9e7 | 12 s, 0.043, -352 [-1,605, +901] | 61 s, 0.0070, +35 [-153, +223] | 251 s, 0.0024, +20 | 261 s, 0.0035, -118 | 5.9 h |

**Pre-registered bar: not met** at any d >= 12 on this structure (2-factor correlation, second factor with random
signs). The engine's p99 |log error| is ~680 at d >= 16: some rows come back at or below 0 (clipped to 1e-300), and a
few such rows dominate a 350K-row sum. OVUS is the fastest arm with summed error indistinguishable from 0 at every d;
state-of-the-art GHK is the most accurate per row. The library's scipy evaluator would take 1-6 h (the user's
timeout); the library's GHK finishes but is 4x slower than the state-of-the-art GHK at d = 24 and biased there.

Structure dependence (`structure_diag.py`, local, 300 rows, after the run; not pre-registered):

| correlation | d | engine "highest" med abs log error | OVUS | engine "high": rows at p <= 0 |
|---|---|---|---|---|
| equicorrelated 0.3 | 8 / 12 | 0.0000 / 0.0001 | 0.0039 / 0.0081 | 0 / 0 |
| one factor, all positive | 8 / 12 | 0.0014 / 0.0029 | 0.0013 / 0.0031 | 0 / 1 |
| T51's two factors, mixed signs | 8 / 12 | 0.017 / 0.089 | 0.0055 / 0.0094 | 1 / 2 |

The engine expands around an equicorrelated matrix: near-exact there, matched with OVUS on one positive factor, and
far off on mixed-sign structure (each outcome pattern flips signs, so most rows are far from equicorrelated).
dup_corr 0 vs default made no difference here. The user's result (engine better than OVUS at larger d on a 350K
holdout) is consistent with a near-equicorrelated fitted correlation; it is not reproduced on this structure. Next:
rerun on the user's fitted correlation matrix (T51b). Cost: 8 containers, ~$0.60.
