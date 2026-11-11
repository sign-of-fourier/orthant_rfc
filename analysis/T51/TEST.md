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

## T51b · The user's task: AUC of P(any) (2026-11-11, `any_auc.py`, `out_t51b.json`)

Score per row = 1 - P(all n outcomes 0), one orthant with limits -eta and the model's correlation (no sign flips);
AUC against any(Y) over 350K rows; paired bootstrap (200) vs GHK M = 1,024. Modal CPU 4 cores. Bar (pre-registered):
as good as GHK if the AUC difference CI contains 0 or is within 0.0005.

| structure, d | engine "highest" dup 0: s, dAUC [CI], rows at 0 | OVUS: s, dAUC | GHK M = 256: s, dAUC | library GHK s |
|---|---|---|---|---|
| one factor, 8 | 23, -0.00001 [-0.00002, +0.00001], 0 | 2.5, +0.00003 | 20, -0.00001 | 78 |
| one factor, 12 | 46, +0.00006 [-0.00016, +0.00033], 3 | 3.9, +0.00022 | 28, -0.00008 | 126 |
| one factor, 16 | 67, +0.00007 [-0.00077, +0.00081], 9 | 5.9, -0.00006 | 41, +0.00016 | 163 |
| one factor, 24 | 112, -0.0060 [-0.0141, +0.0015], 139,630 | 13.7, -0.00011 | 76, -0.00002 | 290 |
| two factors, 8 | 23, -0.00002 [-0.00015, +0.00010], 40 | 2.3, -0.00012 | 14, -0.00002 | 83 |
| two factors, 12 | 37, -0.00004 [-0.00103, +0.00091], 7,130 | 4.6, +0.00011 | 33, -0.00001 | 127 |
| two factors, 16 | 72, +0.00068 [-0.00161, +0.00329], 111 | 6.9, -0.00083 | 49, +0.00015 | 183 |
| two factors, 24 | 99, -0.0046 [-0.0086, -0.0008], 69,749 | 12.9, +0.00004 | 75, -0.00021 | 324 |

Library scipy (timed on 300 rows): 41 min to 6.7 h for 350K. Absolute probability error vs GHK M = 65,536: engine
median 1-5e-5 (2e-4 at two factors, d = 8), OVUS 2-5e-5, GHK M = 256 1e-6 to 3e-5.

- All arms tie on AUC at d <= 16 (both structures). At d = 24 the engine returns 0 for 20-40% of rows (P(all 0) is
  tiny there); those rows tie at score 1 and the AUC drops 0.005-0.006 (CI excludes 0 for two factors). OVUS and GHK
  hold. Engine "high" also returns zeros (up to 8,143 rows at d = 12).
- OVUS is the fastest arm at every d (2-14 s) and ties GHK on AUC everywhere.
- **Design flaw found after the run:** P(any) is 0.98-0.999 (betas N(0, 0.5), intercept near 0), so at d >= 12 only
  ~350 rows are negatives and the AUC rests on them. Not the user's regime; T51c reruns at a realistic base rate.
Cost: 8 containers, ~$0.70.

## T51c · AUC of P(any) at a balanced base rate: engine vs OVUS (2026-11-11, `any_auc.py --balanced`, `out_t51c.json`)

As T51b, intercepts set so P(any) is 0.34-0.45; engine ("highest", dup_corr 0) and OVUS only (user: no GHK / scipy
rerun). Paired bootstrap (200) of the AUC difference, 350K rows, Modal CPU 4 cores.

| structure, d | P(any) | engine s | OVUS s | AUC (engine / OVUS) | engine - OVUS [95% CI] | engine rows at 0 |
|---|---|---|---|---|---|---|
| one factor, 8 | 0.450 | 22.0 | 2.0 | 0.70944 / 0.70944 | +0.00000 [-0.00000, +0.00000] | 0 |
| one factor, 12 | 0.425 | 52.6 | 5.3 | 0.71817 / 0.71816 | +0.00000 [-0.00000, +0.00001] | 0 |
| one factor, 16 | 0.418 | 54.8 | 5.9 | 0.65452 / 0.65452 | -0.00000 [-0.00001, +0.00000] | 0 |
| one factor, 24 | 0.366 | 100.2 | 11.6 | 0.72304 / 0.72304 | +0.00000 [-0.00000, +0.00001] | 0 |
| two factors, 8 | 0.422 | 30.5 | 2.7 | 0.70827 / 0.70827 | +0.00000 [-0.00001, +0.00001] | 0 |
| two factors, 12 | 0.424 | 44.4 | 4.4 | 0.72004 / 0.72004 | +0.00000 [-0.00001, +0.00002] | 0 |
| two factors, 16 | 0.410 | 53.2 | 6.0 | 0.65412 / 0.65412 | -0.00000 [-0.00002, +0.00002] | 0 |
| two factors, 24 | 0.343 | 98.5 | 11.2 | 0.72446 / 0.72451 | -0.00005 [-0.00012, +0.00002] | 38 |

At a realistic base rate the engine and OVUS give the same AUC to 4-5 decimals at every d and both structures;
OVUS is 8-11x faster. The engine's times (22-100 s) match the user's "a minute or two". The user's "engine better than
OVUS at larger d" is not reproduced on these structures; it may depend on the fitted correlation (T51d: run on it).
Cost: 8 containers, ~$0.20.

## T51d · the user's pipeline: pairwise IFM fit, then P(any) on a 350K holdout (2026-11-11, `ifm_any.py`, `out_t51d.json`)

multivariate-probit `MultivariateProbit(dependence="pairwise")` (linear probit margins, 5-fold OOF, one rho per pair,
nearest-correlation projection) fitted on 20,000 rows; holdout 350,000; score 1 - P(all 0) with the fitted margins and
R; AUC against any(Y). Engine "highest" dup_corr 0 vs OVUS (no GHK / scipy, per user). Oracle = engine at the true
parameters. Paired bootstrap (200). The library's own `predict_proba(X).any()` matched the direct engine call exactly.

| d, true R | fitted R min eig (raw -> used), cond | AUC engine / OVUS / oracle | engine - OVUS [95% CI] | max per-row |dP| | s engine / OVUS |
|---|---|---|---|---|---|
| 4, two factors | 0.45 -> 0.45 (not projected), 5 | 0.67451 / 0.67450 / 0.67461 | +0.000003 [-0.000003, +0.000009] | 0.002 | 13 / 0.9 |
| 4, strong (true min eig 0.08) | 0.06 -> 0.06 (not projected), 41 | 0.74889 / 0.74888 / 0.74891 | +0.000005 [-0.000041, +0.000044] | 0.015 | 12 / 1.1 |
| 9, two factors | 0.29 -> 0.29 (not projected), 9 | 0.71395 / 0.71396 / 0.71407 | -0.000005 [-0.000011, +0.000001] | 0.002 | 27 / 2.8 |
| 9, strong (true min eig 0.04) | **-0.079 -> 1e-8 (projected), 5.5e8** | 0.77434 / 0.77416 / 0.77471 | **+0.00019 [+0.00011, +0.00027]** | 0.033 | 25 / 3.0 |

- Reproduces the user's finding. When the pairwise estimates are not jointly valid (d = 9, strong correlations), the
  projection floors the smallest eigenvalue at 1e-8: R is singular to working precision (condition 5.5e8). There the
  engine beats OVUS on AUC (CI excludes 0) and closes about a third of OVUS's gap to the oracle (0.00052 -> 0.00037);
  per-row probabilities differ by up to 0.033. On well-conditioned fitted R (the other three cells, and all of T51c)
  the two tie.
- The singular R is also the likely reason the other evaluators failed in the user's run (GHK needs a Cholesky of R;
  scipy's adaptive QMC is slow per row and worse on a singular R). Not rerun here, per user.
- The effect is small in AUC (2e-4) but real, and it shows up exactly where pairwise IFM produces a projected R, which
  becomes more likely as d grows (36 pairs at d = 9 vs 6 at d = 4).
Cost: 4 containers, ~$0.05.
