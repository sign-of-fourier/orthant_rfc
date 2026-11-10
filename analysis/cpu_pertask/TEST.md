# CPU per-task CBC fit (2026-11-10)

For conjoint docs/TIERS.md "Basic's value": can a real-size CBC study fit on a CPU in minutes? One survey (the
20-product showcase, N = 1,000, 12 per task, 9 fit tasks), the product's spec (diagonal tastes, brand / flavor / pack
error shares, 23 parameters). `pertask.py` (likelihood, bench, fit), `compare.py`, `modal_cpu.py`; Modal CPU.

## Per-task probabilities at d = 12 (`bench.json`; 1,800 tasks at the GPU fit's estimate, ref GHK M = 16,384)

| method | ms per task | median abs. log-prob error | sum of errors (nats) | gradient |
|---|---|---|---|---|
| GHK M = 256 | 0.19 | 0.0009 | +1.3 | autograd |
| GHK M = 1,024 | 0.71 | 0.0002 | +0.02 | autograd |
| engine, smooth | 0.15 | 0.0032 | +0.06 | none (finite differences) |
| engine, order 2 | 0.13 | 0.0038 | -2.2 | none |
| OVUS | 0.015 | 0.018 | +28 | none |

At 12 per task the engine is not faster than GHK at M = 256 and has no gradient; OVUS is 13x faster but biased. The
CPU path is per-task GHK, not the engine.

## Fit (Modal CPU, looser stop ftol 3e-6 ≈ 0.05 nats; `out_modal_cpu.json`)

| cores | one evaluation | fit | standard errors | total |
|---|---|---|---|---|
| 2 | 2.6 s | 54 s (16 iterations, 20 evaluations) | 129 s | 3.1 min |
| 8 | 4.6 s | 61 s | 119 s | 3.1 min (no gain over 2: the container's cores) |

Today's panel fit on 2 CPU cores at this size: 1-2 h projected (analysis/timing).

## Against the GPU panel fit and the truth

| | GPU panel fit | CPU per-task fit |
|---|---|---|
| shelf shares, mean abs. error vs truth | 0.13 pts | 0.10 pts |
| diversion when each product is dropped, misplaced vs truth (TV) | 4.5 pts | 2.9 pts |
| launch: share of Volt Berry 500ml's sales from Volt Berry 250ml (truth 20.9%) | 18.9% | 20.4% |

- Mean tastes and price agree within 0.03 except Citrus (-0.15 vs -0.11); their SEs are 2-3x wider (the precision
  given up by ignoring that one person made all the choices).
- Taste spreads on brand / flavor / pack and the error shares are poorly pinned (SEs 5-10x the panel fit's): on one
  screen a lasting taste for a level and an in-the-moment shock on it look alike, as expected. Price taste spread
  matches (-1.17 vs -1.16). One-trip outputs (shares, diversion, launch) do not need the split.
- Ranges here use SEs only (no covariance), so the launch range [10.8, 32.5] is not a real range; the product would
  use the full sandwich.
- One survey, one seed: a check that it works, not a test of accuracy.

Cost: two Modal CPU containers, ~5 min each including start-up: under $0.10.

## Curvature warning (2026-11-10, `hess_diag.py`, `out_hess_diag.json`)

Every product CPU fit warned "The data cannot pin down every quantity" (the sandwich H had an eigenvalue <= 0).
Two truths, the product's run() on Modal CPU (4 cores): A = the showcase; B = other means, spreads and shares
(brand / flavor / pack / product 0.15 / 0.25 / 0.30 / 0.30, none spread 1.2), seed 20261110.

- Not structural: the Jacobian of theta -> each task's scale-free difference mean and covariance has full rank over
  900 tasks (smallest column-normalised singular value 0.32, largest 1.79).
- Not finite-difference noise: H's asymmetry is 3e-10 of its largest entry; h = 1e-3 and 1e-4 give the same smallest eigenvalues to 4 digits.
- The loose stop (ftol 3e-6). Conditioning ~7e4: taste spreads trade against error shares along long flat ridges.

| | loose stop | tight refit (L-BFGS from there, same draws and order) |
|---|---|---|
| A: smallest eigenvalue of H (largest ~3,300) | **-0.71** (pack spread 0.80, u[pack] -0.58) | +0.049 (+0.62 nats, 175 iterations, 6.3 min) |
| B: smallest eigenvalue of H | +0.65 (largest gradient entry 7.3) | ~1e-6: three spreads run to the 0 bound (+2.4 nats, 123 iterations) |
| A: shelf share error / diversion misplaced | 0.09 / 4.1 pts | 0.08 / 4.9 pts |
| B: shelf share error / diversion misplaced | 0.16 / 4.9 pts | 0.16 / 5.6 pts |

Fix (conjoint mnp.newton_finish, run.py): after the loose stop, Newton steps on the finite-difference H the ranges
need anyway (eigenvalues made positive, BFGS-updated, box held), then H again at the end; entries at a box edge
(a spread at zero) are boundary estimates, held there with zero variance and left out of the curvature check.

| | finish | evaluations | warning | shelf share error | none share (truth) | diversion misplaced |
|---|---|---|---|---|---|---|
| A | +0.60 nats (tight: +0.62) | 10 | gone | 0.08 pts | 7.02% (7.11%) | 4.8 pts |
| B | +2.34 nats (tight: +2.41) | 19 | gone | 0.17 pts | 10.65% (10.88%) | 5.6 pts |

"Shares and forecasts are unaffected" by holding none's spread at zero holds on B (true none spread 1.2): none share
0.2 pts off, shelf shares 0.17 pts. Reaching the maximum does not move shares or diversion (within ~0.7 pts of TV);
what it fixes is that the ranges come from the curvature at a maximum.

## Timing at 3 sizes (2026-11-10, `timing_sizes.py`, `out_timing_sizes.json`)

Modal CPU, 4 cores, 8 GB (fit_cpu's size), product run() without HB, showcase shelf and truth, T = 10 (9 fitted).

| N x J | units N T J² | one eval | loose fit | finish (2 Hessians) | panel stages (posterior + holdout) | total | peak RSS |
|---|---|---|---|---|---|---|---|
| 1,000 x 12 | 1.4 M | 1.8 s | 34 s | 127 s | 64 s | 3.8 min | 4.3 GB |
| 3,000 x 12 | 4.3 M | 3.3 s | 72 s | 275 s | 137 s | 8.1 min | 4.8 GB |
| 1,000 x 20 | 4.0 M | 3.2 s | 59 s | 314 s | 415 s | 13.2 min | 4.8 GB |

No curvature warning at any size. At 20 per task the panel holdout (one 180-dim orthant per respondent) is half
the run. Modal CPU at list price ~$0.25/h for 4 cores + 8 GB: about $0.02 / $0.03 / $0.06 per fit.
Cost of this section and the one above: 6 containers, ~60 container-min, ~$0.25 estimated.

## Faster holdout (2026-11-10, `timing_sizes.py --only 0,2`, `out_timing_holdout.json`)

The holdout P(j | other tasks) was a ratio of full panel orthants, J' + 1 panel evaluations. Now (conjoint
mnp.holdout_probs) one GHK pass over the other tasks keeps its draws and continues into the holdout task for each j
(the same estimator with the holdout task last). Against the ratio on 30 respondents: max difference 0.001 at
M = 4,096 and 0.0003 at 16,384 (simulation noise only). Modal CPU, 4 cores:

| N x J | holdout before | holdout now | total before | total now |
|---|---|---|---|---|
| 1,000 x 12 | 60 s | 5 s | 3.8 min | 3.4 min |
| 1,000 x 20 | 399 s | 23 s | 13.2 min | 8.1 min |

Shares and diversion identical (same fit). The finish took 154 / 363 s here vs 127 / 314 s in the first timing
(container-to-container spread ~15%). The engine is not an option for this step (panel orthants of 100-240 dims: the
engine is 5-58 nats off, ENGINE.md, T18). Cost: 2 containers, ~$0.05.

## Engine vs GHK at 12-20 per task (`engine_cpu.py`, `out_engine_cpu.json`)

Question: T27 had GHK needing 6-23x the engine's time for the same accuracy from d = 16 (random Ω, one core). Does
the engine beat per-task GHK inside the CPU fit at 16-20 products per task? Modal CPU, 4 cores (fit_cpu). Showcase
truth A, 200 respondents x 9 fit tasks (1,800 tasks), at the 1,000 x 20 fit's estimate; reference GHK M = 16,384.
Error = |log P - log P_ref| per task.

| per task | J = 12 | J = 16 | J = 20 |
|---|---|---|---|
| GHK M = 256: ms, median / p99 error | 0.058, 0.0011 / 0.0050 | 0.116, 0.0014 / 0.0074 | 0.161, 0.0019 / 0.0084 |
| GHK M = 1,024 | 0.224, 0.0002 / 0.0014 | 0.454, 0.0005 / 0.0025 | 0.497, 0.0006 / 0.0031 |
| engine smooth | 0.111, 0.0042 / 0.029 | 0.188, 0.0060 / 0.047 | 0.259, 0.0078 / 0.055 |
| engine order 2 | 0.096, 0.0049 / 0.029 | 0.156, 0.0071 / 0.045 | 0.198, 0.0093 / 0.052 |
| fit evaluation (LL + gradient): GHK 256 by autograd | 0.20 | 0.27 | 0.38 |
| engine smooth, central differences (45 calls) | 5.0 | 8.5 | 11.7 |

The engine is slower than GHK M = 256 and 4x less accurate at every size here, and the gap does not close with J.
GHK ran on 4 threads (torch), the engine on numpy, one thread (it is vectorized over rows but numpy's elementwise
work is single-threaded); the 4-process rerun below confirms it, and the gradient by finite differences makes a fit evaluation 25-30x GHK's. T27's
speed-up was against GHK at matched accuracy on a random Ω; on the product's covariance (tastes + brand / flavor /
pack shares) the engine is less accurate than GHK at 256 points, so there is no matched-accuracy saving to have.
Conclusion: the engine is not part of the CPU fit at any size we offer. Cost: 3 containers, ~$0.03.

### Rerun with the engine on 4 processes (`out_engine_cpu_4proc.json`)

Engine = `boaz/modal/orthant.py` at 96956e1 (pure numpy, vectorized over rows in chunks of 1,024): `order=2,
smooth=True` is the fast engine (v0.3.1 `resolution="smooth"`), `order=2` is v0.3.1 "highest". Rows split over 4
spawned processes (the container's 4 cores). GHK at M = 64 added for matched accuracy.

| per task, ms (median error) | J = 12 | J = 16 | J = 20 |
|---|---|---|---|
| GHK M = 64 | 0.018 (0.0040) | 0.026 (0.0040) | 0.037 (0.0047) |
| GHK M = 256 | 0.058 (0.0011) | 0.084 (0.0014) | 0.138 (0.0019) |
| engine smooth, 1 process | 0.124 (0.0042) | 0.176 (0.0060) | 0.237 (0.0078) |
| engine smooth, 4 processes | 0.067 (0.0042) | 0.070 (0.0060) | 0.126 (0.0078) |
| engine order 2, 4 processes | 0.058 (0.0049) | 0.059 (0.0071) | 0.080 (0.0093) |
| fit evaluation: GHK 256, autograd | 0.21 | 0.21 | 0.36 |
| fit evaluation: engine smooth 4 proc, central / forward differences | 3.0 / 1.5 | 3.1 / 1.6 | 5.7 / 2.9 |

4 processes give 1.9-2.5x (process overhead on 450 rows each). At matched accuracy GHK M = 64 is 2-4x faster than
the engine on 4 processes; at its own speed the engine is 2-4x less accurate than GHK M = 256. With finite-difference
gradients a fit evaluation is 8-16x GHK's. Conclusion unchanged. Cost: 3 more containers, ~$0.03.

Analytic engine score (considered 2026-11-10, not run): d threshold sub-calls at d−1 plus d(d−1)/2 Plackett
sub-calls at d−2 per gradient, i.e. ~80-210 engine calls at 12-20 per task, against 45 for central differences
over the fit's 22 free parameters. It pays only at small d (J = 4-6, where it was prototyped); here it would cost
more than the finite differences that already lose, and GHK is faster on values alone at matched accuracy.
