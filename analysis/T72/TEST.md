# T72 (stylized): T71's product line with the uncertainty from a conjoint fit (2026-11-28)

Requested by the user (reframe of T71's made-up shocks). Not committed. Script `t72.py` (imports T71's optimizer, arms
and reference), results `out/summary.md`, `out/results.csv`.

## Design
d products on a 2-D attribute map (sweetness, price tier). Conjoint fit: 3 segments, quadratic ideal-point
part-worths on [1, x1, x2, x1^2, x2^2, x1 x2], path-size logit with an outside option (plain logit's IIA rewarded
stacking clones on one spot: the first tiny run put all 16 products together). Forecast sales s_i(x); forecast error
N(0, G V G' + (0.15 s_i)^2) with G = ds/dbeta (delta method) and V a block-diagonal part-worth posterior covariance.
Maximize sum margin(x2) s_i s.t. P(every SKU clears the velocity hurdle) >= 0.90. Hurdle ~0.5 x the smallest SKU's
sales at the unconstrained optimum. Sigma: ~60% of correlations negative (cannibalization, min -0.6), max 0.95-0.98:
frustrated negatives plus near-duplicates, the engine's weaker ground. T71's arms minus Plackett and MC. 3 starts.

## Result
| d | engine highest | engine high | OVUS | GHK-256 | GHK-1024 |
|---|---|---|---|---|---|
| 16 | 1.1 s, P 0.904 | 0.6 s, P 0.912 | **0.7 s, P 0.902** | 1.2 s, P 0.899 | 3.8 s, P 0.900 |
| 32 | **6.4 s, P 0.905** | 2.8 s, P 0.916 | 7.8 s, P 0.900 (min 0.896) | 8.6 s, P 0.894 | 22.4 s, P 0.900 |
| 48 | **55 s, P 0.902, 3/3 feasible** | 8.6 s, P 0.922 | 35 s, P 0.872, 0/3 | 33 s, P 0.879, 0/3 | 76 s, P 0.894, 0/3 |

(median time, mean reference P of the final design.)

- d = 48: engine highest is the only evaluator whose 90% plan delivers 90% (0.901-0.904 on every start). GHK-1024
  delivers 0.888-0.898, GHK-256 0.876-0.882, OVUS 0.857-0.882, smooth 0.821-0.849. The optimizer moves to designs where
  the evaluator overstates P (optimizer's curse on fixed QMC points or on a biased approximation).
- engine high / low are conservative at every d (P 0.91-0.93): feasible but 0.3-0.4% of contribution given up.
- d = 16: OVUS best. d = 32: highest ~ OVUS on time, OVUS misses on one start; 3.5x faster than GHK-1024.
- engine smooth: optimistic and slow on this Sigma (no near-1 handling); do not use here.
- 3 starts per d: indicative, no CIs.

## d = 48 rerun at 90% (10 starts, 2026-11-28)
`python t72.py rerun48`, `python biz.py rerun48` -> `out/rerun48/` (smooth dropped, GHK-4096 added). Engine highest
delivers 9.7% risk vs 10% signed off (0/10 starts miss by > 0.5 pt, 58 s); GHK-4096 10.1% (281 s); GHK-1024 10.4%
(3/10 miss, 79 s); GHK-256 12.2% (10/10); OVUS 12.5% (7/10); engine low/high safe but conservative (7-8%).

## d = 48 at 95%, with independence and conditioned draws (10 starts, 2026-11-29)
`python t72.py rerun95`, `python biz.py rerun95` -> `out/rerun95/`. Hurdle unchanged, target P(all clear) >= 0.95.
New arms: independence (product of marginals) and conditioned part-worth draws (fixed scrambled Sobol over the 18
part-worths, launch noise integrated exactly: P = mean prod_i Phi((s_i - h - g_i beta) / (c s_i)); smooth, unbiased
under the forecast model).

| method | time (median) | chance any SKU delisted (mean, worst) | misses by > 0.5 pt | hit 200-iter cap | contribution |
|---|---|---|---|---|---|
| independence | 5 s | 3.6%, 3.7% | 0 / 10 | 0 | 120.51 |
| engine high | 12 s | 3.8%, 4.0% | 0 / 10 | 1 | 120.54 |
| engine low | 14 s | 3.9%, 4.3% | 0 / 10 | 6 | 120.56 |
| draws-1024, conditioned | 38 s | 4.8%, 4.8% | 0 / 10 | 0 | 120.83 |
| draws-4096, conditioned | 117 s | 5.0%, 5.0% | 0 / 10 | 0 | 120.89 |
| GHK-1024 | 73 s | 5.4%, 5.8% | 4 / 10 | 1 | 120.99 |
| engine highest | 54 s | 6.2%, 14.4% | 4 / 10 | 5 | 120.93 |
| OVUS | 33 s | 7.7%, 10.3% | 8 / 10 | 10 | 121.29 |

- Conditioned draws: the only arm on target every start without being conservative.
- Engine highest misses only where SLSQP hits the cap: at its own final plan it reports the shortfall (e.g. 0.924 vs
  true 0.925), so it is non-convergence, not overclaim. A line scan at that plan (steps 5e-6, 20x below the FD step)
  shows P linear with constant increments for low/high/highest/OVUS: no kinks; max |corr| 0.88, below the engine's
  0.97/0.99 switches.
- Independence ≈ engine high (safe, ~0.3 contribution given up): as in T11/T13, correlation barely changes the plan.

### Staged (warm-started) optimization, 3 starts (`python stage95.py` -> `out/stage95/`)
| start | high > highest | highest from scratch | draws-1024 from scratch | draws 256 > 1024 |
|---|---|---|---|---|
| 0 | 21 s, P 0.954 | 64 s, 0.925 (cap) | 45 s, 0.952 | 41 s, 0.952 |
| 1 | 19 s, 0.954 | 35 s, 0.953 | 48 s, 0.952 | 278 s (cap), 0.952 |
| 2 | 49 s, 0.953 | 22 s, 0.952 | 40 s, 0.952 | 34 s, 0.952 |

- Staging fixes highest's reliability (3/3 on target, no cap); time saving inconsistent (median 21 s vs draws 45 s,
  3 starts: indicative). Contribution within 0.03 of draws. Low > high > highest adds time and once a worse plan
  (120.46). Staging hurts draws (one 278 s cap).

### Verdict
T72 is not an engine showcase: the part-worths can be drawn up front, and conditioned draws match the engine on safety
and contribution at 95%. The engine's 90% edge was over GHK and OVUS, not over the strong draws arm. Carry forward:
warm start high > highest for joint designs (T74).

## T72b: correlated launch shocks and a large posterior (K = 3,000), 95%, analytic gradients (2026-11-29)
Same product line, d = 48, target P(every SKU clears its hurdle) >= 0.95, 10 SLSQP starts per config. Every arm now
gets exact gradients of its own P instead of finite differences. Two changes take away the draws' T72 advantage:
- **Correlated launch shocks:** the launch noise has a correlated part (strength 0.3 / 0.6 / 0.85). The draws can no
  longer integrate it exactly. They draw the part-worths and the shock factor together (66 Sobol dims) and integrate
  only the independent nugget exactly.
- **hb500:** 500 HB posterior draws over the part-worths (K = 3,000), not an 18-parameter normal. Two draws arms:
  part-worth draws ("full"), and draws of a 48-dim Cholesky factor of the forecast covariance ("chol").

Engine arm: warm start high > highest (carried forward from the staged run above), on an unreleased build of the
engine that has analytic gradients. Reference P by GHK at 2^15. A miss means reference P < 0.9485.

| config | engine high > highest: time median (max), misses, P mean (min) | best draws arm |
|---|---|---|
| shock 0.3 | 12 s (20), 0/10, 0.954 (0.952) | draws-1024: 7 s, 10/10 miss, P 0.943. draws-4096: 16 s, 10/10 miss, P 0.945 |
| shock 0.6 | 13 s (25), 0/10, 0.954 (0.952) | draws-1024: 8 s, 10/10 miss, P 0.938. draws-4096: 16 s, 10/10 miss, P 0.943. draws-16384 (3 starts): 20-31 s, P 0.947-0.948, still short |
| shock 0.85 | 15 s (23), 0/10, 0.957 (0.954) | draws-1024: 8 s, 10/10 miss, P 0.933. draws-4096: 16 s, 10/10 miss, P 0.941 |
| hb500 (K = 3,000) | 12 s (14), 0/10, 0.953 (0.952) | draws-4096 full: 22 s (38), 0/10 miss, P 0.950. Cholesky draws (1024 / 4096): 10/10 miss, P 0.937 / 0.946 |

- **Why the draws miss:** every draws arm reports exactly 0.950 at its final plan. SLSQP exploits the fixed draw set
  (optimizer's curse), so true P comes out 0.005-0.017 short. The shortfall grows with shock strength, and quadrupling
  the draws to 16,384 still leaves it about 0.002 short.
- **Engine:** delivers the 95% on all 40 starts, at 12-15 s median, and is conservative by 0.003-0.007. That margin
  costs contribution: about 0.2-0.45 below the draws arms at the shocks, and 0.07 below draws-4096 full at hb500
  (119.99 vs 120.06). Part of the draws' extra contribution is the overclaim itself.
- Engine highest from a cold start: 15-23 s, with 3 misses in 40 starts. One of them (shock 0.6, P 0.851) came from a
  start that ran through many near-duplicate evaluations, which this gradient build does not yet handle the way the
  released engine does. Keep the warm start.

### Verdict
**WIN (narrow): the first engine win in the stylized series.** Scope: this product line, d = 48, 95% target, shock
strengths 0.3-0.85, and K = 3,000 from 500 HB draws. With correlated shocks, no draws arm reached 95% at any draw count
tested (up to 16,384), while the engine reached it on every start in 12-15 s. With the large HB posterior, the engine
matched the only safe draws arm (part-worth draws-4096) in about half the time (12 s vs 22 s median).

The engine's own P at its final plans was 0.950 and the reference P was 0.953-0.957. That is evaluator bias on the
safe side, not the optimizer stopping short; it matches T72, where engine high and low were conservative at every d.
The draws show the same own-vs-reference gap in the other direction (overclaim). One seed per design; no CIs.

Not tested: how far this extends across K, d and the number of systematic shocks.
