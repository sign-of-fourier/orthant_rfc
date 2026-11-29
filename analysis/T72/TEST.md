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
