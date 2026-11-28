# T40 · Per-row MBC pattern probabilities at small k: engine vs OVUS vs GHK draws (2026-10-29)

**Question.** When each row has its own index (its menu's prices; likewise covariates or flexible margins), P(observed
pattern) is one k-dim orthant per row, and a shared simulator cannot be reused across rows. At small k, which
evaluator should score the rows: the engine (order 1 / 2), OVUS, or GHK at a practical draw count?

**Setup.** T39's PPL fit (N = 1,000, rep 0) on truths H1 / H3 at k = 6 / 8 / 12; 200 random menus per cell. Upper
s·η and correlation diag(s) C diag(s), s = 2y − 1, C the fitted within-menu total latent correlation. Reference:
GHK, scrambled Sobol 2^15 × 8 (T10; SE of log P ≤ 1.2e-4). Time: best of 3 after a warm-up, this box, one process.
Orders 1 / 2 run from the engine's reference build; "released" is the shipped compiled build (order 1).
GHK is T10's loop (5 rows per batch), not tuned for speed. `t40.py`, `out/t40.json`, `out/t40.log`. Local, $0.

**Results.** Median and max |Δlog P| (a likelihood's unit), µs per orthant:

| method | k = 6 (H1 / H3) | k = 8 | k = 12 | µs |
|---|---|---|---|---|
| engine order 1 (= released) | 0.018 / 0.019, max 0.18 | 0.017-0.029, max 0.28 | 0.041-0.065, max 1.0; one P ≤ 0 (H3) | 16-39 |
| engine order 2 | 0.002-0.003, max 0.04 | 0.002-0.009, max 0.09 | 0.007-0.013, max 0.51 | 62-126 |
| OVUS | 0.001-0.002, max 0.03 | 0.002, max 0.05 | 0.003-0.004, max 0.06 | 48-130 |
| GHK M = 256 | < 0.001, max < 0.005 | 0.001, max < 0.005 | 0.001-0.002, max 0.02 | 210-630 |
| GHK M = 1,024 | < 0.001 | < 0.001 | < 0.001, max 0.01 | 430-1,570 |

Median P: 0.045 (k = 6), 0.015-0.027 (k = 8), 0.001 (k = 12); smallest 5e-6.

**Reading.** (Corrected 2026-10-29: absolute error leads; the first reading said OVUS beat order 2 outright.)
- Absolute error, pts: order 2 has the smaller worst case in every cell (max |ΔP| 0.012-0.064 vs OVUS 0.033-0.076);
  OVUS has the smaller median (0.0004-0.007 vs 0.001-0.015) and the smaller log tails (max |Δlog P| 0.02-0.06 vs
  0.03-0.51). Mixed, not a loss.
- Order 1 (released) is 3-5x faster than OVUS with 5-20x larger median error and a max of 0.23-0.45 pts; one
  P ≤ 0 at k = 12 (true P ~1e-5).
- GHK at 256 draws is the most accurate practical option (max |ΔP| ≤ 0.017 pts, max |Δlog P| ≤ 0.02) at 0.2-0.6 ms
  per row (untuned loop).
- Timing is like for like: both sides are row-batched array code on CPU (engine in numpy, OVUS in torch). The
  shipped engine build is the same source compiled, and runs at the same speed (order 1: 18-39 µs from source,
  16-38 µs shipped). At equal speed, order 2 and OVUS split on accuracy; order 1 is the engine's speed case.
- Open: time to a target error (e.g. max |ΔP| ≤ 0.05 pts) for order 2, OVUS and GHK (draws chosen to the target).
- Use: absolute probabilities at k ≤ 12, engine order 2 (worst case ≤ 0.06 pts). Small P, ratios or likelihoods:
  GHK or OVUS.

## Time to a target error (2026-10-29; `t40_matched.py`, `out/t40_matched.log`)

The same 6 cells and 200 rows. GHK is row-batched (torch) with a per-row variable order (standardized limits
ascending) and one shared scrambled Sobol set; M is swept 16-4,096, and the worse of 2 scrambles is reported. One
thread for all methods. Max |ΔP| over 200 rows, pts / µs per row:

| method | max |ΔP| range (6 cells) | µs / row |
|---|---|---|
| engine order 0 | 0.71-1.76 | 8-14 |
| engine order 1 | 0.23-0.45 | 19-37 |
| engine order 2 | 0.012-0.064 | 60-125 |
| OVUS | 0.033-0.076 | 35-86 |
| GHK M = 16 | 0.21-0.37 | 8-21 |
| GHK M = 64 | 0.047-0.095 | 25-56 |
| GHK M = 128 | 0.026-0.080 | 44-98 |
| GHK M = 256 | 0.012-0.034 | 81-189 |
| GHK M = 512 | 0.007-0.012 | 155-359 |

- Target max ≤ 0.05 pts: fastest is OVUS in 2 cells (35, 83 µs), GHK M 64-256 in 3 (44-118 µs) and engine order
  2 in 1 (79 µs). All three are within about 2x of each other in every cell.
- Target max ≤ 0.01 pts: only GHK meets it (M 512-1,024, 155-450 µs).
- Looser targets: GHK at 16 draws is as fast as engine order 0-1 (8-21 vs 8-37 µs) with a smaller max error
  (0.21-0.37 vs 0.23-1.76 pts). In this test GHK matches or beats the engine at every target.
- Scope: per-row pattern probabilities at k = 6-12 under one shared correlation. The engine's T27 role
  (per-task MNP likelihood) is not tested here.

## Orthants only at k = 24 (2026-10-29; `t40_k24.py`, `out/t40_k24.log`)

No fit. 200 rows with each respondent's first menu from the T39 truth (own prices, pattern drawn from the truth),
correlation = the truth's within-menu total. H1 and H3. Median P about 3e-6 (smallest 3e-9), so absolute error is
uninformative (every method's max |ΔP| ≤ 0.09 pts); log error is the measure. Reference SE(log P) ≤ 4.4e-4.

| method | µs / row | median |Δlog P| (H1 / H3) | max |Δlog P| |
|---|---|---|---|
| engine order 0 | 32 | 0.30 / 0.35 | 1.36 / 2.43 |
| engine order 1 | 90 | 0.065 / 0.086 | 0.46 / 0.97 |
| engine order 2 | 300 | 0.010 / 0.020 | 0.10 / 0.30 |
| OVUS | 190 | 0.004 / 0.004 | 0.047 / 0.029 |
| GHK M = 32 | 73 | 0.070 / 0.049 | 0.21 / 0.16 |
| GHK M = 128 | 210 | 0.016 / 0.010 | 0.10 / 0.054 |
| GHK M = 512 | 820 | 0.005 / 0.003 | 0.022 / 0.020 |
| GHK M = 1,024 | 1,980 | 0.002 / 0.001 | 0.012 / 0.008 |

- OVUS is the best fixed-cost evaluator at k = 24: the smallest error of any method under 800 µs. GHK needs about
  512 draws (4x the time) to match it.
- Engine order 2 is dominated by OVUS here (slower and 2.5-5x worse median, 2-10x worse max). Order 1 is dominated
  by GHK at 32 draws (same speed, smaller error).
- No P ≤ 0 from any method (T21's order-1 zeros at d = 21 did not recur on these orthants).
- From k = 12 to 24 the ranking flips toward OVUS. At k ≤ 12, OVUS, GHK and order 2 tied at a 0.05-pt target, and
  only GHK reached 0.01 pts.

## Fast engine on the same orthants (2026-10-29)

`t40_fast.py`, log `out/t40_fast.log`. Same 6 cells (cached reference) plus the k = 24 rows (reference cached in
`out/k24.npz`). Single thread, best of 3, µs per row. Max |ΔP| in points over 200 rows; log error for k = 24.

| cell | order 2 max pts | fast engine max pts | OVUS max pts | order 2 / fast / OVUS µs |
|---|---|---|---|---|
| H1 k 6 | 0.034 | 0.033 | 0.044 | 60 / 61 / 35 |
| H1 k 8 | 0.064 | 0.065 | 0.076 | 78 / 86 / 52 |
| H1 k 12 | 0.012 | 0.014 | 0.033 | 126 / 139 / 84 |
| H3 k 6 | 0.039 | 0.036 | 0.060 | 58 / 60 / 36 |
| H3 k 8 | 0.038 | 0.033 | 0.063 | 77 / 83 / 48 |
| H3 k 12 | 0.020 | 0.020 | 0.041 | 123 / 139 / 87 |

| k = 24 | order 2 max / median log | fast engine max / median log | OVUS max / median log | µs |
|---|---|---|---|---|
| H1 | 0.098 / 0.010 | 0.102 / 0.012 | 0.047 / 0.004 | 304 / 366 / 184 |
| H3 | 0.295 / 0.020 | 0.294 / 0.019 | 0.029 / 0.004 | 300 / 373 / 183 |

- The fast engine ties order 2 everywhere (differences within ±0.005 pts max, ±0.001 log median) and is 2-20%
  slower. Order 2 with dup_corr = 0 is identical to default order 2: no pair reached the switch here.
- Fast engine at order 1 (increment only, no cross terms) is 4-10x worse than order 2 (max 0.16-0.30 pts; one
  P ≤ 0 at H3 k = 12), so the cross terms carry the accuracy, not the increment.
- Conclusion unchanged from the sections above: at k = 24 OVUS dominates both; at k 6-12 both beat OVUS on max
  |ΔP| and lose on median and on time. The fast engine's case remains smoothness near ρ = 1, which these
  correlations do not test.
