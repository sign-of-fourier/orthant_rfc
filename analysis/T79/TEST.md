# T79 · Shown-set size at fixed sample: probit vs HB-MNL on near-twin diversion

Scoped with the user 2026-12-10: does the probit's edge over HB logit grow when each CBC task shows a larger
subset of a fixed 60-SKU pool, with the sample fixed? User chose 10 and 20 shown (60 shown = T31, reused).

- **World.** T29 / T31: 60 dunnhumby soft-drink SKUs + none, stress truth (variance shares mfr .25 / sub .02 /
  cell .23 / product .50; cell = manufacturer x sub-commodity x size band = near-twins). N = 1,000, T = 12, prices
  base x {0.8 ... 1.2}. Each task shows k SKUs at random plus none. k = 60: T31's full-shelf fits (stress, reps 0-2).
- **Fits.** Ours: T31's per-task composite probit, each choice an orthant over the k shown others (checked equal to
  T31's likelihood when all 60 are shown). HB-MNL: T29's sampler, 20,000 iterations, shared jump size, unshown SKUs
  out of the choice set.
- **Metric.** Full 60-SKU shelf at base prices; remove each SKU and measure where its share goes, vs the truth
  (200k-draw first-choice simulation). Near-twin diversion = share of the removed SKU going to its cell-mates
  (59 SKUs have one; truth mean 13.3%, range 1.9-28.5%). Absolute error in points; 95% CI by bootstrap over
  SKU x rep (177 per k).
- **Cost.** Maximum $11.10 (6 H100 fits x 25 min cap, 6 T4 HB x 20 min cap). Actual: H100 0.7-1.2 min at k = 10,
  2.8-3.9 min at k = 20; HB 1.4-1.5 min each; about $1.

## Results (2026-12-10, `t79.py score --k 10,20,60`, out/summary.json)

| shown per task | near-twin diversion error, ours | HB logit | HB - ours, 95% CI | all-pair error ours / HB |
|---|---|---|---|---|
| 10 of 60 | 5.3 pts | 7.0 | +1.7 [+1.1, +2.4] | 0.63 / 0.69 |
| 20 of 60 | 3.8 | 7.2 | +3.3 [+2.6, +4.0] | 0.49 / 0.76 |
| 60 of 60 (T31 fits) | 7.5 | 8.3 | +0.7 [-0.7, +2.1] | 0.82 / 0.93 |

- Ours beats HB logit on near-twin diversion at 10 and 20 shown, and the edge doubles from 10 to 20.
  HB's error barely moves with set size (7.0, 7.2, 8.3); ours falls from 10 to 20.
- At 60 shown the edge is small and the CI crosses zero, because our error rises to 7.5. That is
  unexpected: more products per task should not make our fit worse. T31 notes per-task fits at J = 60 drift
  along flat directions (mean vs taste sd) and two rep-0 fits hit the iteration cap; whether the J = 60 fits are
  under-converged on diversion is not checked. Check before reading 60 as a real reversal.
- Three reps per k, one truth (our probit generator with near-twin errors); a mixed-logit truth not run.

## 60-shown convergence check (2026-12-11, `t79.py refit60`)

- First attempt (tolerance 1e-12, 3,000 iterations): all three fits hit the 30-min cap with nothing returned
  (the function saves only at the end). Spent the stated maximum, $5.90. Lesson: cap refits by iterations.
- Second (300 more iterations from the saved T31 theta, 4.5 min each, about $0.90): near-twin diversion error
  7.54 -> 7.41 pts, HB - ours 0.84 [-0.59, 2.18]; likelihood within 1 nat (fresh GHK draw pattern). The T31 J = 60
  fits are converged for diversion; the 60-of-60 result stands as measured.

## 100 choose 60 (2026-12-11, `w100.py`, `t79.py fit/score --world w100 --k 60`)

- World: T25's construction with the top 100 soft-drink SKUs (occasions 155-2,771; T25 kept 60), decision-1
  clusters (15 / 61 stores; T29 used the 53-store cluster, here the 61-store one), LC-MNL K = 10 refitted,
  truth as T29 (none calibrated to 15.0%, stress variance shares). 92 of 100 SKUs have a near-twin; truth
  near-twin diversion mean 14.9% (1.5-29.1%).
- Fits: 60 of 100 shown per task, N 1,000 x 12, 3 reps. Probit 15.2-15.7 min on an H100, all three at the
  1,000-iteration cap (the 60-of-60 check says more iterations do not move diversion); HB 1.5 min on a T4.
  Cost about $3.10 (max $5.53).

| shown / pool | near-twin diversion error, ours | HB logit | HB - ours, 95% CI | all-pair ours / HB |
|---|---|---|---|---|
| 10 / 60 | 5.3 pts | 7.0 | +1.7 [+1.1, +2.4] | 0.63 / 0.69 |
| 20 / 60 | 3.8 | 7.2 | +3.3 [+2.6, +4.0] | 0.49 / 0.76 |
| 60 / 100 | 7.8 | 9.0 | +1.2 [+0.1, +2.3] | 0.49 / 0.59 |
| 60 / 60 (T31 fits, continued) | 7.4 | 8.3 | +0.8 [-0.6, +2.2] | 0.83 / 0.93 |

- Ours is ahead in every cell; the edge is clear at 10, 20 and 60 of 100, and largest at 20 of 60.
- At 60 shown both models' errors are higher (ours 7.4-7.8 vs 3.8 at 20 shown). More products per task means
  fewer tasks without any given product, so less direct switching evidence; the per-task probit at 60
  dimensions is also a harder computation (GHK at 1,024 points). Which of the two drives our error up is not
  separated.
- With the shown count fixed at 60, the bigger pool (100) gives a larger, CI-clear edge (+1.2) than the full
  60-SKU shelf (+0.8, crosses 0): consistent with "larger pools favour ours", from one pair of cells.
- T79 total spend about $10.90.

## Same number shown, bigger pool (2026-12-11, `t79.py fit/score --world w100 --k 10,20`)

User's correction: compare pools only at the same number shown (60 of 60 is not of interest). Probit 1.4 min
(k = 10) and 3.9-4.0 min (k = 20) on an H100, all at the 1,000-iteration cap; HB 1.5-1.9 min on a T4. About $1.15
(max $5.13). At 10 of 100, rep 2's fit gives 3 SKUs zero share (appeals drift to -14 .. -39 with large taste sds:
too few choices per SKU); those SKUs are excluded for both models.

| shown | pool 60: ours / HB, HB - ours | pool 100: ours / HB, HB - ours |
|---|---|---|
| 10 | 5.3 / 7.0, +1.7 [+1.1, +2.4] | 7.0 / 8.4, +1.4 [+0.5, +2.3] |
| 20 | 3.8 / 7.2, +3.3 [+2.6, +4.0] | 6.8 / 8.5, +1.7 [+0.5, +2.7] |

- At a fixed number shown and a fixed sample, the bigger pool does not widen the edge; at 20 shown it halves.
  Ours is still ahead in every cell.
- Both models get worse with the bigger pool, ours more. With 1,000 x 12 fixed, each SKU is shown half as often
  in a 100 pool, and our model has more to estimate per SKU (appeal, taste spread, shared errors); the 10-of-100
  fits show the strain. All-pair error at 10 of 100: HB better (0.52 vs 0.60).
- The pools are also different worlds (100-SKU truth refitted from the data; near-twin diversion 14.9% vs 13.3%).
- Not tested: whether a bigger sample restores the edge at pool 100 (the likely lever: choices per SKU).
- T79 total spend about $12.
