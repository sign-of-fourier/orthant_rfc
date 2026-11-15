# Compute-class timing (2026-11-10)

For conjoint docs/TIERS.md class bounds. The product's CBC fit path (panel GHK, diagonal tastes, brand / flavor /
pack error shares, 37 parameters, M = 1,024 on GPU, 256 on CPU), timed per likelihood + gradient evaluation, not as
full fits. `timing_app.py` (Modal, ephemeral), `cpu_local.py` (this box). Cost well under $1.

J = products per task (not shelf size: a 60-product shelf study usually shows 12-20 per task); d = T(J - 1), the
dimension of each respondent's orthant.

## Per evaluation (seconds)

| run | GPU | J | N | T | d | eval f32 | eval f64 | per-resp. grad | HB per 1,000 it | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| A | T4 | 12 | 500 | 12 | 132 | 0.78 | 1.82 | 1.8 | 1.6 | 0.8 |
| B | T4 | 20 | 1,000 | 12 | 228 | 4.9 | 10.0 | 9.9 | 2.3 | 1.0 |
| C | H100 | 20 | 1,000 | 12 | 228 | 0.56 | 0.70 | 0.7 | 1.3 | 4.6 |
| D | H100 | 60 | 1,000 | 12 | 708 | 6.0 | 9.6 | 9.2 | 1.9 | 8.3 |
| E | H100 | 60 | 3,000 | 12 | 708 | 16.9 | 27.0 | 26.8 | 2.0 | 9.6 |
| F | H100 | 60 | 2,500 | 15 | 885 | 26.8 | 43.9 | 43.2 | 2.4 | 10.9 |

- Scaling: eval ≈ 0.56 s x (N / 1,000) x (d / 228)^2 on an H100 (C -> D 10.8x vs 9.6 predicted; D -> E 2.8x vs 3).
- T4 vs H100 at the same problem (B vs C): 8.7x slower in float32, 14x in float64.

## Full-fit projection

fit ≈ (70-200) float32 evals + (30-100) float64 polish evals + sandwich (2 x 37 float64 evals + per-respondent
gradient) + 3 Genz-order rounds + HB 20,000 iterations + ~1 min container start.

Check: C projects to 2.4-4.4 min; the measured H100 fit at this size (2026-10-28) was 127-134 s. The low end is
right.

| run | projected fit | cost at ~$4/h H100, ~$0.60/h T4 |
|---|---|---|
| A (T4) | 5-8.5 min | ~$0.05-0.10 |
| B (T4) | 24-47 min | ~$0.25-0.50 |
| C (H100) | 2.4-4.4 min | ~$0.15-0.30 |
| D (H100) | 25-49 min | ~$1.70-3.30 |
| E (H100) | 70-140 min | ~$5-9 |
| F (H100) | 110-220 min one GPU; ~30-55 min on 4 (quarter of N = 10,000) | ~$7-15 |

## Findings

- **T4 is the wrong medium GPU:** about 10x slower than an H100 at 1/7 the price, so a T4 fit costs about the same
  or more and takes 10x longer; at A's size (12 per task, 500 respondents) a T4 takes 5-8.5 min, not "nearly
  instant". The H100 does A in about a minute plus start-up. Untested middle options: L4, A10G, A100.
- **The sandwich (standard errors) is 30-50% of every fit:** 74 float64 evaluations. A cheaper Hessian (analytic
  or fewer, batched evaluations) would cut every class.
- **A 60-on-screen task is the expensive case,** d^2 grows with products per task and tasks per respondent. A
  60-product shelf shown 12 per task (T41) fits in 6-8.5 min on an H100.

## This box's CPU (2 cores, float64, M = 256, 300 MB batches)

| run | J | N | T | eval | projected fit |
|---|---|---|---|---|---|
| cpu_a | 12 | 300 | 12 | 6.9 s | 20-43 min |
| cpu_b | 12 | 1,000 | 12 | 19.9 s | 1-2 h |
| cpu_c | 20 | 1,000 | 12 | 521 s | 1-2 days (26x cpu_b where d^2 predicts 3x: likely memory pressure under the 1.4 GB cap; not investigated) |

Reference full fits on this CPU (T44): the 20-product showcase design (12 per task, 9 fit tasks) took 3.7 min at
N = 100 and 3-7.5 min at N = 200.

- **"A real problem in a few minutes on CPU" does not hold with the current fit:** a few minutes is about 12 per task
  and up to ~200 respondents; 300 respondents is 20-40 min, 1,000 is 1-2 h. An H100 does 1,000 in a few minutes.
- The per-task likelihood (one (J - 1)-dimensional orthant per task instead of one T(J - 1)-dimensional orthant per
  respondent) with the engine (orthant_rfc T27: 6-23x faster than GHK at matched accuracy from d = 16) is the
  candidate to make medium a CPU class: at 12 per task each orthant is 11-dimensional instead of 132.

## Shelf sizes past 60 on one H100 (2026-11-14; `scale_j.py`, `scale_j.json`)

The product's CBC likelihood + gradient (premium settings: diagonal tastes, error shares brand / flavor / pack,
1,024 draws, float32), N = 2,000, 15 tasks, synthetic choices. Fit time is an estimate: T41's measured fit (6-9 min,
72-product world, 12 per task) times the ratio of evaluation times; standard errors and HB add a few minutes.

| shelf | products per task | likelihood | s per evaluation | vs T41 | fit estimate, 1 H100 | GPU memory |
|---|---|---|---|---|---|---|
| 72 (T41 shape) | 12 | panel | 0.68 | 1.0 | 6-9 min (measured) | 4.7 GB |
| 200 | 12 | panel | 1.03 | 1.5 | 9-14 min | 4.7 GB |
| 200 | 30 | panel | 4.6 | 6.7 | 40-61 min | 7.1 GB |
| 200 | 60 | panel | 25.5 | 37 | 3.7-5.6 h (past the 2 h job limit) | 11.8 GB |
| 200 | 60 | per task | 1.4 | 2.1 | 12-19 min | 5.4 GB |

- Shelf size is nearly free; products per task drives cost (one orthant per respondent of 15 x J dimensions).
- A full-shelf display of 60 products with the panel likelihood (the one that pins taste spreads) does not fit one
  H100 in 2 hours; compute, not memory, is the limit. Split by respondent over 4 or 8 H100s (not built), about
  1-1.5 h or 30-45 min if the split scales near-linearly (not measured).
- The per-task likelihood runs 60 per task in 12-19 min but pins taste spreads poorly (orthant_rfc T50).

### Split over 4 and 8 H100s (2026-11-14; `scale_j.py::multi`, `scale_j_multi.json`)

conjoint `mnp.MultiPanelLik` (spec.n_gpu): respondents split over the GPUs of one machine, one process per GPU,
only theta and (log-likelihood, gradient) cross. Shelf 200, 60 per task, panel; log-likelihood identical on 1 / 4 / 8.

| GPUs | s per evaluation | speedup | fit estimate |
|---|---|---|---|
| 1 H100 | 26.6 | 1.0 | 3.7-5.6 h (over the 2 h limit) |
| 4 H100 | 7.2 | 3.7 | 61-91 min |
| 8 H100 | 3.5 | 7.5 | 30-45 min |

Threads instead of processes gave 2.3x / 1.7x (1.8x / 1.6x with 16 / 32 CPUs): the GHK loop's small kernel
launches queued on the shared interpreter lock. A first threaded call also hit torch's lazy CUDA linear-algebra
load ("lazy wrapper should be called at most once"); warmed serially in MultiPanelLik.

### End-to-end fit on 8 H100s (2026-11-14; `scale_j.py::fit8`, `scale_j_fit8.json`)

The product's `run()` with n_gpu=8, shelf 200, 60 per task, panel, N = 2000 x 15 tasks, diagonal tastes + shares on
brand / flavor / pack. One job, 93.8 min wall (under the 2 h limit), about $52 of Modal time at 8 x H100.

| stage | time |
|---|---|
| logit start | 0.2 min |
| float32 fit (239 iterations, 4 order rounds, converged) | 24.2 min, LL -103,578.8 |
| float64 finish (200-iteration cap reached) | 61.3 min, LL -103,568.5 (+10.3) |
| ranges (Hessian) | 6.5 min |
| posterior tastes | 0.8 min |
| HB logit | 0.4 min |

- The float32 fit landed inside the 30-45 min estimate. The float64 finish took two thirds of the job for +10 nats
  of 103,569, and hit its cap, so the fit is flagged not converged.
- The data were simulated with independent (Gumbel) errors, so the error shares have nothing to find; pack taking
  0.9996 sits at a limit (warned). A timing run, not a recovery test.

### Newton finish vs float64 polish after a converged float32 fit (2026-11-15; `newton_check.py`, `newton_check.json`)

One H100, T41 shape (shelf 72, 12 per task, N = 2000 x 15, panel, diagonal + shares; independent errors as in the
8 H100 run). From the same float32 answer (4.5 min, 158 iterations, converged):

| finish | time incl. curvature | float64 LL | notes |
|---|---|---|---|
| Newton (conjoint run.py change) | 1.8 min | -58,956.98 | 3 steps, 3 evaluations, converged; curvature computed twice |
| L-BFGS polish (old path) | 4.0 min (3.1 polish + 0.9 curvature) | -58,957.20 | 194 iterations |

- Newton ends 0.22 LL higher than the polish, in 3 evaluations instead of 194. Whole fit 6.3 vs 8.5 min here.
- Estimates agree within 0.28 SE (largest gap); ranges agree within 2% for most entries, but the widest ratio is
  1.70 (Newton's range wider) on a loosely pinned entry: on these data (no switching to find) the shares sit on a
  flat ridge, and ranges there depend on where along it a fit stops, either way.
- At shelf 200 / 60 per task the polish was 61 of 94 min; the expected saving there is the polish less one extra
  curvature pass (~6.5 min). Not measured at that size.
- Cost about $0.75 (max $2.75 by the 40 min timeout).
