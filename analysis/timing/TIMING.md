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
