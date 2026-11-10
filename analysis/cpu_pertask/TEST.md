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
