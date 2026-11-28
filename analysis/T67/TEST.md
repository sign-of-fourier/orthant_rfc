# T67: fit a multinomial probit with the analytic engine score, as the problem grows

Registered 2026-11-27 (requested by the user). Stylized first; near-1 and negative correlations come later.

## Why

Every engine fit so far (T27, T36, T46) differentiated the engine's value by finite differences. The score
then carries the error in the slope of an approximate probability. The analytic score instead uses the exact
identity for the derivative of an orthant probability (Plackett) and evaluates only the conditional
sub-probabilities with the engine. T46 considered it and set it aside on cost (d + d(d−1)/2 sub-calls), without
running it. A local check (2026-11-27, boaz/modal prototypes) found it about 7x closer to GHK than finite
differences at J = 6, and on one J = 5 dataset its BHHH fit landed 0.028 SE from the GHK MLE in 6.6 s.

## Design

- MNP, J alternatives, 3 attributes, error covariance on alternatives 2..J: 0.4 equicorrelated, one pair at r12,
  scales 1 to 1.4. Estimated in that structure: b, rho, r12, log scales 2..d (scale fixed by the first). One seed
  per case. (Revised 2026-11-27 before any valid result: a fully free Cholesky was weakly identified at these N,
  the GHK MLE ran to a singular covariance, and both BHHH fits stalled; runs 1-2 archived in out/.)
- Grid (J, r12, N): (5, 0.5, 1000), (8, 0.5, 1000), (12, 0.5, 2000), (20, 0.5, 2000), (12, 0.7, 2000).
- GHK: torch, randomized QMC M = 1,024, autograd gradient, L-BFGS-B from the start (truth + 0.1 noise), 8 threads.
- Reference: GHK at M = 4,096, L-BFGS-B from the GHK fit; SEs from its outer-product information.
- Analytic (engine score: order 2, smooth, no pair conditioning; 8 processes): (a) one-step distance of its root
  from the reference, (b) its root by Levenberg-Marquardt-damped BHHH from the reference (stop at decrement 1e-6),
  (c) the same from the start (stop 1e-3), for time.
- Modal CPU, 8 cores, one container per case.

## Criteria (set before the run)

- **Pass** at a size: analytic estimate within 0.1 SE (max over parameters) of the reference.
- Time is reported (analytic vs GHK wall time and per-evaluation), not a pass criterion for this stylized step.

## Results

Pending.
