# T74 (stylized): choose the next 32 recipes jointly to maximize q-PI (2026-11-29)

Requested by the user (joint batch design; the engine's supposed structural niche: each candidate batch is a fresh
32-dim orthant, no draws up front over a continuous space). Not committed. Script `t74.py`, results `out/results.csv`,
`out/summary.md`, log `out/run.log`. GP (RBF, 6-D, 300 tested recipes); q-PI = P(at least one of 32 beats the
bestseller by delta); L-BFGS-B over all 192 coordinates, batched forward differences; reference GHK 2^15. Start
target q-PI 0.03 (0.30 saturated: optimum ~0.95, every arm equal). 3 seeds, 100 iterations max.

## Probe (before the run)
Optimized batches contain clusters of near-duplicate recipes (corr 0.92-0.95, standardized limits ~0.9-1.2).
At GHK-optimized batches: engine high/highest overclaim q-PI by 0.02-0.09, low by up to 0.29; OVUS within
0.003-0.019. An unreleased engine variant cuts the engine's error to 0.007-0.023: ties OVUS, does not beat it.

## Result (3 seeds)
| arm | time (median) | iters | stop | true q-PI (mean) | gap to best | overclaim mean, max |
|---|---|---|---|---|---|---|
| GHK-1024 fixed | 41 s | 100 | cap | **0.290** | 0.000 | +0.024, +0.029 |
| draws 4096, temp 0.05 | 30 s | 100 | cap | 0.286 | 0.004 | +0.032, +0.039 |
| GHK-256 fixed | 14 s | 100 | cap | 0.273 | 0.017 | +0.059, +0.079 |
| unreleased engine variant | 13 s | 27 | line search | 0.257 | 0.033 | +0.041, +0.062 |
| draws 1024, temp 0.05 | 15 s | 100 | cap | 0.255 | 0.035 | +0.068, +0.077 |
| OVUS | 4 s | 15 | line search | 0.245 | 0.045 | +0.021, +0.031 |
| engine highest | 12 s | 18 | line search | 0.239 | 0.051 | +0.036, +0.064 |
| engine high | 6 s | 20 | line search | 0.230 | 0.060 | +0.076, +0.088 |
| engine high > highest | 14 s | 2 | line search | 0.229 | 0.061 | +0.033, +0.044 |
| draws 4096 (BoTorch default temp 1e-3) | 45 s | 100 | | 0.175 | 0.115 | +0.007, +0.011 |
| draws 1024 (BoTorch default) | 1 s | 4 | | 0.031 | 0.259 | +0.002 |

- Every analytic arm (engine, OVUS, unreleased variant) stops early with an abnormal line search: its surface has jumps
  (engine: near-duplicate switch at |r| >= 0.97, which the clusters reach; OVUS: limit-based variable order). GHK with fixed points and fixed order is smooth and keeps improving.
- Seed 0 check: engine "smooth" (no switches) runs to the cap: true 0.387 in 21 s (GHK-1024 0.402 in 41 s) but
  overclaims +0.065; high/highest with dup_corr=0 also run on but overclaim +0.22-0.24.
- BoTorch's default temperature has no gradient at low q-PI under FD (BoTorch itself uses autograd, which is
  not tested here); a tuned temperature fixes it.

## Verdict
KILL for the engine as showcase. Joint batch search drives batches into clusters of near-duplicates, the engine's
weak ground: it either jumps (switches -> optimizer stalls) or overclaims (switch-free modes). Best: GHK-1024 fixed,
then tempered draws-4096. Open engine problem: accurate, smooth handling of nested clusters (near-duplicates
inside weakly linked groups).

## Follow-up: would an OVUS/engine hybrid fix this? (analysis only, 2026-11-29, no new runs)
No. T74 was lost on smoothness, not accuracy.
- On the optimized clusters OVUS is already as accurate as GHK-1024: it overclaims +0.021 against GHK's +0.024. Routing those batches to OVUS adds no accuracy.
- OVUS lost because it stopped at a line-search failure after 15 iterations. Its limit-based variable order changes from call to call, and every change is a small jump. The engine has the same problem at its near-duplicate switch.
- A switch hybrid adds a third jump: the router boundary. The optimizer pushes batches into clusters, so it would cross that boundary constantly.

Candidate that might work (untested): a smooth OVUS, with the variable order frozen (set from the start batch, refreshed only between restarts) and analytic gradients. It keeps OVUS's cluster accuracy and its speed, without the jumps, which is what makes fixed-order GHK smooth. That would be an OVUS win, not an engine win. For the engine, the open problem above still stands.
