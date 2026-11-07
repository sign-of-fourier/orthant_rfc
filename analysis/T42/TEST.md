# T42 · Shelf shares at large J: GHK vs the engine vs shared-draw simulation (2026-11-07)

## Why

The product's Simulator computes shelf shares by GHK (1,024 Sobol draws per orthant, one orthant of dimension J per
product, 201 parameter rows for 95% ranges). On a 60-product, 2,000-respondent fit (T41 survey 0, production fit
d6c2c84cdb4a) shares, drops and head-to-head all time out at nginx's 120 s. Question (user, 2026-11-07): is this a
case where the engine beats GHK as d grows, or does shared-draw simulation solve it? GPU changes the trade-off.

## Setup (`t42.py`, `divref.py`, `out/J*.json`)

- Fitted model at its point estimate; shelves of the first J of the 60 T41 shelf products in a fixed random order
  (J = 10, 20, 40, 60; + none, so orthant dimension d = J).
- Shares: reference GHK with 4 independently scrambled Sobol sets of 16,384 (65,536); its max SE 0.01 points.
- Drop (product 0 off; its share 3.9% / 2.3% / 1.5% at J = 20 / 40 / 60): diversion TV against 2,000,000
  shared-draw shoppers (exact sampling from the model, common draws; TV noise 0.006 / 0.010 / 0.015).
- Arms: GHK 1,024 (today), engine order 0 / 1 / fast (order 2, smooth; v0.3.1 `resolution="smooth"`), shared-draw
  simulation of 100,000 shoppers (drop on the same shoppers). CPU, 2 threads, one shelf at the point estimate.

## Results

| J | arm | seconds | share error max / mean (points) | raw sum | drop TV vs exact |
|---|---|---|---|---|---|
| 20 | GHK 1,024 | 0.046 | 0.06 / 0.015 | 1.003 | 0.046 |
| 20 | engine fast | 0.010 | 0.10 / 0.038 | 0.995 | 0.021 |
| 20 | engine order 1 | 0.002 | 0.75 / 0.13 | 0.980 | 0.076 |
| 20 | simulation 100k | 0.051 | 0.16 / 0.046 | 1 | 0.016 |
| 40 | GHK 1,024 | 0.19 | 0.10 / 0.026 | 1.006 | 0.316 |
| 40 | engine fast | 0.034 | 0.12 / 0.037 | 0.980 | 0.048 |
| 40 | engine order 1 | 0.013 | 1.09 / 0.11 | 0.966 | 0.085 |
| 40 | simulation 100k | 0.10 | 0.13 / 0.039 | 1 | 0.061 |
| 60 | GHK 1,024 | 0.43 | 0.09 / 0.030 | 1.009 | 0.774 |
| 60 | engine fast | 0.11 | 0.12 / 0.035 | 0.964 | 0.109 |
| 60 | engine order 1 | 0.026 | 1.31 / 0.10 | 0.961 | 0.110 |
| 60 | simulation 100k | 0.15 | 0.10 / 0.030 | 1 | 0.071 |
| 60 | simulation 2M (the reference) | 4 (both shelves) | | 1 | 0.015 (its noise) |

Order 0 tracks order 1 (max share error 0.6-1.4 points). Plain order 2 (v0.3.1 "highest"; `o2.py`, added after
the user asked) ties the fast engine: J = 20 / 40 / 60 share error max 0.09 / 0.12 / 0.12, mean 0.04 / 0.04 / 0.03
points, raw sum 0.992 / 0.974 / 0.957, drop TV 0.023 / 0.048 / 0.111, 0.008 / 0.028 / 0.084 s; identical with
dup_corr = 0 (no near-copy pairs here, the switch never fires). GHK at 65,536 draws: drop TV 0.009 / 0.028 / 0.064.

- **Shares:** GHK 1,024, the fast engine and 100k shoppers are equally accurate on average (mean error 0.03-0.04
  points at J = 60). The fast engine is 4-5x faster than GHK at every J (not a growing gap here), but its raw shares
  drift low as d grows (sum 0.999 -> 0.964), a bias that normalising hides. Orders 0 and 1 miss by over a point at
  large J: the block (brand / flavor / pack) structure the docstring warns about.
- **Where buyers go (the drop):** today's GHK 1,024 is unusable at large J: 32% of a dropped product's buyers
  misplaced at J = 40, 77% at J = 60. Diversion divides a difference of two noisy shares by a small share, and GHK's
  draws are not common across the two shelves (the dimension changes). The fast engine is deterministic but biased:
  11% misplaced at J = 60. Simulation's error is pure sampling noise and shrinks with shoppers: 7% at 100k, about
  1.5% at 2M, which takes 4 s on the CPU for both shelves.
- **Verdict for the Simulator: shared-draw simulation at large J.** It is the only method whose drop error goes to
  zero with compute, and the compute is small (2M shoppers in 4 s on 2 cores). The engine does not beat it on this
  problem: single-task shelf orthants with block structure, where the engine's bias grows with d. The engine's
  growing advantage with d (T36, d 32-128) is against OVUS on dense random matrices, not against simulation.
- **GPU:** GHK at 65k draws on a GPU would remove its noise, but every Simulator click would become a Modal call
  (cold start, cost) for what simulation does on the box in seconds. The GPU's place stays the fit (panel orthants of
  dimension T(J - 1), where simulation of whole choice histories is not an option).

## Consequence for the product

- 20-product shelves (showcase, tour): GHK 1,024 drop TV 0.046, fine; the case study numbers are from T41's own
  scoring (shared-draw shoppers), not the Simulator.
- Large shelves: switch shares and drops to shared-draw simulation (common shoppers across scenarios), enough
  shoppers for the drop (about 1M at J = 60), fewer per parameter row for the 95% ranges.
