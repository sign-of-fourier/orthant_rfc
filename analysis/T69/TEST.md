# T69: large-shelf simulator shares: simulated shoppers vs GHK vs the engine, d = 24-60

Registered 2026-11-28 (requested by the user). Not run.

## Why

Paid plans fit shelves of up to 60 products per task, and the simulator takes shelves of that size. Above 25
alternatives (products + none) the CBC simulator counts shares over simulated shoppers (conjoint
`cbc/simulator.py`, `SIM_J = 25`: 1,000,000 shoppers at the point estimate, 20,000 per parameter row, 100,000 per row
for a drop). That switch came from T42: GHK at J = 60 took 0.43 s per parameter row and its drop diversion misplaced
77% of buyers, while shoppers at 2M had drop TV 1.5%. The engine was not in T42. On T68's rows at d = 48-64 the
engine's "high" was faster than batched OVUS with a ~10-40x tighter 90th-percentile |d log P| on random covariances,
and "highest" matched GHK-1024's tails at about a quarter of its time; conjoint docs/ROUTING.md rules 5 and 7 route
large-shelf shares to it, but nothing measures it against what the product actually runs (simulated shoppers) on
the quantities a user reads: shares and where a dropped product's buyers go.

## Design

- Truth: T41's world (60 products, brand / flavor / pack variance shares, normal tastes; `T41/t41.py world()`), as
  the population a fit would describe: shares are orthants of U ~ N(Xb, X Omega X' + Sigma) (simulator.py header).
- Shelves: 10 random subsets per size of J = 24, 36, 48 and 60 products, plus none (d = 24, 36, 48, 60), drawn
  with a fixed seed; on each, (a) shares of every product, (b) drop one product (the largest share, and one at
  median share) and the diversion of its buyers.
- Methods (as the product would call them):
  - simulated shoppers at the product's settings (1M point; 20,000 per row for shares, 100,000 per row for a drop);
  - GHK-1,024 (the simulator's GHK at `GHK_M`);
  - engine "high" and "highest", multivariate-probit 0.3.6 (rows <= 0 recomputed with OVUS);
  - batched OVUS (the engine package's resolution).
- Reference: GHK at M = 2^16, 8 independent scramblings, as T68; its SE reported, errors read only above 3x SE.
- Timing: per parameter row (one shelf's shares; one drop), median of 5 after a warm-up, 1 and 4 threads, the
  Modal CPU container the product's simulator would use; and a full 200-row range computation once per size.

## Readout (set before the run)

- Per d: absolute share error (median and max over products, points), drop diversion total variation vs the
  reference (points), and time per row, each with a 95% CI over the 10 shelves (bootstrap over shelves).
- A method **replaces simulated shoppers at that d** if its diversion TV and max share error are lower (CI excludes
  0) at no more time per row; **adds an accuracy option** if lower error at more time (time ratio stated).
- Claims about T41's world, these shelf sizes and this container only; one truth (no generalising beyond it).

## Cost

Modal CPU, 4 cores. **Maximum $3.00**, enforced: per-container timeout 1 h, at most 6 containers, reference and
methods chunked so a single call cannot exceed the timeout; the run stops if a container hits its timeout. The
engine needs its key as a Modal secret (the user sets it; the script never reads or prints it). Logs go to the
scratchpad, not this repo.

## Result

Not run.
