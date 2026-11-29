# T75 (stylized): tiered screen of random 32-recipe batches (2026-11-29)

User's tiered-screen idea (order 0 -> 1 -> 2 -> QMC); keep sizes to be set by a pilot's recall curves, not a fixed
1% (user: the 1% was made up). Not committed. Script `t75.py` (T74's GP and tau, seed 0), pilot `out/pilot_500.md`.
Pool: the 500 recipes with the highest marginal PI out of 50,000; candidates: random 32-subsets.

## Pilot (2,000 random batches, reference GHK 2^14)
True q-PI median 0.048, p99 0.119, max 0.141; batch max |corr| median 0.90.

| method | us / batch | Spearman vs truth | mean abs error | overclaim on true top 1% | recall top 1% @ keep 5 / 10% |
|---|---|---|---|---|---|
| independence | 1 | 0.993 | 0.012 | +0.053 | 0.95 / 1.00 |
| engine low | 97 | 0.994 | 0.011 | +0.047 | 0.95 / 1.00 |
| engine high | 143 | 0.997 | 0.007 | +0.020 | 1.00 / 1.00 |
| engine highest | 486 | 0.999 | 0.002 | +0.002 | 1.00 / 1.00 |
| OVUS | 92 | 0.999 | 0.003 | +0.003 | 1.00 / 1.00 |
| GHK-256 | 500 | 1.000 | 0.0004 | -0.000 | 1.00 / 1.00 |
| GHK-1024 | 1,876 | 1.000 | 0.0001 | -0.000 | 1.00 / 1.00 |
| shared draws 1024 | 149 | 0.980 | 0.005 | +0.011 | 0.95 / 1.00 |
| shared draws 4096 | 672 | 0.992 | 0.003 | -0.002 | 1.00 / 1.00 |

## Screen at scale (independence -> GHK-1024 on the top 1,000)
| random batches | independence | GHK-1024 on 1,000 | best true q-PI |
|---|---|---|---|
| 1M | 1.2 s | 1.9 s | 0.162 |
| 10M | 11.9 s | 1.9 s | 0.166 |

T74's joint optimizer (GHK-1024, same seed and tau) reached 0.402 in 41 s.

## Verdict
KILL. (1) Random subsets of a pool are a hopeless search space for a 32-batch: 10M of them reach 0.166 vs 0.402 by
joint search. (2) Ranking random batches is easy: independence (1 us) ranks them as well as engine low (97 us) and
keeps the true top 1% in its top 10%, so the engine's cheap tiers have no role; OVUS matches engine highest at 1/5
the cost. The tiered screen only makes sense on a candidate set that is already good (e.g. local moves around an
optimized batch), where clusters, and the engine's weak ground, return.

## Harder: local moves around T74's optimum (user: "make the problem harder"; 2026-11-29)
`python t75.py local <kmin> <kmax>` -> `out/pilot_local_<kmin>_<kmax>.md`. 2,000 candidates = T74's GHK-1024 batch
(true q-PI 0.402) with k recipes swapped, each for a pool recipe or a jittered copy (sd 0.03) of a batch recipe.
Regret = true best minus true q-PI of the method's #1 (one pick per method: noisy).

**k = 1-4:** candidates 0.396 median, 0.404 max: hard to rank (Spearman 0.40-0.96) but immaterial (every regret
<= 0.007; the best move gains 0.0013).

**k = 4-16:** candidates 0.374 median, 0.402 max; max |corr| median 0.99, 89% of batches have a pair >= 0.97.

| method | us / batch | Spearman | overclaim on true top 1% | recall top 1% @ keep 1 / 5 / 10% | regret of #1 |
|---|---|---|---|---|---|
| independence | 1 | 0.699 | +0.417 | 0.05 / 0.35 / 0.70 | 0.017 |
| engine low | 172 | 0.520 | +0.262 | 0.10 / 0.40 / 0.45 | 0.013 |
| engine high | 239 | 0.806 | +0.073 | 0.45 / 0.70 / 0.80 | 0.0015 |
| engine highest | 679 | 0.646 | +0.063 | 0.15 / 0.40 / 0.45 | 0.014 |
| OVUS | 97 | 0.943 | +0.007 | 0.45 / 0.90 / 0.95 | 0.0015 |
| GHK-256 | 495 | 0.984 | -0.002 | 0.40 / 0.95 / 1.00 | 0.007 |
| GHK-1024 | 1,851 | 0.997 | -0.000 | 0.85 / 1.00 / 1.00 | 0.000 |

- Now discriminating and material (regrets up to 0.017 of 0.40). Engine highest ranks worse than high on these
  near-duplicate batches (near-1 handling). Best screen: OVUS -> GHK-1024 on its top 5-10% (recall 0.90-0.95).
- Engine has no tier: worse than OVUS on rank and recall at 2-7x the cost. One seed, one pilot: indicative.
