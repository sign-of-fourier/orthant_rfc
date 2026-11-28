# T57: pooling countries in CBC: is a small country's estimate better when fitted with the others?

Registered 2026-11-14, before the run.

## Question

A multi-country CBC study with one small country (A). Are A's market shares closer to the truth when A is fitted
with the other countries than alone? And how does that change with how different the countries are? This
decides whether a pooled multi-country model is worth building or pitching (conjoint docs/TIERS.md, the 8 H100
discussion 2026-11-14). The direction is textbook partial pooling. What we want is the size of the gain in share
points, and the sample size and country difference at which it stops mattering.

## Truth

The tutorial design (4 brands, 4 flavours, 2 packs, price, none), its error shares (brand 0.15, flavour 0.40,
pack 0.10) and its within-country taste spreads sd. 8 countries: A100 (100 respondents), A300 (300), C1-C6 (600
each); T = 10, 4 products plus none. Country c's mean tastes are b_c = b + delta * sd * z_c, z_c ~ N(0, I), so
delta is the spread between countries relative to the spread within a country. delta in {0, 0.25, 0.5, 1}. The
error structure and the within-country spreads are the same everywhere (the pooled arms assume this; a truth
where they differ is not tested). 20 surveys per delta on Modal CPU.

## Arms (each country's shares on a 4-product shelf plus none)

1. alone: the per-task CPU fit (production, M = 256) on the country's data only.
2. separate means: one fit on all 8 countries with country as a covariate (C4): country-specific means, shared
   spreads and error structure. The platform's existing path; no pull toward the average.
3. shrunk: empirical Bayes on the alone fits. Per mean parameter, the between-country variance tau^2 by
   DerSimonian-Laird; the country's mean pulled toward the precision-weighted average by tau^2 / (tau^2 + v_c);
   its covariance scaled to match (tau^2 taken as known). Spreads and error structure from the country's own fit.
4. lumped: one fit on everyone, no country (complete pooling).

Truth shares per country from 400,000 simulated shoppers.

## Measures

For A100, A300 and C1 (a large country, for reference), per arm: mean absolute share error in points, 95% range
coverage of the 5 shares, mean range width. Paired differences (arm - alone) in share error with 95% CIs over the 20
surveys, per delta and country size. Context: the distance of A's true shares from the lumped population's.

## Predictions (registered)

- delta = 0: lumped best, shrunk close to it, alone worst for A100; separate means about alone (it pools only the
  spreads and error structure).
- delta = 1: shrunk about alone; lumped clearly worst.
- The gain from shrinking falls with A's size: largest at A100, small at A300, about zero at C1.

## Criteria

No gate: exploratory, for a product decision. Worth building / pitching if shrunk beats alone on A300's share error
with a CI excluding 0 at delta <= 0.5. Shrunk's ranges need work before showing if they cover under 90%.

## Results (2026-11-14; out.json, summary.json)

78 of 80 surveys (2 failed at delta 1, not re-run). Modal CPU, 14 min per survey on 4 cores, about $4.50 in all.
Mean absolute share error in points (5 shares), range coverage, width; difference vs alone with 95% CI.

| delta | country | alone | shrunk | separate means | lumped |
|---|---|---|---|---|---|
| 0 | A100 | 2.37, 94%, 17.3 | 1.36, 93% (-1.01 [-1.59, -0.43]) | 2.31, 92%, 9.2 (-0.06 [-0.34, 0.22]) | 0.38, 93% (-1.98 [-2.48, -1.49]) |
| 0 | A300 | 1.08, 97%, 12.8 | 0.84 (-0.24 [-0.53, 0.05]) | 0.94, 97%, 5.5 (-0.15 [-0.28, -0.02]) | 0.39 (-0.70 [-0.90, -0.49]) |
| 0.25 | A100 | 2.22, 95%, 16.7 | 2.04, 91% (-0.18 [-0.70, 0.33]) | 1.95, 93%, 9.2 (-0.28 [-0.47, -0.08]) | 2.35, 33% |
| 0.25 | A300 | 1.25, 95%, 14.8 | 1.57, 91% (+0.32 [-0.08, 0.71]) | 1.20, 91%, 5.3 (-0.05 [-0.21, 0.11]) | 2.35, 34% |
| 0.5 | A100 | 2.65, 92%, 19.4 | 2.78, 84% (+0.13 [-0.35, 0.60]) | 2.40, 91%, 9.3 (-0.25 [-0.52, 0.03]) | 4.68, 18% |
| 0.5 | A300 | 1.26, 97%, 15.0 | 1.78, 88% (+0.52 [0.22, 0.82]) | 1.14, 92%, 5.4 (-0.12 [-0.25, 0.00]) | 4.39, 21% |
| 1 | A100 | 2.07, 94%, 20.4 | 3.56, 73% (+1.48 [0.38, 2.58]) | 1.98, 93%, 8.7 (-0.10 [-0.49, 0.29]) | 9.34, 10% |
| 1 | A300 | 1.55, 93%, 18.5 | 1.93, 83% (+0.38 [0.11, 0.64]) | 1.29, 88%, 5.4 (-0.26 [-0.39, -0.13]) | 7.45, 10% |

C1 (600) follows A300 with smaller differences (summary.json). A's true shares sit 2.4 / 4.5 / 7.6-9.3 points from
the lumped population's at delta 0.25 / 0.5 / 1.

- Registered criterion: **fails.** Shrunk does not beat alone on A300 at delta <= 0.5 (0: -0.24 [-0.53, 0.05];
  0.25: +0.32; 0.5: +0.52 [0.22, 0.82], worse), and its ranges fall to 73-91%.
- Predictions: delta 0 lumped best (held); shrunk close to lumped (did not: 1.36 vs 0.38 at A100); separate means
  about alone on error (held); delta 1 shrunk about alone (did not: worse); gain falls with size at delta 0 (held).
- Separate means (the existing covariate path, C4): small error gains, -0.05 to -0.28 points, CI excluding 0 in 3 of 8
  cells; ranges about half as wide (A100 ~9 vs 17-20 points, A300 ~5.4 vs 13-18) at 88-97% coverage. Pooling the
  spreads and error structure is what buys the small country something here, mostly in precision.
- Lumped: best only when countries are identical; otherwise 2-9 points off with ranges holding 4-34%.
- The shrunk arm as built is crude: per-parameter shrinkage of the means with a diagonal covariance, tau^2 from 8
  countries, the country's own spreads kept (in a probit the means and spreads trade off). Its failure is this
  estimator's, not a test of a joint hierarchical model, which was not built.

Reading: on this truth, a small country gains from being fitted with the others through shared spreads and error
structure (narrower ranges, small error gain), which the platform already does with country as a covariate. Pulling
means toward the average helped only when countries were identical. No support here for a pooled multi-country
model as a headline.
