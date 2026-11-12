# T55 · Claims and concept tests: the ordered-probit model vs raw top-box counts (draft 2026-11-12)

Status: **draft, not run.** Kill rule proposed as T52's (user, 2026-11-12: statistical significance): a measure
supports a claim only if the model minus raw is in the model's favour with its 95% CI excluding 0.

## Why

Conjoint docs/CONCEPT.md (built 2026-11-12): claims and concept tests read by a hierarchical multivariate ordered
probit (per-respondent scale use, metrics correlated; one GHK rectangle per respondent), with the usual raw top-box
count beside it. With items assigned at random, raw top box is unbiased; the model can only gain precision there.
With uneven assignment, raw is biased and the model should correct it. This test measures both, and whether either
changes which items a client would call different.

## World

- Truth: the tutorial's (8 claims x appeal / believable / unique, 1-5, scale use 44 / 32 / 36% of the spread, metric
  correlations as `conjoint.concept.simulate`). Population top box by the truth's closed form.
- Conditions, 20 surveys each, N = 300:
  - **random**: 4 of 8 claims per person at random (sequential monadic; the tutorial design);
  - **uneven**: 4 of 8, but claims 1-4 are shown with probability rising in the person's appeal scale use
    (logistic, slope 1 on the standardized scale use), claims 5-8 the rest (a panel that routes keener people to
    some concepts, or quota cells that differ);
  - **full**: all 8 per person (N = 150, the same number of ratings).
- Fits: the product's `conjoint.concept.run.run` (model and raw), local CPU, ~40 s each; 60 fits, ~45 min. $0.

## Measures (per condition; 95% CIs over surveys)

1. Top-box error: mean absolute error vs the truth, model and raw, points.
2. Coverage: truth inside the 95% range, model and raw (target 95%).
3. Range width: mean width, model and raw (precision).
4. Pairwise calls: for the 28 claim pairs per metric, share called different (95%) in the right direction, and share
   called different in the wrong direction.
5. Leader: the truth's top claim per metric is the readout's top claim.

## Read

Raw top box is the comparison any platform shows. The model's claim, if earned, is "closer and tighter at the same
sample size" (random), and "right where raw is biased" (uneven). Full design is the case where scale use matters
least for the comparison (everyone rates everything) but still adds noise to raw ranges.
