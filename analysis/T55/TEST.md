# T55 · Claims and concept tests: the ordered-probit model vs raw top-box counts (draft 2026-11-12)

Status: **run 2026-11-12 on Modal CPU (60 surveys, ~25 s each, cents). Model ahead on error, width and pairwise calls in every condition; ranges and leader mixed (below).** Kill rule as T52 (user, 2026-11-12: statistical significance): a measure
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

## Results (2026-11-12; `t55.py`, `out.json`, `summary.json`, `t55.log`)

Modal CPU (4 cores per survey, the box was busy); 60 of 60 surveys fitted and converged, 23-32 s each. Mean over 20
surveys per condition, 95% CI (t over surveys) on the model minus raw difference. Bold: CI excludes 0 in the
model's favour.

| condition | top-box error, pts (model / raw) | 95% range holds the truth | range width, pts | pairs called right | pairs called wrong | leader right |
|---|---|---|---|---|---|---|
| random (4 of 8) | **2.4 / 3.0**, -0.55 [-0.71, -0.38] | 96% / 94%, +1.9 [0.2, 3.6] | **11.5 / 14.6** | **67% / 55%**, +11.9 [10.1, 13.7] | 0.1% / 0.2%, tie | 60% / 63%, tie |
| uneven (by scale use) | **3.4 / 6.7**, -3.3 [-3.6, -3.1] | **84% / 57%**, +26 [22, 31] | **11.6 / 14.3** | **70% / 57%**, +13.2 [11.3, 15.1] | **0.8% / 4.8%**, -4.0 [-4.8, -3.2] | **88% / 73%**, +15 [6, 24] |
| full (8 of 8, N = 150) | **2.7 / 3.1**, -0.39 [-0.52, -0.26] | 91% / 93%, -1.9 [-4.6, +0.8] | **12.1 / 14.6** | **70% / 58%**, +12.0 [10.3, 13.6] | 0.1% / 0.1%, tie | 73% / 72%, tie |

Read:
- Random assignment (raw unbiased): the model is closer (2.4 vs 3.0 points) with ranges 21% narrower that still hold
  (96%), and calls 12 more pairs of claims in 100 different, with no more wrong calls. Precision, as expected.
- Uneven assignment: raw is biased (6.7 points, its ranges hold 57% of the time, 4.8% of pairs called the wrong
  way); the model halves the error and calls the leader right 88% vs 73%. Its ranges hold 84%, short of 95%: the
  correction is partial when who sees an item depends on their scale use.
- Full design: closer and tighter; range coverage 91% vs 93% (tie).
- Leader: ties except uneven.

**Verdict (kill rule):** claimable: closer top-box shares, narrower ranges and more claim pairs told apart than the
raw count in every condition; under uneven assignment also fewer wrong calls, the right leader more often and ranges
that hold far more often. Not claimable: leader in random / full designs; 95% coverage under uneven assignment (84%).
