# T41 · Case study at scale: a 60-product category review with a launch (pre-registration, 2026-11-06)

Scoped with the user 2026-11-06 (conjoint docs/OPTIMIZER.md). Kill criteria proposed by Claude, accepted by the user 2026-11-06.

## Why

The ranging case study (T34) shows the decision gap at 20 products. The next case study should show the scale only
our model reaches, on decisions a buyer recognizes, and score every answer against a known truth. Known going in:
at 60 products with T31's truths (about 50% of error variance shared) HB over its draws tied our picks and the gain
was the forecast level; T34's gap came from a truth with 80% shared and uneven by attribute. So this test asks
whether the T34 result holds at 60 products when switching is strong and uneven, and records what other tools do
with the same data.

## World

- **Category:** 60 products, 6 brands x 5 flavors x 2 packs, plus none. Base prices and unit costs per product
  (T15-style, brand and pack premiums).
- **Shoppers:** N = 2,000, 15 tasks each from the full 60-product shelf (prices base x {0.8, 0.9, 1.0, 1.1, 1.2}),
  plus 6 holdout tasks (for RFC tuning). Normal tastes per level, price sensitivity varying across people.
- **Truths:**
  - `uneven` (main): error variance shared by flavor .40, brand .25, pack .05, own .30.
  - `flat` (guard): no shared errors (independent), same tastes.
- **Reps:** 5 surveys of `uneven`, 2 of `flat`.

## Decisions (each scored by its true profit, GHK at 65,536 points at the true parameters)

- **D1 cut:** keep 40 of 60 (about 4.2 x 10^15 ranges), category profit. Every arm uses the same search: add the
  best then swaps, from 3 starts. The true best is the best range any arm or the truth-scored search finds.
- **D2 launch:** add 2 of 6 candidate products (new flavor / pack combinations), each at one of 5 prices, to the
  kept 40 (C(6,2) x 25 = 375 options, exhaustive), category profit.
- **F forecast:** each arm's forecast of the true profit of its own D1 and D2 picks.

## Arms

- **Chosŏn:** the per-task correlated-error fit (T31's pipeline: GHK at 1,024 Sobol points, H100), variance shares
  for brand / flavor / pack / own; site simulator for scoring.
- **HB logit** (T31's sampler, Modal T4), read out four ways as in T34: share of preference and randomized first
  choice (tuned on the holdout), each on respondent means and over 100 posterior draws.
- **Capability benchmark (no pass criterion):** R's probit fitters on rep 0 (`mlogit` with probit = TRUE; `MNP`),
  6-hour limit each on a 4-core Modal CPU container; record fit time, failure or result, and its D1 pick if it
  finishes. Stata not tested (no licence); the case study names only what was run (user 2026-11-06: R likely stands for Stata, but the page says R). Python: T31 already stopped pybhatlib (MACML) after ~11 iterations.

## Kill criteria (accepted 2026-11-06)

Δ = best standard arm's regret − Chosŏn's regret, points of % best profit, paired over the 5 `uneven` reps, Holm
over D1 and D2.

- **HOLDS:** on D1 or D2, Δ > 2 paired SE and Δ ≥ 0.5.
- **KILL:** Δ < 0.5 on both.
- **Else INCONCLUSIVE.**
- **Forecast:** mean |forecast error| Chosŏn < best standard arm's by more than 2 paired SE (reported either way).
- **Guard (`flat`):** Chosŏn's regret no more than 0.5 points above the best standard arm's on either decision.

The case study is written from the result, whatever it is.

## Budget (approved by the user 2026-11-06: under $10)

7 Chosŏn fits on H100 (T31 at J = 60: 8.6-15 min each, about $1 each at N = 1,000; N = 2,000 may be longer; cap
15 min per fit, so at most ~$7), 7 HB fits on T4 (~$0.5 total), R benchmark ~$1. If a pilot fit at N = 2,000 runs
past the cap, N drops to 1,500 before anything else runs.
