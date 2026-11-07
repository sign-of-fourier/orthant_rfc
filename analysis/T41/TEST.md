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

## Deviations from the design (made while building, before any arm was scored)

- **World:** 6 brands x 6 flavors x 2 packs = 72 combinations, 60 on the shelf, 12 off it, 6 of those (one per
  brand) the launch candidates. The pre-registered 6 x 5 x 2 = 60 left no combination to launch.
- **Survey tasks:** 12 products per task drawn from the 66 (shelf + candidates), not the full shelf. Chosŏn's
  product fit is a panel model (one orthant per respondent); 15 tasks x 61 alternatives is not a survey anyone
  fields, and 12 per task is the showcase's size.
- **Chosŏn arm:** the product itself, `conjoint.cbc.run.run()` with the premium settings (diagonal tastes, error
  shares brand / flavor / pack, 1,024 draws, float32 then float64), on an H100 in this test's Modal app. HB logit
  is the product's own (20,000 iterations, 100 saved draws), from the same run, not T31's sampler on a T4.
- **Truth scoring:** 300,000 simulated shoppers at the true parameters with the same draws for every range (exact
  error structure by level shocks), not GHK at 65,536 points.
- **D2** is scored on one common kept range (the truth-searched best 40), so it isolates the launch choice.
- **R benchmark:** MNP drops every row with an unavailable alternative, so the labeled 66-product setup cannot run
  in it; both packages use 12 screen positions + none with generic attributes. 2 cores (R is single-threaded).

## Results (2026-11-06)

**Framing note (user, 2026-11-06).** This case study exists to show capability at scale (what only runs on a GPU, what
R cannot fit, search speed) and business value; the decision-regret rule below re-tested T31's known result (no
decision gap at 60 products) and is not the case study's question. Read the regret rows as "same as T31".

**Files.** `t41.py`, `rbench.py`, `rbench.R`; `out/<truth>_r<rep>/` (survey, fit, `score.json`),
`out/truth_<truth>.json`, `out/summary.json`; logs `out/*.log`.

Regret in points of % best profit; forecast = own forecast of its pick's profit / true - 1. 5 `uneven` surveys.

| arm | D1 keep 40 of 60: regret | D1 forecast | D2 launch 2 of 6: regret | D2 forecast |
|---|---|---|---|---|
| **Chosŏn (the product)** | **0.005** | **-0.1% (abs 0.2)** | **0.008** | **-0.2% (abs 0.2)** |
| HB SoP, respondent means | 0.020 | +2.9% | 0.109 | +3.1% |
| HB RFC, respondent means (tuned on holdout) | 0.147 | +0.1% (abs 1.5) | 0.054 | +0.1% (abs 1.5) |
| HB SoP over draws | 0.020 | +3.2% | 0.153 | +3.4% |
| HB RFC over draws | 0.084 | +0.9% (abs 1.5) | 0.110 | +1.0% (abs 1.7) |

- **Decision regret (pre-registered rule: KILL; same as T31).** Δ vs the best standard arm: D1 +0.015 (SE 0.004), D2 +0.046 (SE 0.038); both far under the
  0.5 materiality. Every arm's ranges are within 0.2% of the best.
- **Why so small.** The decision has little room: the truth-best 40 earns 1.0949 per shopper against 1.0234 for the
  full 60 shelf (+7.0%), and any method that ranks the products roughly right gets nearly all of it. Same pattern
  as T31 at 60 products; the decision gap stays a 20-product, strong-switching result (T34).
- **Forecast: holds.** Mean |forecast error| Chosŏn 0.2% vs the best standard arm 2.9% (D1, Δ 2.7, SE 0.1) and 1.5%
  (D2, Δ 1.3, SE 0.2). Share of preference overstates its own pick's profit by about 3% on every survey.
- **Guard (`flat`, 2 surveys): passes.** Chosŏn regret 0.017 (D1) and 0.008 (D2), within 0.5 of the standard arms
  (0.000 and 0.040).
- **Fit recovery (rep 0).** Error shares brand .27 / flavor .41 / pack .07 / own .25 vs truth .25 / .40 / .05 / .30.
- **Time and cost.** Chosŏn + HB per survey 6.1-10.8 min on the H100 (7 fits, about $4); scoring local.

## Part B: where switching goes (2026-11-06, on the same fits; `t41b.py`, `out/*/partb.json`, `out/partb_summary.json`)

**Corrected 2026-11-07.** The first version read world()'s product columns as (flavor, brand, pack) instead of (brand,
flavor, pack): its "same brand" was same flavor and vice versa, and the brand-owner analysis grouped products by
flavor. Found while building T43; rerun on the same fits. The numbers below are the corrected ones; the published
case study and home page were corrected the same day.

Added after the user's reframe: the case study's point is the switching pattern, which category-profit decisions
barely touch (a retailer keeps the buyer whichever product they move to). No pass/fail rule; descriptive.

1. **Diversion:** remove each of the 60 shelf products from the full shelf; where do its buyers go (truth vs arm).
2. **Brand owner** (each of the 6 brands, competitors stay, own profit): cut 3 of the brand's 10 (exhaustive); launch
   the brand's candidate at base price: incremental own profit, and the share of its volume taken from the brand's
   own products (cannibalization).

`uneven`, 5 surveys (x 60 removals, x 6 brands):

| | truth | Chosŏn | SoP means | RFC means | SoP draws | RFC draws |
|---|---|---|---|---|---|---|
| cut product's buyers to the same flavor | 45.2% | 47.1% | 18.6% | 26.5% | 20.7% | 26.0% |
| ... same brand | 35.9% | 38.6% | 17.2% | 25.4% | 19.3% | 24.6% |
| ... same pack | 55.8% | 55.8% | 49.6% | 59.3% | 51.4% | 57.6% |
| buyers sent to the wrong place (TV distance) | 0 | 9.3% | 37.2% | 23.4% | 33.5% | 24.3% |
| launch: share of volume from own brand's products | 38.8% | 41.4% (abs err 2.8) | 18.9% | 27.1% | 21.1% | 26.4% |
| launch: own profit gain vs truth (mean) | | -5% | +47% | +28% | +44% | +30% |
| brand cuts 3 of 10: regret / abs forecast error | | 0.23 / 2.3% | 0.98 / 6.7% | 1.02 / 7.8% | 0.37 / 5.8% | 0.35 / 6.0% |

- The standard method sends about half as many of a cut product's buyers to the same flavor and the same brand as
  really go there, on every survey; RFC moves part way and puts relatively too much on pack (59% vs 56%).
- It understates a brand's self-cannibalization by a third to a half (19-27% vs 39%) and so overstates the launch's
  added profit by 28-47% (every brand, every survey: +4% to +77%); Chosŏn -5% (-18% to +9%).
- `flat` guard (2 surveys): diversion error Chosŏn 9.5% vs 5.9-8.6% (the argmax arms carry simulation noise; the
  logit arms are exact given their parameters); same flavor 22.8% vs truth 22.9%, same brand 21.7% vs 20.3%: no
  structure invented. Cannibalization error 1.3 vs 2.1-4.1 points, cut regret 0.18 vs 0.67-1.20.

## Part C: what other tools can fit (2026-11-06/07; `rbench.py`/`rbench.R`, `others.py`/`apollo.R`, `out/rbench_*`, `out/others_*`)

Same data: survey 0 of `uneven` (2,000 respondents x 15 tasks x 12 products + none). Products enter by screen position
with generic brand / flavor / pack / price attributes. Variance shares are of the total error variance; Chosŏn's
recovery on this survey is from the Results section.

| tool | hardware | model it fits | time (2,000 resp.) | switching shares brand / flavor / pack | tastes |
|---|---|---|---|---|---|
| truth | | | | .25 / .40 / .05 | |
| Chosŏn | 1 H100 | person tastes + correlated errors by brand / flavor / pack | 6-11 min | .27 / .41 / .07 | yes |
| Chosŏn | 2 CPU cores (estimate) | same | about 11 h | | |
| R mlogit (probit) | 2 CPU cores | pooled probit, covariance across 12 screen positions | stopped at 6 h after 5 iterations | not estimable (positions, not brands) | no |
| R MNP (Bayesian probit) | 2 CPU cores | same as mlogit | 40 min, 10,000 draws | not estimable (positions, not brands) | no |
| xlogit A (Python) | 1 H100 | mixed logit, normal tastes per person | 1.1 min | none: no term for it | yes |
| xlogit B | 1 H100 | brand / flavor / pack effects redrawn per choice | 1.6 min | variances only, no person tastes | no |
| Apollo (R), 20 x 5 draws | 4 CPU cores | person tastes + per-choice brand / flavor / pack shocks (error components) | 29 min | .00 / .00 / .00 | yes |
| Apollo, 50 x 20 draws, 100 resp. | 4 CPU cores | same | 17.6 min for 100 (about 6 h for 2,000) | .29 / .00 / .01 | yes |

- R's probit fitters can only put the correlation on screen positions. Correlation between products that share a
  brand or flavor, which is the switching pattern, cannot be written in them; they also have no person-level tastes.
  mlogit did not finish in 6 hours. "R can only run a much weaker model."
- xlogit is fast on the GPU but its random effects are per person or per choice, not both, so it cannot fit tastes
  and switching together.
- Apollo is the one standard tool that can write the model, through nested simulation draws (tastes outside, per-choice
  shocks inside). At 20 x 5 draws it finds no switching at all on the full survey; at 50 x 20 on 100 respondents it
  finds brand (.29) but not flavor, the largest component (.40). Its estimates move with the draw count; a full run at
  50 x 20 would take about 6 h on 4 cores. Its tastes are fine (price -2.24 at 20 x 5).
- The first Apollo full run (96 min, everything near zero) was a bug in our script (data columns looked up with
  `get()`, broken under Apollo's multicore split); fixed by writing the utilities out by name, results above are from
  the fixed script.
- mlogit's three restarts were Modal preemptions; the 6-hour limit applied to the final attempt.
