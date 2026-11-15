# T58: a real category's shelf: refrigerated juice from household purchase data

Registered 2026-11-14, before any arm ran. Scoped with the user 2026-11-14 (conjoint session on the 8 H100 case
study): realism before scale.

## Question

T34 found a decision gap (which products to cut) at 20 products when switching was strong and uneven by attribute;
T31 / T41 found none at 60 products, only a forecast and switching gap. Those truths were invented. On a shelf whose
tastes come from a real category, (1) does the standard readout still send cut products' buyers to the wrong places
and misjudge launch cannibalization, and (2) does a decision gap appear? Also: what does the usual survey design
(a few products per task) give up against showing the whole shelf?

## World (from data; `category.py`, `world.py`, `calibrate.py`)

- Source: 84.51 / dunnhumby The Complete Journey (completejourney R package 1.1.1, labelled CC0; the original is
  84.51's Area 51 release; read its terms before anything is published). Category REFRGRATD JUICES/DRNKS.
- Products: the top 60 SKUs by units collapse to **19 products** by brand (5 national, anonymised A-E, plus store
  brand), type (100% orange, 100% other, juice drink, citrus punch, fruit drink) and size (under 64 oz, 64 oz, over
  64 oz). The data has no flavour or variant field (pulp, calcium), so SKUs inside a cell cannot be told apart.
  Base price = median regular price. 6 launch candidates, one per brand: an off-shelf type x size combination.
- Purchase moments (1,532 households, 7,513 consecutive purchase pairs, 3,022 switches): a switch stays in the same
  brand 25.6% (chance 14.6%), type 40.5% (26.5%), size 38.9% (34.0%); exact repeat 59.8%. Own-price response -2.33
  (weekly units on price, product and week effects; promotion-driven).
- Truth: attribute means fitted to the real unit shares (19 products, 15% none); price coefficient to the -2.33;
  lasting tastes per brand / type / size level calibrated to the three switch rates (matched to 0.2 points).
  The repeat rate is not matched (simulated 24-27%): households repeat the exact SKU (habit) more than brand / type /
  size explain, and no arm models SKU habit.
- **Design change made while building, before any arm ran.** The plan was to split the loyalty in the data between
  lasting tastes and within-trip switching (error shares) and run the split as conditions. Purchase sequences are
  separate trips with fresh shocks, so they identify lasting tastes and say almost nothing about within-trip
  switching; the 25%-taste split could not reach the data at all. So tastes are calibrated and within-trip switching
  is the condition:
  - `none`: no shared within-trip shocks (guard: the model must not invent switching);
  - `shared`: error variance shared by type 0.25, brand 0.20, size 0.05 (T41-like strength, ordered as the data's
    loyalty is: type, then brand, then size).

## Survey

N = 2,000, 15 tasks plus 6 holdout tasks (the same for everyone, for tuning RFC and nest scales), prices base x
{0.8, 0.9, 1.0, 1.1, 1.2}. Two displays:
- `full`: the whole shelf, 19 products plus the 6 candidates, every task (25 products + none);
- `drawn`: 8 of the 25 per task (the usual design).
5 surveys per condition x display = 20 surveys.

## Arms

- **Chosŏn:** the product, `conjoint.cbc.run.run()` with the premium settings (diagonal tastes, error shares brand /
  type / size, 1,024 draws, float32 then float64) on an H100.
- **HB logit** from the same run, four readouts as in T41 (share of preference and randomized first choice tuned on
  the holdout, each on respondent means and over 100 draws).
- **Nested logit**, pooled by ML on the choices, tree type -> brand (the tree a juice category manager would draw).

## Measures (truth: 300,000 simulated shoppers)

1. Diversion: remove each of the 19 from the full shelf; where its buyers go. Error = total variation distance from
   the truth (share of buyers sent to the wrong place); also the fractions to the same brand / type / size.
2. Launch: each brand's candidate at its base price: share of its volume taken from the brand's own products
   (cannibalization), absolute error in points; own-profit gain vs truth, %.
3. Cut (D1): keep 12 of 19 (50,388 ranges; T41's search: add-best then swaps, 3 starts; the best is the best any arm or the truth-scored search finds), category profit (unit cost 0.65 x base price); regret in
   points of % best profit; forecast = own forecast of its pick's profit / true - 1.

## Criteria (registered)

- **Switching claim holds** (per display) if, under `shared`, Chosŏn's diversion error and cannibalization error are
  both below the best standard arm's with paired 95% CIs excluding 0 over the 5 surveys.
- **Decision gap** (T41's rule): D1 regret Δ (best standard arm - Chosŏn) > 2 paired SE and ≥ 0.5 points = gap;
  Δ < 0.5 = none; else inconclusive. Prediction: none (19 products, moderate switching), so the case study would
  rest on switching and forecasts.
- **Guard (`none`):** Chosŏn's diversion error within 2 points of the best standard arm's, and its same-brand / type
  fractions within 3 points of the truth (no structure invented).
- **Display:** `drawn` vs `full` for each arm: diversion error and cannibalization error, reported with CIs; no
  criterion.

## Budget

20 fits on an H100 (T31 at J = 20: 1-2 min plus HB), about $0.3-0.5 each, under $15 in all; scoring local.

## Stopped (2026-11-14, user), before any arm was scored

Built and calibrated; 2 pilot fits (shared, both displays) and the other 9 `drawn` fits ran (about $2.70); the 9
remaining `full` fits (31.5 min each on an H100, about $22) were not run. Not scored.

Why: with within-trip switching set by assumption (purchase data cannot identify it), `shared` gives the probit the
truth's exact structure and the logit none, so its result was largely known from T41; `none` is a guard. The open
question is whether the switching structure shows up in real choices, which this design cannot answer. Moved to T59
(real stated-preference data).

Kept for later: `category.py` (the 19-product juice world and its purchase moments), the calibration
(lasting tastes matched to the real switch rates to 0.2 points; repeat rate not matched), and the finding that a
60-SKU shelf collapses to 19 without SKU coding (conjoint docs/BACKLOG.md). Pilot recovery on one survey each
(not a result): error shares on 8 per task brand .18 / type .23 / size .05 vs truth .20 / .25 / .05; on the full
25-product display .20 / .33 / .30 (size off).
