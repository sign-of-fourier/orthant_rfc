# T59: the switching structure on real stated-preference data

Scoped 2026-11-14; registered 2026-11-14 for `camera` and `Electricity`, before any fit (user: go). `Car` and
the others stay candidates.

## Question

On real choice-based conjoint data, where alternatives in a task share attribute levels, does Chosŏn's fit (taste
spread plus error shares by attribute) predict held-out choices better than HB logit, and are the error shares
clearly above zero? Each dataset's result is a claim about that dataset only. Support for the theory (correlated
within-task shocks by shared attributes exist in stated choices and matter for prediction) would come from the
theory plus results across datasets, listed per dataset, never pooled into "the probit does / doesn't help on real
data".

Why now: the switching edge is shown on simulated truths (T31, T34, T41, T52). On real data: X1 (bayesm `camera`)
found no gain from the switching structure in a pooled model (no taste spread), held-out-combination share error
-0.02 [-0.18, +0.14] and -0.20 [-0.38, -0.02]; T17 could not detect within-trip switching in dunnhumby purchases
(power). The heterogeneous version, the product as sold, has not been run on real data.

## Theory and a sharp prediction

Error shares by attribute say: within one choice, products that share a level (same brand) get a common shock, so
they substitute for each other more than their tastes alone imply. If that is present in the data, the gain over
HB logit should be concentrated in tasks where two alternatives share a level (camera: 48% of tasks repeat a brand)
and be near zero in tasks where none do. A gain spread evenly across both kinds of task would point to something
else (link function, taste spread form), not the switching structure.

## Datasets (candidates; availability and terms to confirm before registering)

| dataset | type | size | shared levels within a task | status |
|---|---|---|---|---|
| bayesm `camera` | real CBC, digital cameras | 332 x 16 tasks, 4 cameras + none | brand repeats in 48% of tasks; 5 binary features | have it (X1, `out/data/camera_long.csv`); GPL package |
| mlogit `Electricity` (Huber & Train 2001) | stated choice of electricity supplier | 361 x up to 12 tasks, 4 suppliers | binary local / well-known supplier, time-of-day and seasonal rates | to fetch (mlogit not installed) |
| mlogit `Car` (Brownstone & Train 1999) | stated vehicle choice | 4,654 x 1 task, 6 vehicles | fuel type and body type | to fetch; one task per person, so tastes and switching cannot be told apart (read as "shared-fuel substitution present or not") |
| Apollo `apollo_drugChoiceData` | stated choice of drugs, branded vs generic | about 1,000 x 10 tasks, 4 alternatives | branded vs generic, country of origin | to confirm it exists and its terms |
| client / partner CBC studies | real shelf or product CBC | | | ask: the most useful source if any are available |

## Arms (the product's own code, `conjoint.cbc.run.run()`)

1. **Chosŏn:** diagonal tastes + error shares on every categorical attribute.
2. **Chosŏn without shares:** same tastes, independent errors. Isolates the switching structure from the probit
   link and the taste spread.
3. **HB logit:** the product's HB (20,000 iterations), share of preference over draws (the fair readout, T31).
4. Optional: HB + randomized first choice tuned on a validation fold.

## Measures

- Held-out log-likelihood per task, task-level K-fold (camera: 4 folds of 4 tasks per respondent), paired by
  respondent, 95% CI: arm 1 vs 3 (the product vs the incumbent) and arm 1 vs 2 (the switching structure itself).
- The same split by task kind: tasks with a shared level vs without (the sharp prediction).
- Hit rate; error-share estimates with 95% ranges; likelihood-ratio arm 1 vs 2 on the full data.

## Criteria (to set when registering; proposal)

Per dataset: the structure "shows up" if arm 1 beats arm 2 on held-out LL with a CI excluding 0 and the gain in
shared-level tasks exceeds the gain in the others. "Product ahead of HB on this dataset" if arm 1 beats arm 3 with
a CI excluding 0. A null on a dataset is reported as a null on that dataset.

## Registered design (camera, Electricity)

- **Data.** `camera` from X1's export (bayesm 3.1-6): brand (Canon, Sony, Nikon, Panasonic), pixels, zoom, video,
  swivel, wifi (no / yes), price (linear), none. `Electricity` from mlogit 2.0-0 (CRAN, GPL >= 2): 4 suppliers, no
  none; rate type (fixed, time of day, seasonal; from tod / seas), price per kWh (pf, linear; 0 for time-of-day and
  seasonal rates, whose level the rate-type term absorbs), contract (0 / 1 / 5 years), local and well-known (no /
  yes).
- **Folds.** 8 folds per dataset: fold k holds out each respondent's task k (k = 0-7), moved to the end so the
  product's own holdout path scores it (P(held-out choice | the respondent's other choices): the panel GHK for the
  probit arms, the respondent's HB draws for HB). A respondent without task k is left out of that fold.
- **Arms per fold:** (1) Chosŏn, diagonal tastes, error shares on every categorical attribute, panel likelihood,
  512 draws, float64, CPU; (2) the same with no error shares; (3) HB logit from arm 1's run (20,000 iterations;
  the held-out probability averaged over its 100 saved draws). Plus one full-data fit of arms 1 and 2 per dataset
  for the error-share estimates, their ranges and the likelihood-ratio statistic.
- **Shared-level tasks:** camera, two or more cameras of the same brand; Electricity, two or more suppliers on the
  same rate type.
- **Primary:** per dataset, the summed held-out log-likelihood difference over the 8 folds, per respondent, 95% CI
  over respondents: (1) - (2) and (1) - (3); the same within shared-level and other held-out tasks.
- **Criteria.** As proposed above: the structure shows up on a dataset if (1) - (2) > 0 with the CI excluding 0 and
  the gain in shared-level tasks exceeds the gain in the others (difference of the two, CI excluding 0). The product
  is ahead of HB on a dataset if (1) - (3) > 0 with the CI excluding 0. Nulls are reported as nulls on that dataset.

## Cost

Small: camera and Electricity are free-tier sizes (N ~350, 4-5 alternatives). 4 folds x 3 arms x 2-3 datasets on
Modal CPU, cents to about $2.

## Results (2026-11-14; `out.json`, `summary.json`)

36 fits on Modal CPU (8 folds x 2 arms + 2 full-data fits per dataset), 2.5-8 min each, about $1. Held-out
log-likelihood differences are sums over held-out tasks, 95% CI over respondents; negative = the first arm worse.

| dataset | held-out tasks | hit rate full / no shares / HB | (1) full - (2) no shares | (1) full - (3) HB | (2) - (3) |
|---|---|---|---|---|---|
| camera | 2,656 (1,315 repeat a brand) | 70.6% / 70.7% / 70.7% | -6.7 [-17.3, +3.9] | -20.8 [-49.0, +7.4] | -14.1 [-39.9, +11.7] |
| Electricity | 2,888 | 70.1% / 70.0% / 72.4% | -0.3 [-4.4, +3.9] | **-157.4 [-204.3, -110.6]** | -157.2 [-204.0, -110.3] |

Camera by task kind (the sharp prediction):

| | repeated-brand tasks | other tasks | gap per task (repeated - other) |
|---|---|---|---|
| (1) - (2) | -6.2 [-13.7, +1.2] | -0.4 [-6.6, +5.7] | -0.0044 [-0.0109, +0.0021] |
| (1) - (3) | **-24.5 [-44.6, -4.5]** | +3.7 [-13.2, +20.6] | **-0.0214 [-0.0396, -0.0032]** |

Full-data fits: camera LR (shares vs none) 7.9 on 6 parameters; brand's share at 0 (pixels 0.24 [0.00, 0.40], the
rest small with wide ranges, "structure at a limit" warning). Electricity LR 1.4 on 4; rate type 0.04 [0.00, 0.99],
contract 0.15 [0.00, 0.46], local and known 0.

- **Structure shows up: no, on both datasets.** (1) - (2) includes 0 on each; on camera the gain in repeated-brand
  tasks is not larger than in the others (gap -0.004 [-0.011, +0.002]) and brand's estimated share is 0.
- **Product ahead of HB: no, on both.** Camera: -20.8 [-49.0, +7.4], with HB ahead in repeated-brand tasks (-24.5
  [-44.6, -4.5]; gap -0.021 per task [-0.040, -0.003]), the opposite of the prediction. Electricity: HB ahead by 157
  points over 2,888 tasks (0.054 per task), hit rate 72.4% vs 70.1%.
- These are results on these two datasets, not on real data in general.
- **Deviation found after the run:** on Electricity every task has two suppliers on the same rate type (4 suppliers,
  3 rate types), so the registered shared / other split has no "other" side; only the overall comparisons stand.
- Possible readings (not tested): the product's diagonal taste spread vs HB's full taste covariance (Electricity
  is known for correlated tastes, e.g. price with time-of-day rates); HB's tastes are normal on the logit scale,
  ours on the probit scale; camera's repeated-brand tasks may carry brand loyalty that HB's respondent-level brand
  utilities capture and our brand error share (estimated 0) does not add to.
- **Product bug found on the way** (fixed, deployed 2026-11-14): with no error shares the error variance was built
  from an empty slice, so every no-shares fit crashed (conjoint docs/BACKLOG.md, closed).

## T59b: full taste covariance (registered 2026-11-14, before the run)

Question: is the gap to HB on Electricity (-157 [-204, -111]) from the product's default diagonal taste spread
(each taste varies on its own) rather than from the probit? HB estimates the full taste covariance.

- Arms, same 8 folds and data: (4) taste "full" (the premium setting "varies with correlations") with error shares;
  (5) taste "full" without error shares. HB (3) and arms (1)-(2) reused from T59's `out.json` (same folds, same
  fits).
- Primary: Electricity, (4) - (3) and (5) - (3), held-out log-likelihood, 95% CI over respondents. Secondary:
  camera, the same; (4) - (5) on both (the switching structure given full tastes).
- Reading registered: if (4) or (5) - (3) on Electricity has a CI including 0 or above it, the T59 gap is from the
  diagonal setting; if it stays below 0 with the CI excluding 0, the probit fit lost to HB on this dataset even with
  full tastes. Either is a claim about this dataset.

### T59b results (2026-11-14; `out_full.json`, `summary_b.json`)

36 fits on Modal CPU, 4-20 min each, about $2. Held-out log-likelihood over the same tasks, 95% CI over respondents.

| dataset | diagonal + shares | full + shares | full, no shares | HB | full + shares - HB | full, no shares - HB | full + shares - diagonal + shares |
|---|---|---|---|---|---|---|---|
| camera | -1996.4 | -1962.5 | -1966.2 | -1975.7 | +13.2 [-4.3, +30.6] | +9.5 [-3.6, +22.5] | **+34.0 [+8.0, +60.0]** |
| Electricity | -2203.0 | -2043.4 | -2040.8 | -2045.6 | +2.1 [-12.3, +16.5] | +4.7 [-8.0, +17.5] | **+159.6 [+113.1, +206.1]** |

Hit rates, full + shares / HB: camera 71.0% / 70.7%, Electricity 72.4% / 72.4%. Error shares given full tastes:
camera +3.7 [-7.8, +15.2], Electricity -2.6 [-9.9, +4.7].

- **Registered reading: the T59 gap on Electricity is from the diagonal setting.** With the full taste covariance
  the product ties HB (+2.1 [-12.3, +16.5]); full vs diagonal is +160 [+113, +206]. On camera full ties HB too
  (+13.2 [-4.3, +30.6]) and beats diagonal (+34 [+8, +60]).
- Error shares still add nothing measurable on either dataset with full tastes.
- On these two datasets the product's default (diagonal) predicted held-out choices worse than its own full setting
  and than HB; the full setting matched HB. Claims about these two datasets only.
