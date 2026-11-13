# T54: volumetric CBC. MDCP (C9) vs Sawtooth's volumetric approach and MDCEV

Registered 2026-11-13, before the run.

## Question

Choson C9 fits volumetric CBC (how many of each product) as an MDCP (conjoint `src/conjoint/cbc/volumetric.py`):
satiation, a money budget whose unspent part is the outside good (so price works through the budget), our switching
structure in the errors, taste spread folded into each task (per-task composite likelihood, sandwich ranges).

Sawtooth's documented approach (Lighthouse Studio manual, "Volumetric CBC"; they say they do not know the best way):
add a None row per task = the respondent's max volume (their default: the largest total in any task) minus units
bought; fit CBC/HB on the allocations, normalised within each task; simulate volume = share x max volume. User,
2026-11-13: "I wonder if they're making the problem easier for themselves. Let's see if we can catch them."
What their setup assumes away: satiation; a total that can only move through the None share, scaled by a max volume
taken from the survey; within-person independent errors (near-duplicates).

1. Does our fit recover a known volumetric truth with ranges that hold it (the gate)?
2. Against Sawtooth's approach and MDCEV: units per product, total units, and above all the category's response:
   a price cut on one product, a 20% rise on every price, a launch (incremental units and cannibalization).

## Truth

Tutorial attributes without price as an attribute (4 brands, 4 flavours, 2 packs) plus a constant; prices $1.49-2.99
enter through the budget. Tastes b (t54.py `B`; constant -2.0), taste SD 0.5 on each, error shares brand 0.15,
flavour 0.40, pack 0.10, product 0.35, sigma 1, satiation gamma 1, budget lognormal (median $10, SD 0.3 on log).
N = 300, T = 10, 4 products per task, continuous quantities from the optimal demand. 20 surveys (seeds 0-19) on
Modal CPU. Truth for each scenario: 200,000 simulated respondents.

Shelf: 6 products including Volt Berry in two packs. Scenarios: base; price cut (Surge Berry 500ml 2.49 -> 1.99);
every price +20%; launch (Apex Berry 500ml at 2.49).

Fits: ours (stated budget per respondent, as if asked; M = 256); MDCEV (same utility and budget, independent
extreme-value errors, no taste spread); Sawtooth's approach (HB logit, 20,000 iterations, price linear, None row,
max volume from the data as their default, each task's allocation normalised to 1).

## Measures

Absolute error per survey against the truth, in units per respondent: base units per product (mean over the 6),
total units, own-product change from the cut, total change from the cut, total change from +20%, the launch's
units, incremental units from the launch, cannibalization (units lost by the other 6). Coverage of our 95% ranges
(theta drawn from the sandwich, budgets resampled) for each.

## Criteria

- Gate: our 95% ranges hold the truth 85% or more for base units, total, cut total, +20% total and launch
  incremental units.
- Claims, per measure and per comparison (Sawtooth's approach; MDCEV): the paired 95% CI over surveys of the error
  difference excludes 0 in our favour; otherwise no claim on that measure.
- "Caught" (Sawtooth's approach): reported where their approach's estimate of a category response (cut total, +20%
  total, launch incremental) is off from the truth with a CI that excludes 0, and the sign of the miss.
- Results hold on this truth only (one distribution); stated that way.

## Results (2026-11-13; `summary.json`, `out.json`, `run.txt`)

20 of 20 surveys ran; every fit converged, none at a bound; our fit 18 s per survey on Modal CPU (4 cores). Data: 37%
of products shown were bought, 15% of tasks bought nothing, 1.8 units per task. Units per respondent; means with
95% CIs over 20 surveys; differences paired by survey.

**Gate: PASS.** Our ranges held the truth: base units per product 96.7%, total 85% (at the limit), cut total 95%,
+20% total 90%, launch incremental 95% (cut own, launch units, cannibalization 100%).

| quantity (truth) | ours | MDCEV | Sawtooth's approach |
|---|---|---|---|
| total units (2.356) | 2.387 | 2.431 | 2.411 |
| price cut: change in total (+0.257) | +0.259 | +0.242 | **+0.142** |
| every price +20%: change in total (-0.498) | -0.506 | -0.507 | **-0.341** |
| launch: incremental units (+0.111) | +0.108 | +0.125 | **+0.180** |
| launch: cannibalization (0.354) | 0.351 | 0.334 | **0.307** |

Errors (absolute, units per respondent) and paired differences, ours minus the other:

| measure | ours | MDCEV | Sawtooth | vs Sawtooth | vs MDCEV |
|---|---|---|---|---|---|
| base units per product | 0.023 | 0.050 | 0.036 | **-0.013 [-0.016, -0.010]** | **-0.026 [-0.030, -0.023]** |
| total units | 0.082 | 0.097 | 0.096 | -0.014 [-0.028, 0.000] | -0.015 [-0.034, 0.004] |
| price cut, own product | 0.014 | 0.013 | 0.016 | -0.003 [-0.009, 0.004] | +0.001 [-0.005, 0.007] |
| price cut, category total | 0.012 | 0.015 | 0.115 | **-0.103 [-0.108, -0.098]** | -0.003 [-0.009, 0.003] |
| +20% prices, category total | 0.015 | 0.014 | 0.158 | **-0.143 [-0.153, -0.133]** | +0.001 [-0.000, 0.002] |
| launch units | 0.025 | 0.025 | 0.032 | -0.008 [-0.021, 0.005] | 0.000 [-0.004, 0.004] |
| launch incremental | 0.011 | 0.015 | 0.069 | **-0.059 [-0.065, -0.052]** | -0.005 [-0.010, 0.001] |
| launch cannibalization | 0.021 | 0.025 | 0.047 | **-0.026 [-0.034, -0.017]** | -0.005 [-0.012, 0.002] |

**Caught (Sawtooth's approach), on this truth:** every category response is off with a CI that excludes 0, in both
directions. A price cut grows the category 45% less than the truth (+0.142 vs +0.257) and a 20% rise shrinks it 32%
less (-0.341 vs -0.498): the total is pinned to a max volume taken from the survey, and only the None share can
move. A launch's incremental volume is overstated 62% (+0.180 vs +0.111) and its cannibalization understated (0.307 vs
0.354): with independent errors, the new product draws from None in proportion, as if not buying were just another
product. Total units at today's prices are right (tie): the approach fits the level it was calibrated on and
misses how it moves.

**Claims against Sawtooth's approach:** base units per product, the category's response to a price cut, to +20%
prices and to a launch (incremental and cannibalization). Ties: total units, the cut product's own change, the
launch's units.

**Against MDCEV:** base units per product only (0.023 vs 0.050: the shelf has near-duplicates, MDCEV's
independent errors stack them). The category responses tie: a proper volumetric model with a budget gets them
right with either error. So the catch is Sawtooth's setup (fixed max volume, None as a product), not logit errors.

**Scope.** One truth, built as a money-budget model with satiation; Sawtooth's approach is misspecified for it by
construction, as their setup assumes a total fixed by max volume. On a truth built their way (a fixed number of units
split by shares) their approach would be right. Which describes real buyers is the question; this test says what each
approach gets wrong if buyers have budgets and satiate. Quantities continuous; integer units not tested.
