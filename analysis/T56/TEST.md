# T56: respondent covariates in the CBC model (C4)

Registered 2026-11-12, before the run.

## Question

Choson C4 puts respondent covariates in the panel probit: beta_n = b + Gamma z_n + eta_n, estimated jointly
(conjoint `src/conjoint/cbc/covariates.py`, `mnp.py`). Two things to learn:

1. Recovery (the gate for "yes" on /compare): are Gamma's effects, their 95% ranges and the joint test per
   covariate right on a known truth?
2. What it buys against the usual practice. Without covariates in the model, a group's shares are read by
   filtering HB logit respondent utilities to the group. Do the model's group shares (b + Gamma mean(z), spread
   Omega + Gamma C Gamma') come closer to the truth, with ranges that hold it?

## Truth

The tutorial design (4 brands, 4 flavours, 2 packs, price, none) and the tutorial's taste means, spreads and error
shares (brand 0.15, flavour 0.40, pack 0.10). N = 300, T = 10, 4 products plus none. Covariates:

- age, normal (40, 12); per SD of age: price +0.30, Nova -0.35;
- user, heavy (30%) vs light: Berry +0.50, none -0.50;
- region, four levels, no effect (the control).

20 surveys on Modal CPU. Each fit uses M = 256 and 20,000 HB iterations, as in production.

## Measures

- Joint test per covariate: power for age and user; false positives for region (should be about 5%).
- Level effects (zero-centred part-worth shifts): 95% coverage, all levels and the non-zero ones, plus the mean
  absolute error.
- Residual taste spread vs the truth sd.
- Group shares on a 4-product shelf for five groups (age halves, heavy, light, one region), against truth from
  400,000 simulated shoppers per group:
  - error, coverage and width for the model vs HB logit filtered to the group;
  - the heavy-minus-light difference the same way.

## Criteria

- Gate (recovery): non-zero effects cover at 90% or more; region false positives at 10% or less; power 80% or more
  for both real covariates.
- Claim against filtered HB logit: the paired 95% CI of the difference over surveys excludes 0 in our favour, for
  group-share error or coverage. Otherwise no claim; C4 ships as a parity add-on.

## Results

Run 2026-11-12, Modal CPU (4 cores), 20 of 20 surveys, all converged, 141 s per survey (fit, ranges, HB).
Raw: out.json, summary.json. 95% CIs over surveys.

Gate (recovery):

| measure | result | criterion | |
|---|---|---|---|
| power, age | 20 of 20 (100%) | 80% or more | met |
| power, user | 18 of 20 (90%) | 80% or more | met |
| region false positives | 3 of 20 (15%; p = 0.011, 0.045, 0.046) | 10% or less | **not met** |
| level effects, 95% coverage, non-zero | 93.5% [90.2, 96.8] | 90% or more | met |
| level effects, 95% coverage, all | 95.0% [93.7, 96.3] | | |
| level effects, mean absolute error | 0.093 [0.088, 0.098] | | |
| residual taste sd, mean absolute error | 0.095 [0.083, 0.107] | | |

Group shares, five groups, 5 shares each (4 products plus none), model vs HB logit filtered to the group:

| measure | model | HB filtered | difference |
|---|---|---|---|
| error, pts | 1.77 [1.50, 2.04] | 1.92 [1.67, 2.16] | -0.14 [-0.30, 0.01] (tie) |
| range holds truth | 91% [86, 96] | 80% [75, 85] | **+11 pts [7, 15]** |
| range width, pts | 7.8 | 5.9 | +1.9 [1.7, 2.1] |

Per group (error pts, coverage): age halves 1.7 / 89% and 1.4 / 93% vs HB 1.6 / 87% and 2.0 / 79%; heavy 2.0 / 94% vs
2.6 / 69%; light 1.5 / 90% vs 1.7 / 78%; region North (no effect) 2.2 / 89% vs 1.7 / 87%.

Heavy minus light (the segment difference a readout reports):

| measure | model | HB filtered | difference |
|---|---|---|---|
| error, pts | 2.25 [1.58, 2.93] | 3.42 [3.09, 3.75] | **-1.17 [-1.76, -0.58]** |
| range holds truth | 95% [90, 100] | 53% [48, 58] | **+42 pts [36, 48]** |

Reading:

- Recovery is good on effects, coverage and power, but the registered gate is not met: the joint test for the
  no-effect covariate rejected in 3 of 20 surveys against a 10% limit (two of the three at p = 0.045 and 0.046; the
  binomial 95% range for 3 of 20 is 3% to 38%, so 20 surveys cannot tell 15% from 5%). The chi-square Wald test on
  27 df with N = 300 is the likely cause (small-sample, many parameters). Exploratory, not registered: an F version
  (chi2/df against F(df, N - 60)) on the same p-values gives 1 of 20 for region, 20 of 20 for age, 18 of 20 for user.
  A change would need a fresh run to confirm.
- Claimable against filtered HB logit (paired CIs exclude 0): group-share ranges that hold the truth (91% vs 80%),
  and the heavy-minus-light difference: closer (2.3 vs 3.4 pts) and a range that holds it (95% vs 53%). The HB
  ranges are too narrow: posterior draws of a filtered average ignore that the group itself is a sample.
- Not claimable: group-share error (tie, -0.14 pts [-0.30, 0.01]).

## Rerun: joint test as F (registered 2026-11-12, before the run)

Change after the first run: the joint test per covariate reads the Wald statistic as F(df, respondents - parameters)
instead of chi-square(df) (conjoint `results.covariate_effects`). Fresh surveys, seeds 100-119, everything else as
above (`modal run t56.py --first 100 --tag _f`; out_f.json, summary_f.json). Criteria: region false positives 10% or
less; power 80% or more for age and user; non-zero coverage 90% or more (unchanged by the test, rechecked). The
group-share comparisons are reported again; the claims stand on whichever run is weaker.

### Rerun results

20 of 20 surveys (seeds 100-119), all converged, 152 s each.

| measure | result | criterion | |
|---|---|---|---|
| power, age / user | 100% / 90% | 80% or more | met |
| region false positives | 0 of 20 (lowest p 0.079) | 10% or less | met |
| level effects, 95% coverage, non-zero | 94.5% [90.1, 98.9] | 90% or more | met |
| level effects, mean absolute error | 0.089 [0.083, 0.094] | | |
| residual taste sd, mean absolute error | 0.087 [0.078, 0.097] | | |

| vs HB logit filtered | model | HB filtered | difference |
|---|---|---|---|
| group share error, pts | 1.49 | 1.52 | -0.03 [-0.19, 0.13] (tie) |
| group share range holds truth | 97% | 89% | **+8 pts [5, 12]** |
| heavy minus light error, pts | 2.65 | 2.93 | -0.28 [-0.92, 0.36] (tie) |
| heavy minus light range holds truth | 89% | 60% | **+29 pts [17, 41]** |

**Gate met.** Claims, on the weaker of the two runs: group-share ranges hold the truth more often (+8 pts [5, 12];
first run +11), and so do segment-difference ranges (+29 pts [17, 41]; first run +42). Not claimable: group-share
error and segment-difference error (the first run's -1.2 pts did not repeat). Our ranges are wider (8.2 vs 5.8 pts):
HB's are narrower because they leave out that the group is a sample, which is why they miss.
