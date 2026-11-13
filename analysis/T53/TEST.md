# T53: latent class probit (C2) vs latent class logit

Registered 2026-11-13, before the run.

## Question

Choson C2 fits a latent class version of our CBC probit (conjoint `src/conjoint/cbc/latent.py`): classes with their
own mean tastes, a shared spread within each class, switching shared or each class's own; one GHK orthant per
respondent per class; mixture likelihood maximised directly, best of two starts. Latent class logit
(`cbc/lclogit.py`, EM, best of 5 starts) is built only as the comparison (user 2026-11-12: probit versions, not parity).

1. Recovery (the gate for "yes" on /compare): class sizes and memberships on a known segmented truth.
2. What the probit version buys over latent class logit: held-out choices, class recovery, shares per class and for
   the market on a shelf with a near-duplicate.
3. Condition B only: does class-specific switching buy anything when the truth has it?

## Truth

Tutorial design (4 brands, 4 flavours, 2 packs, price, none). N = 300, T = 10, 4 products plus none; the last task
held out. Three classes, sizes 50 / 30 / 20%: brand-led and price-tolerant; flavour seekers, price-sensitive;
cheapest wins (means in t53.py `B`). Spread within a class 0.3 on every taste.

- Condition A: every class switches the tutorial's way (error shares brand 0.15, flavour 0.40, pack 0.10).
- Condition B: each class its own (class 1 brand 0.45; class 2 flavour 0.50; class 3 the tutorial's).

20 surveys per condition (seeds 0-19, 100-119) on Modal CPU, M = 256, HB 20,000 iterations. Shelf: 6 products
including Volt Berry in two packs (near-duplicates). True shares from 400,000 simulated shoppers per class.

Fits per survey: one-class probit, HB logit, latent class probit S = 3 (shared switching), latent class logit
S = 2, 3, 4. Condition A adds latent class probit S = 2 and 4 (BIC over S); condition B adds S = 3 by class.

## Measures

- Held-out task log-likelihood and hit rate: latent class probit, latent class logit, one-class probit, HB logit.
- Class recovery (fitted classes matched to true ones by the Hungarian method): adjusted Rand index, class size
  error and 95% coverage (probit), class mean taste error (probit; the logit's tastes are on another scale).
- Shares per class on the shelf: mean absolute error, coverage of the probit's 95% ranges.
- Market shares (classes weighted by their sizes; one-class probit and HB logit for reference): error.
- BIC's choice of S among 1-4, both models (condition A).
- Condition B: by-class vs shared switching on held-out LL and class shares; how often BIC prefers by class.

## Criteria

- Gate (condition A): class sizes covered 85% or more; mean adjusted Rand 0.5 or more.
- Claims against latent class logit: the paired 95% CI over surveys excludes 0 in our favour, per measure (held-out
  LL, class-share error, market-share error, adjusted Rand, size error); otherwise no claim on that measure.
- By-class switching: claimed only if its paired CI against shared switching excludes 0 in condition B.

## Before registration

Wiring and sanity runs at full size, low draws (seeds 900-901, 1000-1001; not part of the test) found two fit
problems, fixed before this registration: a single k-means start settled on worse optima (now best of k-means and a
logit-mixture start), and a small class could run its tastes to infinity (now boxed at 10 utility units across each
attribute's range, flagged when hit). After the fixes, on those 4 surveys: held-out LL ahead or tied in 3,
behind in 1; BIC chose 2 classes, not 3, in both condition A surveys.

## Condition C (registered 2026-11-13, after the A / B results, before its run)

User, 2026-11-13: test where the edge should grow. Latent class logit assumes everyone in a class has the same
tastes; condition C keeps condition A's truth (shared switching, same classes and means) with the spread within a
class raised from 0.3 to 0.8 on every taste. 20 surveys, seeds 200-219, the same fits as condition A without the
extra S = 2 / 4 probit fits (BIC over S is not asked here). Same measures and claim rule (paired 95% CI against latent
class logit excludes 0 in our favour); gate as condition A. Question: does the edge over latent class logit grow
from condition A? Compared descriptively (A and C are different surveys); a growth claim needs C's CI above A's mean.
Output: `out_c.json`, `summary_c.json`, `run_c.txt`.

## Results (2026-11-13; `summary.json`, `out.json`, `run.txt`)

All 40 surveys ran; every fit converged. Fit time per survey on Modal CPU (4 cores): latent class probit S = 3
about 11-12 min, latent class logit S = 2-4 together about 0.5 min. Means with 95% CIs over 20 surveys;
differences paired by survey.

**Gate (condition A): PASS.** Class sizes covered 95% [88, 100] (limit 85%); mean adjusted Rand 0.59 [0.57, 0.61]
(limit 0.5). Size error 4.0 pts; class mean taste error 0.17. Condition B (not gated): covered 90%, Rand 0.53.

| measure | A: LC probit | A: LC logit | A: diff [95% CI] | B: LC probit | B: LC logit | B: diff [95% CI] |
|---|---|---|---|---|---|---|
| held-out LL (300 resp.) | -358.9 | -362.0 | **+3.2 [1.5, 4.8]** | -363.7 | -366.9 | **+3.2 [1.7, 4.7]** |
| held-out hit rate | 50.9% | 50.5% | | 51.1% | 50.8% | |
| adjusted Rand | 0.590 | 0.568 | **+0.021 [0.001, 0.041]** | 0.527 | 0.527 | 0.000 [-0.032, 0.032] |
| class size error, pts | 4.0 | 4.7 | -0.7 [-1.8, 0.4] | 6.2 | 6.4 | -0.3 [-1.9, 1.3] |
| class shares MAE, pts | 1.93 | 2.47 | **-0.54 [-0.85, -0.23]** | 2.71 | 3.04 | -0.33 [-1.22, 0.56] |
| market shares MAE, pts | 0.91 | 1.35 | **-0.44 [-0.63, -0.25]** | 0.99 | 1.19 | -0.20 [-0.43, 0.04] |

Class-share 95% ranges held the truth 97% (A) and 93% (B).

Reference models: held-out LL, one-class probit -368.7 (A) / -373.5 (B), HB logit -369.1 / -372.1. LC probit vs HB
logit: +10.2 [7.8, 12.6] (A), +8.5 [6.9, 10.0] (B). Market shares MAE: one-class probit 2.08 / 1.99, HB logit
1.01 / 1.03; LC probit vs HB logit -0.10 [-0.23, 0.04] (A), -0.04 [-0.18, 0.10] (B), a tie.

**Claims against latent class logit:** held-out choices in both conditions; in condition A (shared switching) also
class shares, market shares and adjusted Rand (the last barely). Class size error: no claim. Condition B: held-out
only.

**BIC's choice of S (truth 3).** Condition A: probit picked 2 in 16 of 20, 3 in 4; logit picked 3 in 16, 2 in 4.
Condition B (S = 1 and 3 only for the probit): 3 in 19 of 20. A possible reading (not tested): the probit's within-class spread absorbs the smallest
class (20%) often enough that BIC prefers fewer classes. Reported, not gated; BIC is shown beside one class, not used
to choose S for the user.

**By-class switching (condition B): no claim.** Against shared switching, held-out LL -1.0 [-2.2, 0.2], class
shares +0.35 pts [-0.22, 0.93]; BIC preferred by class in 0 of 20. With 10 tasks per respondent and 3 classes, the
extra share parameters per class are not identified well enough to help.

## Condition C results (2026-11-13; `summary_c.json`, `out_c.json`, `run_c_full.txt`)

20 of 20 surveys ran and converged; latent class probit fit about 7.5 min per survey on Modal CPU (4 cores).
Paired 95% CIs over the 20 surveys.

| measure | LC probit | LC logit | diff [95% CI] | condition A diff (mean) |
|---|---|---|---|---|
| held-out LL (300 resp.) | | | **+32.7 [29.2, 36.2]** | +3.2 |
| held-out hit rate | 51.0% | 45.9% | | 50.9 vs 50.5% |
| adjusted Rand | 0.29 | 0.22 | **+0.07 [0.03, 0.11]** | +0.02 |
| class size error, pts | 10.1 | 12.3 | -2.2 [-4.4, 0.1] | -0.7 |
| class shares MAE, pts | 5.06 | 5.39 | -0.34 [-1.42, 0.75] | -0.54 |
| market shares MAE, pts | 1.07 | 1.64 | **-0.57 [-0.76, -0.39]** | -0.44 |

**Gate (as condition A): FAIL in C.** Class sizes covered 75% [60, 90] (limit 85%); adjusted Rand 0.29 (limit
0.5). At a spread of 0.8 the classes overlap heavily: no method separates the respondents well, and our class-size
ranges are too narrow there. Class-share ranges held the truth 80%.

**Claims against latent class logit (C):** held-out choices, adjusted Rand and market shares. Class shares and
size error tie. **Growth from A (registered rule: C's CI above A's mean):** held-out LL yes (+32.7 [29.2, 36.2] vs
+3.2) and adjusted Rand yes ([0.03, 0.11] vs 0.02); market shares no (CI [-0.76, -0.39] includes A's -0.44).

Latent class logit breaks down on held-out choices here: hit rate 45.9% vs 50.7-51.0% for every probit fit and HB
logit, and its market-share error (1.64 pts) equals the one-class probit's. Our latent class probit ties HB logit on
held-out (+0.1 [-1.2, 1.5]) and on market shares (+0.08 pts [-0.03, 0.19]): with this much spread inside classes,
the classes add little over a continuous taste distribution.

BIC: our probit picks 1 class in 19 of 20 (truth 3, heavily overlapping); latent class logit picks 4 (the most
offered) in 20 of 20, using extra classes to stand in for the spread it cannot model.

