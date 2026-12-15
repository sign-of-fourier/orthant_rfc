# T84 · HB logit with part-worth price vs the price kernel

**Question.** T82's price kernel beat HB logit with one price slope per person. Does HB with part-worth price (each
person's own utility at price points, so their curve can bend) close the gap?

**Set-up.** T81/T82 data: T79 world (60 SKUs, 20 shown + none, N 1,000 x 12), gp truth (each respondent's price
response bends: s 0.8, l $0.30), reps 0-2. HBPW: T29's sampler, 60 SKU constants + per-person utility at 6 price
points (quantiles of the shown prices: $0.47, 0.80-0.83, 1.16, 1.87, 3.00, 8.50), linear between points, lowest held
at 0; full 65 x 65 covariance; 20,000 iterations. Linear price lies in its span, so it nests T82's HB. KP / LP: T82's
panel fits with and without the kernel. Score: T82's (diversion on the full shelf at base prices vs the truth,
200,000 simulated shoppers; absolute error in points; paired bootstrap 95% CI over SKUs x reps).

**Result.**

| metric (truth) | KP | LP | HB linear price | HB part-worth price |
|---|---|---|---|---|
| near-twin (17.0%) | **2.22** | 7.56 | 9.27 | 8.37 |
| same price, other manufacturer (11.5%) | **1.01** | 2.20 | 1.89 | 1.78 |
| all pairs | **0.36** | 0.49 | 0.76 | 0.74 |

- HB part-worth minus KP: near-twin +6.16 [5.48, 6.84]; same-price +0.77 [0.50, 1.04]; all pairs +0.38 [0.37, 0.40].
- Part-worth price helps HB a little: near-twin 0.90 better [0.65, 1.19] than linear price; same-price +0.11
  [-0.12, 0.33] (no clear change); all pairs 0.02 [0.01, 0.04].
- HB part-worth vs LP (our panel fit without the kernel): worse on near-twin (+0.81 [0.31, 1.28]) and all pairs, better
  on same-price (-0.42 [-0.76, -0.04]).

**Why.** Part-worth price lets each person's curve bend, but HB logit still draws an independent error for every
product, so two products at the same price only move together through the tastes; with 12 tasks the 65 x 65
covariance learns little of that. The kernel puts "close in price, move together" into the covariance directly with
two parameters.

**Scope.** One truth (a person-level price curve of this shape), one design, 3 reps. 6 price points at quantiles; a
different number or placement was not tried. The cost of the kernel when there is no curve is T83.

Cost: 3 T4 fits, 1.4-1.5 min each, about $0.05 (stated maximum $4.94 on H100s; run on T4 as T81's HB was).
