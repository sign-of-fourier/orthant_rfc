# T80 · GP taste kernel on price vs linear tastes (2026-12-15)

Question (user, 2026-12-15): a GP-style kernel in the taste covariance, compared with today's linear tastes. A small
check, not an accuracy study. Code: `t80.py`; results: `out/results.json`, `run.log`.

The error-side kernel (kernel on product error, Sigma) was T8: tied variance shares. This is the taste side.

## Design

- Tutorial design (brand 4, flavor 4, pack 2, none), price on 6 levels 1.49..2.99, coded linear. N = 300 fit +
  300 fresh respondents for holdout, T = 10, 3 products + none, random tasks. GHK M = 256, panel likelihood.
- Model L: beta_n ~ N(b, diag), variance shares (brand, flavor, pack). Today's CBC fit.
- Model K: L + per-respondent price curve g_n ~ GP(0, s^2 exp(-(p - p')^2 / 2l^2)), the same across the person's
  tasks. Two extra parameters.
- Truths: lin = tutorial truth (L correct); gp = tutorial + g_n with s = 0.8, l = 0.4. Zero-mean curve: the
  population demand curve stays linear in utility, only individual curves bend.
- Metrics: held-out panel LL on fresh respondents (K - L, per respondent, paired SE); fitted s, l; share of one
  product at its 6 prices (other two at 2.09, plus none) vs the truth's, by 200k simulated shoppers.
- 3 seeds per truth, Modal CPU (4 cores), each fit 30-50 s. Cost: cents.

## Results

| truth | seed | held-out K - L, nats (per resp, SE) | fitted s, l | share MAE L / K |
|---|---|---|---|---|
| lin | 0 | -1.9 (-0.006, 0.007) | 0.38, 0.34 | 0.20 / 0.32 pts |
| lin | 1 | +0.1 (0.000, 0.000) | 0.02 (floor), 1.69 | 1.87 / 1.92 |
| lin | 2 | -4.6 (-0.015, 0.004) | 0.29, 0.22 | 0.82 / 0.79 |
| gp | 0 | +22.6 (+0.075, 0.026) | 0.80, 0.42 | 0.52 / 0.44 |
| gp | 1 | +13.1 (+0.044, 0.020) | 0.80, 0.44 | 0.98 / 1.01 |
| gp | 2 | +10.3 (+0.034, 0.020) | 0.77, 0.38 | 1.31 / 1.33 |

- gp truth: K recovers the kernel (s 0.77-0.80 vs 0.8; l 0.38-0.44 vs 0.4) and predicts fresh respondents' choices
  better in 3 of 3 (+10 to +23 nats per 300; about 1.7-2.9 SE each).
- lin truth: K costs 0 to 4.6 nats per 300; seed 2 is a small but clear loss (3.8 SE); a spurious s of 0.3-0.4 in
  2 of 3 seeds.
- Population shares: no difference in either truth. Share errors are L 0.2-1.9 pts, K 0.3-1.9, within 0.1 pt of
  each other per seed. With a zero-mean curve, the population demand curve comes from b; L absorbs the extra
  spread into the taste SDs and error.

## Reading

On this dataset the kernel finds individual price curves when they exist, and that shows in person-level prediction
(held-out panel LL), not in population shares. It earns its two parameters only where individual response matters
(per-respondent estimates, targeting, segment price curves). A population-level curved demand curve (non-zero mean
curve) was not tested; categorical price coding already covers that.
