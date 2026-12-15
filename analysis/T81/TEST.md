# T81 · Price kernel on near-twin diversion (T79 world, 20 of 60 shown) (2026-12-15)

Follow-up to T80 at T79's scale (user, 2026-12-15). Code `t81.py`; logs `fit.log`; results `out/summary.json`.

## Design

- World, design, fit and metric: T79 at k = 20 (60 dunnhumby soft-drink SKUs + none, N 1,000 x 12, 20 shown per
  task, prices base x 0.8-1.2, per-task composite probit on an H100, HB logit on a T4, 3 reps).
- Arms: L = T79's probit (asc + price tastes, diagonal, variance shares mfr / sub / cell / product); K = L + price
  kernel s^2 exp(-(p - p')^2 / 2 l^2) over the shown SKUs in each task's covariance (2 parameters); HB = T79's.
- Truths: stress = T79's (reuses its k = 20 data, L and HB fits); gp = the same draws plus a per-respondent price
  curve g_n ~ GP(0, s 0.8, l $0.30), fixed across the respondent's tasks. Prices sit in size bands (0.58, ~1.1,
  ~1.9, ~3.2), so g links same-band SKUs across manufacturers.
- Metrics (absolute error, points, 95% CI by bootstrap over SKU x rep): near-twin diversion (T79); same-band
  diversion = share of a removed SKU going to other manufacturers' SKUs within $0.15 of its price; all-pair.
- Cost: 9 H100 fits 2.8-3.9 min, 3 T4 HB 1.8 min, one likelihood check: about $2.10 (max $6.85).

## Results

| truth | metric (truth mean) | L | K | HB | L - K | HB - K |
|---|---|---|---|---|---|---|
| stress | near-twin (13.3%) | 3.84 | 4.09 | 7.16 | -0.25 [-0.57, 0.07] | +3.07 [2.35, 3.78] |
| stress | same-band (8.8%) | 1.16 | 1.28 | 1.58 | -0.12 [-0.28, 0.04] | +0.30 [0.03, 0.58] |
| stress | all-pair | 0.49 | 0.50 | 0.76 | -0.01 [-0.01, 0.00] | +0.26 [0.24, 0.28] |
| gp | near-twin (17.0%) | 5.07 | 6.00 | 9.27 | -0.92 [-1.73, -0.17] | +3.27 [2.17, 4.23] |
| gp | same-band (11.5%) | 3.31 | 3.13 | **1.89** | +0.19 [0.01, 0.36] | -1.24 [-1.65, -0.84] |
| gp | all-pair | 0.56 | 0.60 | 0.76 | -0.04 [-0.06, -0.01] | +0.17 [0.13, 0.20] |

- K did not recover the curve: fitted (s, l) = (0.03, 0.09), (1.32, 0.03), (0.12, 0.02) vs (0.8, 0.30). Its
  likelihood equals L's (within 1.3 nats per rep, both ways; K nests L, so the -1.3 is optimizer noise at the
  1,000-iteration cap).
- Likelihood check (gp r0, `t81.py diag`): at the true parameters the kernel is worth 46 nats (30,737 vs 30,783),
  but the L fit reaches 30,675, 62 nats better than truth + kernel; adding the true kernel to the L fit costs 38.
  In the per-task likelihood, L's cell share (0.25 -> 0.57) and taste SDs absorb the curve.
- Near-twin diversion: the probit's edge over HB holds under both truths (+3.1, +3.3 pts vs K; L better still).
  K is 0.9 pts worse than L under gp [0.2, 1.7].
- Same-band diversion under gp: HB is best, 1.2-1.4 pts ahead of both probits. HB's full taste covariance (Wishart)
  learns that a person's tastes for same-price SKUs move together across tasks; L's diagonal tastes cannot, and the
  per-task likelihood sees one task at a time, so the persistence that identifies the curve is not used.
- Fit time: K 2.8-3.9 min, L (T79) 2.8-3.9 min: no speed difference.

## Reading

On this dataset the price kernel adds nothing under the per-task fit and costs a little on near-twins. The curve's
signal is persistence across a person's tasks; the per-task composite likelihood drops that link, and inside one
task L's shares and SDs mimic it. Not tested: the panel likelihood (one orthant per respondent, 12 x 20 = 240 dims,
T18 scale), which uses the cross-task link and is where a taste kernel could be identified; a full or factor taste
covariance for L, which is the direct answer to HB's same-band win.
