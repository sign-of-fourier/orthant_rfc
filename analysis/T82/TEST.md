# T82 · Price kernel per respondent: T81 with the panel likelihood (2026-12-15)

User, 2026-12-15: T81 put the kernel inside each task; test it per respondent instead. Code `t82.py`; logs
`fit.log`, `fit_r1.log`; results `out/summary.json`.

## Design

- Data: T81's gp truth (T79 world, 20 of 60 shown, N 1,000 x 12, stress shares + per-respondent price curve
  s 0.8, l $0.30), reps 0-2. Metrics as T81 (absolute error, points, 95% CI by bootstrap over SKU x rep).
- Panel likelihood: one orthant per respondent over 12 tasks x 20 differences = 240 dims. Asc and price tastes and
  the kernel link all of a respondent's tasks; error shares stay within a task. GHK M = 1,024, Genz order at start.
- Arms: LP = panel probit (tastes diagonal, variance shares); KP = LP + kernel over every product the respondent saw
  (s, l shared by everyone). T81's per-task L, K and HB beside them. Starts: T81's per-task L fit; KP adds s 0.3,
  l 0.5. LP r1 failed from that start (covariance not positive definite in a line search; the start had price taste
  SD 0) and was refitted from KP r1's theta without the kernel.
- Not run: the stress truth (no-harm guard for KP in panel form).
- Cost: 7 H100 fits, 1.6-2.9 min each (0.8 s per likelihood + gradient), about $1.30 (max $11.85).

## Results (gp truth)

- KP recovers the kernel: (s, l) = (0.76, 0.33), (0.86, 0.32), (0.75, 0.29) vs (0.8, 0.30). Likelihood better than
  LP by 243, 185, 238 nats (N 1,000).

| metric (truth mean) | LP | KP | per-task L (T81) | per-task K (T81) | HB |
|---|---|---|---|---|---|
| near-twin (17.0%) | 7.56 | **2.22** | 5.07 | 6.00 | 9.27 |
| same-band, other mfr (11.5%) | 2.20 | **1.01** | 3.31 | 3.13 | 1.89 |
| all-pair | 0.49 | **0.36** | 0.56 | 0.60 | 0.76 |

- LP - KP: near-twin +5.34 [4.82, 5.88]; same-band +1.19 [0.93, 1.45]; all-pair +0.14 [0.13, 0.15].
- HB - KP: near-twin +7.05 [6.37, 7.76]; same-band +0.89 [0.60, 1.17]; all-pair +0.41 [0.39, 0.42].
- HB - LP: near-twin +1.71 [1.29, 2.12]; same-band -0.30 [-0.65, 0.02].
- Without the kernel the panel fit is worse on near-twins than the per-task fit (7.56 vs 5.07): with the curve
  missing, the persistent same-price correlation is put into other parameters.

## Reading

On this truth, the kernel in the panel likelihood finds the price pattern and cuts near-twin diversion error from
7.6 (panel without kernel) and 9.3 (HB) to 2.2 points; it also takes the same-band metric back from HB. In T81 the
same kernel in the per-task likelihood found nothing: the signal is the respondent's consistency across tasks, which
only the panel likelihood sees. Fits take 2-3 min on an H100. The truth here is the kernel model's own; the stress
truth (no curve) is the open guard.
