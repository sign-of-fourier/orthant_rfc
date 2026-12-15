# T83 · Cost of the price kernel when there is no person-level curve (2026-12-15)

User, 2026-12-15: T82 showed the kernel's gain when the curve exists; what does it cost when it does not, including
when the average price response is curved (the known nonlinearity). Code `t83.py`; logs `fit.log`, `refit.log`;
results `out/summary.json`.

## Design

- T79 world at 20 of 60 shown, N 1,000 x 12, panel likelihood (one 240-dim orthant per respondent; T82), 3 reps.
- Truths: stress = T79's (no curve); cmean = stress + one curve shared by everyone, utility falls 1.5 per dollar
  faster above about $2 (softplus kink, width $0.20), entered relative to each SKU's base price, so the true
  diversion at base prices equals stress's. The curve changes 14% of choices.
- Arms: LP (panel probit, linear price); KP (LP + price kernel s, l); SP (LP + hinges max(0, p - knot) in the mean at
  the shown prices' quartiles $0.92, $1.37, $2.78; cmean only; no knot at the true $2).
- Metrics: T81's diversion errors (points, 95% CI over SKU x rep); held-out panel log-likelihood on 1,000 fresh
  respondents (paired, SE over respondents).
- Fits: first round from T79's per-task fits (taste SDs floored at 0.05). Several KP / SP fits stopped early, worse
  than LP though they nest it (up to 278 nats; the optimizer quits when it stalls). Refitted KP and SP from each LP
  optimum, restarting L-BFGS when it stalls (`refit`); first-round files kept as `*_first.json`. KP at s ~ 0 still
  differs from LP by a few nats: a different Genz order (simulation noise), and LP itself is not fully converged
  in r1, r2 (KP at s ~ 0 gains 8-13 nats).
- Cost: 24 H100 fits, about 96 GPU-min, about $6.60 (max $9.90).

## Results

Fitted kernel: stress s = 0.000, 0.136, 0.001; cmean s = 0.000, 0.004, 0.000. The kernel switches itself off, and
does not take up the shared curve.

| truth | metric | LP | KP | SP | KP - LP | SP - LP |
|---|---|---|---|---|---|---|
| stress | near-twin (13.3%) | 1.21 | 1.52 | | +0.30 [0.18, 0.43] | |
| stress | same-band | 0.90 | 0.85 | | -0.05 [-0.16, 0.05] | |
| stress | all-pair | 0.36 | 0.35 | | -0.01 [-0.02, -0.01] | |
| cmean | near-twin | 1.45 | 1.50 | 1.12 | +0.06 [-0.02, 0.14] | -0.32 [-0.47, -0.17] |
| cmean | same-band | 0.91 | 0.96 | 0.90 | +0.04 [-0.05, 0.13] | -0.01 [-0.13, 0.10] |
| cmean | all-pair | 0.35 | 0.35 | 0.35 | 0.00 | 0.00 |

Held-out log-likelihood, arm - LP per rep (SE): stress KP -3.3 (5.1), -10.6 (5.4), +13.2 (7.2); cmean KP -0.9
(4.0), +5.6 (3.5), -1.5 (3.6); cmean SP +66.4 (12.9), +74.2 (14.5), +70.0 (11.9).

- No curve: a cost of 0.3 pts on near-twin diversion (CI excludes 0), mostly the rep where s came out 0.14; none on
  the other metrics; held-out fit within noise.
- Shared curve: the kernel does not absorb it (s ~ 0) and costs nothing measurable. The hinges recover it: +66 to +74
  nats held-out in every rep, near-twin error down 0.3 pts.
- Beside it: on the stress truth the panel fit's near-twin error (1.2) is well below T79's per-task fit (3.8).

## Reading

On these truths, the kernel's cost when no person-level curve exists is small (0.3 pts on near-twins, nothing
elsewhere) against its gain when one does (T82: 7.6 -> 2.2). A curved average is a separate thing: it belongs in
the mean (hinges or part-worths), which held-out fit picks up clearly; the kernel leaves it alone. Held-out fit did
not detect the kernel's small cost (within 1-2 SE), so held-out LL alone would not flag it.
