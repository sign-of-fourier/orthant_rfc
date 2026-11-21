# T66: does a full-likelihood fit beat the pairwise fit (PPL) on large menus?

Registered 2026-11-21 (step 0 requested by the user; criteria for the rest not set).

## Why

Choson's MBC fit (PPL) estimates the panel menu probit from bivariate probabilities: each correlation by its own
1-D fit, then a projection to valid matrices. Composite-likelihood theory says this is consistent but not efficient.
The published efficiency comparisons for multivariate probit (Bhat's MACML work; the review by Varin, Reid and
Firth 2011) find small losses, but at small dimensions. Cox and Reid (2004) show the loss can be large in other
settings. Whether it grows with k is not known. The full fit T39 tried (PMVP, simulated ML by GHK) lost to PPL at
k = 30, because of simulated-likelihood bias that grows with dimension (T39 "Diagnostic"), not because of the model.
So the comparison needs a full-likelihood fit with no such bias.

## Arm

Gibbs data augmentation for the same model (`t66.py` `fit_gibbs`): U = alpha + b log p + eta_n + eps_nt, eta ~
N(0, Om), eps ~ N(0, Sigma), y = 1(U > 0). Latent utilities drawn item by item from truncated normals, then eta, then
(alpha, b) by GLS, then Om and Sigma from inverse-Wishart. Sigma is left unrestricted and each kept draw is
rescaled so R = cor(Sigma) has a unit diagonal (Edwards and Allenby 2003; bayesm rmvpGibbs). No log of a simulated
average, so no simulated-ML bias; the cost is mixing. Point estimate: posterior means of the identified alpha, Om
and R. Also scored: the posterior predictive (people spread over 100 kept draws).

## Step 0 (run, then stop and report)

T39's H1 dataset at k = 30, N = 1,000, rep 0. That is the cell where PMVP lost (marg |dP| 2.09 pts) and PPL did 0.45
/ 0.27 / 0.27 (marg / pair / next-visit). 20,000 sweeps, 10,000 burn-in, every 100th kept. Scored with T39's
scoring and common random numbers, so it can be read against the stored PPL and PMVP scores directly.
Reported: seconds, trace of the identified scale (alpha mean, Om diagonal) for mixing, |dP|, buy-rate bias, taste
share, Om / R off-diagonal error. One Modal CPU container (4 cores), 2,400 s timeout, no retries: maximum
2,400 s x $0.0000702 = $0.17.

Readout, not a verdict: one dataset says nothing about a win. Step 0 shows whether the Gibbs fit has the bias PMVP
had, and what it costs. If it runs clean at about PPL's error, the next step is a registered comparison over T39's
H1 and H3 datasets at k = 30, then k = 60 / 100 (T63's), where the pairwise fit's efficiency loss would show if it
grows with k.

## Step 0 result (2026-11-21, about $0.07; `out_step0.json`)

876 s for 20,000 sweeps on 4 CPU cores (44 ms per sweep at k = 30, N = 1,000). Mixing: the identified scale settled
by sweep 2,000 and stayed there (Om diagonal 0.79-0.84 against the truth's 0.80; price coefficient -1.51 to -1.54
against -1.5), so 10,000 burn-in was more than enough here.

| H1, k = 30, N = 1,000, rep 0 | marg | pair | next-visit | buy-rate bias | Om off err | R off err | taste share (truth 1.0) |
|---|---|---|---|---|---|---|---|
| Gibbs, posterior mean | 0.473 | 0.265 | 0.246 | -0.02 | 0.025 | 0.021 | 0.994 |
| Gibbs, predictive | 0.484 | 0.261 | 0.238 | -0.04 | | | |
| PPL (T39) | 0.452 | 0.273 | 0.267 | | 0.029 | 0.023 | 0.993 |
| PMVP (T39) | 2.09 | 1.635 | 1.643 | -2.13 | 0.118 | 0.022 | 1.022 |

(|dP| in pts.) The Gibbs fit has none of PMVP's bias (-0.02 pts against -2.13), which confirms the T39 diagnosis: that
loss came from the simulated likelihood, not from the model. On this one dataset Gibbs and PPL are about equal:
Gibbs slightly better on pairs and next-visit (0.02 pts), slightly worse on item rates (0.02 pts). One dataset,
no interval; not a comparison. The open question is k = 60 / 100.

## Step 0b: timing at k = 100 (2026-11-21, about $0.03; `out_step0b.json`)

T63's H3 rep 0 dataset (k = 100, N = 1,000, first 10 menus), 2,000 sweeps on 4 CPU cores: 317 s, 0.158 s per
sweep (a third of the 0.5 s extrapolated from k = 30). 10,000 sweeps would be about 26 minutes, 20,000 about 53.

Not settled at 2,000 sweeps. The Om diagonal sat at 0.49-0.50 from sweep 750 on, against the truth's 0.40, while
the item intercept mean was still drifting (-0.92 to -0.88) and the unidentified scale of Sigma still falling (0.18 to
0.17; 0.25 at k = 30). With an unrestricted Sigma and a fixed inverse-Wishart prior (scale I), a falling scale makes
the prior relatively stronger: its pull on the identified Om diagonal is about +0.03 now (prior scale / (nu - k - 1)
/ scale^2) and grows as the scale falls. That accounts for part of the +0.10, not all; the rest may be burn-in.
Known weakness of the unidentified sampler at high dimension (Imai and van Dyk 2005; Talhouk, Doucet and Murphy
2012); the remedy is a scale-fixing step (parameter-expanded data augmentation) so the prior acts on the identified
scale.

## Step 0c: scale-fixed fit at k = 100 (2026-11-21, about $0.10; `out_step0c.json`)

Parameter-expanded step for R added (`fit_gibbs(px=True)`, now the default). T63's H3 rep 0 dataset, 10,000 sweeps
(5,000 burn-in, every 50th kept): 1,438 s, 0.144 s per sweep. Settled by sweep 500 and flat after (Om diagonal
0.318-0.333, intercept mean -0.82 to -0.86, price -1.46).

| H3, k = 100, N = 1,000, rep 0 | marg | pair | triple | next-visit | mean regret, 6 decisions | buy-rate bias | taste share (truth 0.942) |
|---|---|---|---|---|---|---|---|
| Gibbs (scale-fixed) | 0.461 | 0.235 | 0.102 | 0.210 | 0.50 | -0.23 | 0.943 |
| PPL (T63) | 0.567 | 0.258 | 0.109 | 0.236 | 0.63 | | |

(|dP| and regret in pts; regret per decision: Gibbs 0 / 0 / 0.33 / 0 / 2.57 / 0.09, PPL 0 / 3.39 / 0.28 / 0 / 0 / 0.10
for pair / triple / TURF-4 / add-on / retargeting / period reach.) The step 0b drift is gone. Gibbs is closer than
PPL on all four |dP| measures on this dataset, by 0.01-0.11 pts. Regret differences are single-decision flips in
both directions. One dataset: a readout, not a comparison.

Open: the Om diagonal settled at 0.327 against the truth's 0.40, low by 0.07, while the off-diagonals (error 0.015)
and the taste share are right. The cause is not known. The prior on Om (inverse-Wishart, scale I) would pull it up,
not down. To check: PPL's Om diagonal on the same dataset, and a second chain.

## Comparison (registered 2026-11-21; criteria per T63, set by the user)

Gibbs (scale-fixed, 10,000 sweeps, 5,000 burn-in, every 50th kept; posterior-mean point estimate) on T63's 10 H3
datasets: 5 at k = 100 / N = 1,000 and 5 at k = 60 / N = 300, fit on the first 10 menus. Scored exactly as T63's arms
(truth decisions with T63's seed, common random numbers, greedy TURF-4 at k = 100), paired with T63's stored PPL
scores.

- **Main, each cell separately.** Per decision type, PPL - Gibbs regret (> 0: Gibbs better): WIN if positive at
  Holm p < 0.05 (MATERIAL if > 0.5 pts or >= 10% fewer material flips); TIE if not significant and under 0.1 pts;
  LOSE if PPL significantly better; otherwise inconclusive. Points with 95% CIs.
- **Reported.** |dP| (item, pair, triple, next-visit) paired differences with 95% CIs; buy-rate bias; Om diagonal
  against the truth's 0.40 (the step 0c gap); taste share.
- With 5 datasets per cell the per-decision test is underpowered (T63); the |dP| comparison is the sharper readout.
  Claims about H3 at these two cells only.
- Cost: 10 Modal CPU containers (4 cores), timeouts 2,400 s at k = 100 and 600 s at k = 60, no retries: maximum
  5 x 2,400 + 5 x 600 = 15,000 s x $0.0000702 = $1.05; expected about $0.65. `t66.py::grid`, `out/scores/`,
  `out/summary.md`.

## Comparison result (2026-11-21, about $0.64; `out/scores/`, `out/summary.md`)

10 of 10 jobs, none near the timeouts (k = 100: 1,175-1,603 s; k = 60 / N = 300: 324-524 s).

**Decisions: no WIN and no LOSE in either cell.** k = 100: TIE on TURF-4, add-on and period reach, the other three
inconclusive; mean regret over decisions Gibbs 0.63, PPL 0.80, PPL - Gibbs +0.17 [-0.41, +0.76]. k = 60 / N = 300: TIE
on TURF-4, add-on and period reach; mean regret 1.62 vs 2.38, +0.76 [-1.22, +2.74]. Underpowered at 5 datasets, as
registered.

**Probabilities: Gibbs closer on joint probabilities in both cells, by small amounts** (PPL - Gibbs |dP|, pts):

| | k = 100 / N = 1,000 | k = 60 / N = 300 |
|---|---|---|
| items | +0.020 [-0.041, +0.080] | -0.011 [-0.053, +0.032] |
| pairs | +0.009 [+0.000, +0.019] | +0.018 [+0.009, +0.027] |
| triples | +0.004 [+0.002, +0.006] | +0.012 [+0.005, +0.019] |
| next-visit | +0.009 [-0.002, +0.021] | +0.014 [+0.005, +0.024] |

That is 2-7% of PPL's error. The gap is larger at the smaller sample (N = 300), as efficiency would predict, and not
larger at k = 100 than at k = 60 here. k = 30 has one dataset (step 0: +0.008 pairs, +0.021 next-visit), so no trend
in k can be read from this.

**Cost: the same as the test-code PPL, far slower than the product's.** Gibbs fit 1,404 s at k = 100 (T39's
`fit_ppl`, the test implementation, 1,457 s in T63 step 0); 367 s at k = 60 / N = 300 (about 400 s). Choson's PPL
(`conjoint.mbc.ppl`) takes 3.4 s at k = 30, N = 1,000 against Gibbs' 876 s: about 250x. Corrected 2026-11-21; the
first version of this section said "the same as PPL". Gibbs also returns posterior draws, so ranges come with the fit.

**Recovery.** Buy-rate bias -0.07 pts (k = 100), +0.36 (k = 60 / N = 300). Taste share 0.946 vs 0.942 and 0.925 vs
0.921. **Om diagonal low in all 10 datasets**: 0.313-0.328 against the truth's 0.40, both cells, so it is the fit,
not the data. The off-diagonals and the taste share are right, and the probability errors are not hurt by it on these
truths, but each item's own persistent taste is under-stated by about a fifth. Cause not found. A candidate to check
first: the inverse-Wishart prior on Om, known to distort variances at high dimension (Alvarez, Niemi and Simpson
2014); a separation-strategy prior (scale and correlation apart) would test it.

**Reading.** On H3 at these two cells, the full-likelihood fit is slightly more accurate than the pairwise fit on
joint probabilities, at about 250x the product fit's CPU time, with no decision-level difference detectable at 5 datasets. Claims about
these truths and cells only.
