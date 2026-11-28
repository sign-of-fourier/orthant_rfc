# T39 · MBC: panel MVP vs HB incumbents, heterogeneity vs within-occasion dependence (design draft 2026-10-28)

Status: **design draft, awaiting the user's approval.** Nothing run.

## Why

- The MBC advantage was measured against coded subsets (T2: 28 vs 146 flips at k = 6–12; T14: 50 vs 207 at
  k = 20–30). Against serial cross-effects (SCX, Sawtooth's large-menu recommendation) it is an exact tie at
  k = 20–30 (T33: 49 vs 50) and a tie on real baskets (T19). SCX at k = 6–12, where the analyst chooses between
  coded subsets and SCX, is untested.
- Every MBC test so far used pooled models on truths with no heterogeneity. T16 showed that on real basket data
  MVP's correlation was mostly household heterogeneity: HB per-household independence closed 94% of T6's gap.
- Pooled MVP's ρ mixes two sources: people who like both items (persistent tastes, across occasions) and items
  that go together on one occasion (within-occasion dependence). An HB incumbent captures the first for free.
- The CBC model (Choson, T18) separates the analogous sources with one orthant per respondent. The MBC
  counterpart, a **panel MVP**, is untested. User (2026-10-28): a slight edge is still an edge; if our approach has
  one, MBC goes that way, using the GPU backend.

## Questions

1. Does panel MVP beat the best HB incumbent (HB independent logits, HB serial cross-effects) on MBC decisions?
2. Heterogeneity hypothesis: how much of pooled MVP's edge over pooled independence is heterogeneity that HB also
   captures, and how much is within-occasion dependence that only a correlated-error model captures?
3. Does panel MVP recover the two sources separately (taste covariance vs within-occasion correlation)?
4. Panel MVP vs pooled IFM MVP: which MVP should Choson ship?

## Truth model

Respondent n, menu t, item j, bought iff U_ntj > 0:

    U_ntj = α_j + β_price · log p_tj + η_nj + ε_ntj
    η_n ~ N(0, Ω_η)    persistent tastes, fixed across a respondent's menus
    ε_nt ~ N(0, R_ε)   within-occasion dependence, redrawn each menu

Total latent variance per item matched across truths, intercepts set to T2's take rates, so marginals are
comparable and only the dependence source changes.

| truth | Ω_η (tastes) | R_ε (occasion) | what it isolates |
|---|---|---|---|
| H0 null | 0 | I | guard: no model may invent dependence |
| H1 heterogeneity only | one factor + two clusters (T14 L1/L2 shapes) | I | the T16 worry: HB should catch up |
| H2 within-occasion only | diagonal (tastes differ, unlinked) | T14 L2 clusters | dependence only a correlated-error model sees |
| H3 both | H1's shape, half the strength | H2's shape, half the strength | separation; recovery check |
| HLC logit home | diagonal | none; serial logit dependencies as T33's CL, plus random intercepts | guard: HB-SCX's home model |

## Arms (a ladder: each adds one ingredient)

| arm | heterogeneity | within-occasion dependence | source |
|---|---|---|---|
| IL pooled independent logits | no | no | T14 |
| HB-IL HB independent binary logits, full intercept covariance | yes | no | T16's incumbent |
| SCX pooled serial cross-effects | no | conditional terms | T33 |
| HB-SCX serial cross-effects, random intercepts + own price per respondent | yes | conditional terms | new; Sawtooth's spec fitted by HB |
| IFM pooled MVP (current Choson MBC plan) | no | ρ (mixes both) | T14 |
| PMVP panel MVP: Ω_η and R_ε, one GHK orthant of dim T·k per respondent | yes | ρ (separate) | new; Choson's CBC panel GHK adapted to multivariate binary |
| CS-F coded subsets | no | within blocks | T14, reference only |

Structure at k = 20–30 (decide at Step 0): Ω_η as rank-2 factor + diagonal; R_ε full. At k ≤ 12 both full.

## Decisions (scored against the truth)

- As T14 / T33: best pair, best triple, TURF-4 at base prices (single occasion).
- New, where the two sources give different answers:
  - **Same-basket add-on**: given A in this basket, which B to offer (P(B | A, same occasion)). Driven by both.
  - **Next-visit retargeting**: given A bought last visit, which B to offer next visit. Driven by tastes only;
    pooled models must treat visits as independent.
  - **Period reach**: TURF-4 by P(buys any of S in any of T = 4 visits). Heterogeneity dominates (T16's setting).

## Settings

k ∈ {8, 12, 20, 30}; N ∈ {300, 1,000} respondents × 10 menus + 4 holdout menus (as T14); 3 price levels; 10 reps
per truth × k × N. Panel orthant dimension T·k = 80–300 (T18 ran 240 on GPU).

## Metrics

- Decision flips and regret vs the truth's decision (as T14 / T33), material flips (> 0.5% regret) separately.
- Absolute error |ΔP| on pair and triple joint probabilities, same-occasion and next-visit.
- Holdout log-likelihood per menu.
- Recovery (PMVP on H1–H3): Ω_η and R_ε entries vs truth; share of pooled correlation attributed to tastes vs
  truth; 95% CI coverage.
- Points with 95% CIs, paired differences, Holm across decisions.

## Kill criteria (proposed by Claude; the user sets them)

- **Main (Q1).** Pool H1 + H2 + H3, all k, all decisions. PMVP vs the better of HB-IL and HB-SCX per decision type.
  - **WIN** if PMVP's mean regret is lower, Holm p < 0.05 (no materiality floor: the user wants any real edge).
    Reported separately as **MATERIAL** if the gap is > 0.5 pts regret or ≥ 10% fewer material flips.
  - **TIE** if not significant and the point gap is under 0.1 pts. **LOSE** if the incumbent is significantly better.
- **Heterogeneity readout (Q2), not a kill rule.** Expected if the T16 worry holds: H1, HB-IL ≈ PMVP and both beat
  IFM on next-visit and period reach; H2, IFM ≈ PMVP and both beat HB-IL. The ladder gaps (IL → HB-IL → PMVP and
  IL → IFM → PMVP) give each source's share of the win.
- **Recovery gate (Q3).** On H3, PMVP's taste share of pooled correlation within 0.1 of the truth, and ≥ 85%
  CI coverage on Ω_η and R_ε entries. Failure means PMVP's separation can't be shown to users.
- **Guards.** H0: PMVP no more than 24 flips worse than IL. HLC: PMVP no more than 24 flips worse than HB-SCX.
- **Ship rule (Q4).** PMVP becomes Choson's MBC default if it wins Q1 or ties Q1 and beats IFM on next-visit /
  period decisions; else IFM ships and PMVP goes to backlog.

## Step 0 (run first, then stop and report)

1. Panel MVP likelihood timing: eval + gradient at k = 8 (d = 80, CPU), k = 12 (d = 120) and k = 30 (d = 300) on
   T4 and H100, draws M chosen by log-likelihood stability as in T18.
2. Recovery smoke: one H3 dataset at k = 8, N = 1,000; fit PMVP, report Ω_η and R_ε vs truth.
3. HB-SCX fit time at k = 12 and 30 (CPU).
4. Cost estimate for the full grid. Approval before the full run.

## Step 0 results (2026-10-28, CPU so far; `t39.py`, `out/step0_*`)

- **Wiring.** Panel GHK vs SciPy exact MVN CDF (k = 3, T = 2, M = 16k, H1-H3): max |Δlog P| 1.4e-4; analytic
  gradient vs finite differences agree to 1e-9.
- **Likelihood timing (CPU, 2 cores, eval + gradient, H3 at the truth, 20 respondents).**

  | k | d = T·k | params | ms / respondent, M 256 / 512 | per eval at N = 1,000 | peak RSS |
  |---|---|---|---|---|---|
  | 8 | 80 | 73 | 9.7 / 14.9 | ~10 s | 0.7 GB |
  | 12 | 120 | 157 | 14.7 / 23.6 | ~15 s | 0.7 GB |
  | 30 | 300 | 556 (Ω_η rank 2) | 111 / 137 | ~111 s | 0.85 GB |

  M = 256 → 512 moves LL by 0.1 nats per respondent at k = 12: pick M on estimate stability in the GPU probe.
- **Variable order matters.** The same θ scores −41,949 under the Genz order set at the start values and −41,858
  under the order set at the truth (k = 8, N = 1,000, M = 256). A fit with the order fixed at the start converged
  29 nats below the truth's LL. Fix: refit with the order reset at the fit until LL moves < 1 nat (3 rounds here).
- **Recovery smoke (H3, k = 8, N = 1,000, M = 256, with order resets): PASS on point estimates.** 565 s CPU.
  Price −1.505 (truth −1.5); intercepts max |err| 0.039; taste variances 0.30-0.45 (truth 0.40); Ω_η off-diagonal
  mean |err| 0.013 (truth mean 0.149); R_ε off-diagonal mean |err| 0.017 (truth mean 0.136); **taste share of the
  pooled correlation 0.523, truth 0.523.** SEs / CI coverage not run in Step 0.
- **HB-SCX (CPU, while the recovery fit shared the cores).** Pooled SCX 0.5 s (k = 12), 5 s (k = 30); HB 26 / 61
  ms per iteration → 20k iterations in ~9 / ~20 min; acceptance 0.29 / 0.26. Fixed terms held at the pooled SCX
  estimates (offsets); only intercepts + own price are random.
- **GPU probe (2026-10-28, `modal_probe.py`, `out/step0_gpu.json`).** Eval + gradient, seconds
  per evaluation at N = 1,000 (measured on 200 respondents of H3 at the truth); all gradients finite; float32 and
  float64 LLs agree to 1e-6 per respondent.

  | k | H100 f64, M 256 / 512 / 1024 | T4 f32, M 256 / 512 / 1024 | LL per respondent, M 256 / 512 / 1024 |
  |---|---|---|---|
  | 12 | 0.35 / 0.32 / 0.32 | 0.58 / 1.12 / 1.49 | −62.54 / −62.53 / −62.50 |
  | 20 | 0.53 / 0.53 / 0.60 | 1.65 / 2.14 / 3.20 | −100.60 / −100.53 / −100.48 |
  | 30 | 1.05 / 1.11 / 2.01 | 5.05 / 5.83 / 8.03 | −150.26 / −150.01 / −149.91 |

  The simulated LL rises with M by 0.04 / 0.12 / 0.35 nats per respondent (256 → 1024) at k = 12 / 20 / 30: the
  log-of-average bias grows with d. H100 is overhead-bound at k ≤ 20 (flat in M), so M = 1,024 is nearly free there.
- **Proposed settings.** M = 1,024 everywhere on H100, float64. Fits with order resets ~200 evaluations: about
  1 / 1 / 2 / 7 min per N = 1,000 fit at k = 8 / 12 / 20 / 30.
- **Full-grid estimate.** 5 truths × 4 k × 2 N × 10 reps = 400 datasets. PMVP on H100: ~12 GPU-hours ≈ $45-50
  (2 containers, ~6 h wall). Sandwich SEs for the recovery gate on H3 at k = 8 / 12 only (FD Hessian costs 2 ×
  n_theta evaluations, ~37 min per fit at k = 30): ~$5. HB-IL and HB-SCX (~10-20 min each per dataset, CPU) on
  Modal CPU containers in parallel: ~200 core-hours ≈ $10. Decisions and the other arms on local CPU. Total about
  $60-65. Cheaper options: M = 512 at k = 30 (~$30 total for PMVP), or T4 float32 + float64 finish for k ≤ 20.

## Build and smoke (2026-10-28)

- **Truth structure revised before any run.** The first draft's truths (take rates rising with item index, two
  uniform halves) made the best pair the two most popular items under every truth, so any model with the right
  margins would tie. Now, fixed per k and shared by all truths and reps: take rates U(0.10, 0.40); tastes = common
  factor 0.25 + random groups of 2-4 items (+0.45); within-occasion = a separate random partition into groups of
  2-4 with strengths U(0.3, 0.8). HLC's chain dependence (1.2) runs within the occasion groups. Checked: under
  H1-H3 / HLC the best pair is no longer the top-2 popular pair, and at k = 12 / 30 add-on and retargeting picks
  differ once within-occasion dependence is present.
- **Decisions** by simulation at base prices: 400k persons × 4 visits for the truth, 200k for each model (common
  random numbers across arms), bitset counts. Anchor for add-on / retargeting = the truth's most bought item.
  HB models simulate a person from a random (respondent, posterior draw) pair, so their tastes carry across
  visits; pooled models (IL, SCX, IFM) treat visits as independent.
- **HB-SCX / HB-IL**: 20k iterations, intercept + own price random (2k, full covariance); HB-IL is the same sampler
  with the cross terms at zero. CS-F dropped from this pass (reference only; T14 has it).
- **Smoke (CPU, k = 8, N = 300, one dataset per truth, PMVP M = 256, HB 3k iterations).** Every arm runs and
  scores. Single datasets, no conclusions; the pattern so far: H1 pooled arms miss next-visit retargeting (13.9%
  regret), HB-IL does not; H2 HB-IL misses 2 decisions, pooled SCX / IFM none; HLC both independent-logit arms miss
  the bundles. PMVP: no flips on H0, H2, H3, HLC; one triple miss on H1 (22.8%). Taste share est / truth: H1 1.01 /
  1.00, H2 0.02 / 0, H3 0.63 / 0.72; H3 CI coverage 0.84 (gate 0.85; one N = 300 dataset).
- **Launched** the first pass on Modal 2026-10-28 (`modal_run.py`, results in volume t39-results).

## Reuse

T14 generator (`analysis/T14/t14.py`, extended with η_n), T33 SCX, T16 HB-IL, Choson's panel GHK and HB sampler
(`~/projects/conjoint/src/conjoint/cbc/mnp.py`, `hb.py`) adapted to multivariate binary outcomes.

## Decisions (user, 2026-10-28)

- Kill criteria as written; the user may revisit them on a close call (record any change and why before reading
  further results).
- N ∈ {300, 1,000} (both).
- 10 reps per cell.
- HB-SCX specification: pending (see below).
- **First pass (user, 2026-10-28, after Step 0):** k ∈ {8, 12, 30} (20 dropped, regroup after), M = 512, 5 reps
  per cell (150 datasets). A pilot: if a kill call is close, extend to 10 reps before deciding. Estimate ~$25
  (PMVP H100 ~4 h ≈ $17; recovery SEs ≈ $2; HB arms on Modal CPU ≈ $5).

## HB-SCX parameter count (the incumbent, not our method)

Full SCX per item j: intercept, own log-price, k − 1 cross log-prices, j − 1 conditional terms (picks of earlier
items). Total k(k + 1) + k(k − 1)/2: 100 / 222 / 610 / 1,365 at k = 8 / 12 / 20 / 30. Each respondent gives
10 binary outcomes per item (T·k = 80-300 in all), so making every term random per respondent puts 1.25-4.5x more
parameters than observations on each person and a P x P population covariance (1,365² at k = 30) in the sampler.
Proposed: intercepts + own price random (2k, full covariance), cross-prices and conditional terms pooled. The
truths put heterogeneity on intercepts only, so this is the incumbent's best feasible specification here.
For contrast, PMVP integrates tastes out: k + 1 + Ω_η + R_ε pooled parameters (k = 30: 31 + 90 + 435 = 556),
no per-respondent parameters.

## First-pass results (2026-10-28; 150 datasets, k ∈ {8, 12, 30}, N ∈ {300, 1,000}, 5 reps, M = 512)

Full tables: `out/summary.md` (`python t39.py summary`). Regret in % of the best decision's value; material flip =
regret > 0.5.

| truth | IL | SCX | IFM | HB-IL | HB-SCX | PMVP |
|---|---|---|---|---|---|---|
| H0 | 0.24 | 0.73 | 0.77 | 0.46 | 0.79 | 0.81 |
| H1 | 3.58 | 1.72 | 1.58 | 1.24 | 1.09 | 1.90 |
| H2 | 9.89 | 0.42 | 0.43 | 8.52 | 1.40 | 0.44 |
| H3 | 5.50 | 0.76 | 0.84 | 4.03 | 0.96 | 0.84 |
| HLC | 13.02 | 0.15 | 0.15 | 9.09 | 0.25 | 0.18 |

- **Q1 main: TIE (as written).** Incumbent − PMVP +0.06 pts [−0.34, +0.47], p 0.75 (90 datasets). Material flips
  PMVP 120 vs incumbent 132 of 540. By decision (Holm): turf4 +0.12 [+0.01, +0.23] Holm 0.18; turf4_period +0.03,
  Holm 0.22; retarget −0.40 [−0.79, −0.01] vs HB-IL, Holm 0.22; bundles and addon not significant. By k × N, PMVP is
  ahead at k = 8 and 12 with N = 1,000 (+0.23, +0.73 pts) and not significant elsewhere.
- **Q4 ship-rule condition: PMVP beats IFM on next-visit + period.** IFM − PMVP +0.73 [+0.21, +1.24], p 0.006,
  all from retarget (+1.44 [+0.41, +2.47]); turf4_period +0.02, n.s. Overall vs IFM −0.11, n.s.
- **Q2 heterogeneity readout.** H1 (tastes only): HB-IL/HB-SCX beat PMVP (1.24/1.09 vs 1.90; retarget 1.33 vs 1.99),
  although PMVP is the true model. H2 (occasion only): PMVP ≈ IFM ≈ pooled SCX, all far ahead of HB-IL. H3: PMVP ≈
  IFM ≈ pooled SCX, ahead of HB-SCX by 0.12. Pooled SCX (no HB) averages 0.97 over H1-H3 vs PMVP 1.06.
- **Q3 recovery.** H3 coverage 0.96 (k = 8), 0.93 (k = 12): PASS. Taste share error 0.03 at k ≤ 12: PASS; k = 30
  (rank-2 factor) 0.72 vs 0.83, error 0.11: FAIL by 0.01.
- **Guards.** H0: any-flip count PMVP 64 vs IL 39 (+25, limit +24): FAIL by one; material flips 38 vs 14 (+24): at
  the limit. PMVP's H0 regret is driven by N = 300 (0.56/1.70/1.31 at k = 8/12/30 vs IL 0.16/0.77/0.43). HLC: 33 vs
  28, PASS.
- **Status: close call.** The pre-agreed pilot rule says extend to 10 reps before deciding. Open diagnostic: why
  PMVP trails HB on H1 (its own model), e.g. the Ω_η scale at M = 512.

## Diagnostic: why PMVP trails on H1 (2026-10-28)

- Closed-form check on existing fits: PMVP ties the best arm on every |dP| at k ≤ 12; the deficit is all k = 30.
- Refits at k = 30, N = 1,000 (`modal_diag.py`, `diag_score.py`; 7 H100 fits, ~31 min, ~$2):

| fit | H1 rep 0 marg / xjoint pts | buy-rate bias pts | Ω_η diag fit/truth |
|---|---|---|---|
| first pass (rank 2, M 512) | 2.09 / 1.64 | −2.13 | 0.81 |
| rank 8, M 512 | 2.10 / 1.58 | −2.18 | 0.80 |
| full Ω, M 512 | 2.06 / 1.55 | −2.14 | 0.84 |
| rank 2, M 2,048 | 1.48 / 1.20 | −1.59 | 0.86 |
| HB-IL (first pass) | 0.51 / 0.28 | | |

- Not the rank: full Ω gains ~800 nats of simulated LL but leaves the probabilities unchanged. It is the simulated
  ML bias (log of a GHK average underestimates each history's probability): buy rates and taste variance are
  biased down, the bias grows with dimension (H1 rep 0 bias +0.05 / −0.74 / −2.13 pts at k = 8 / 12 / 30) and
  shrinks slowly with M (−25% for 4x M). All k = 30 fits also hit the 4-round order-reset cap.
- Remedy chosen (user, 2026-10-28): **PPL**, the PMVP model fit by panel pairwise likelihood (`fit_ppl`). Step 1:
  per-item probit on all menus (intercept + own log price). Step 2: each latent correlation by 1-D bivariate-probit
  ML with margins fixed (multivariate_probit's IFM pair fit): same-menu pairs give corr(η + ε), pairs across menus
  at lags 1-3 give corr(η), the same item across menus included. PSD projection of both parts, then rescaled to the
  PMVP parametrization (R unit diagonal). Exact bivariate probabilities, no simulation bias, CPU.
- Smoke, H1 k = 30 N = 1,000 rep 0 (|dP| pts marg / joint2 / xjoint): PPL 0.45 / 0.27 / 0.27, PMVP 2.09 / 1.64 /
  1.64, IFM 0.48 / 0.28 / 1.42, HB-IL 0.51 / 0.27 / 0.28. Buy-rate bias −0.19 pts, Ω_η diag ratio 1.00, taste
  share 0.99 (truth 1.00). 190 s CPU at k = 30, 15 s at k = 8.
- Primary readout from here: |dP| (`python t39.py summary_dp PPL`), regret secondary (user, 2026-10-28: regret
  mixes model error with the problem's option gaps, which the fit does not optimize).

## PPL results, all 150 datasets (2026-10-28; `out/summary_dp_PPL.md`)

Fit time (CPU, this box): 3-15 s at k = 8, ~30 s at k = 12, ~3 min at k = 30.

- **|dP| (primary), pool H1-H3, arm − PPL pts (positive: PPL better), Holm over 4 metrics:**
  - vs IFM: single item +0.001, pairs −0.003, triples −0.002 (all n.s.); next visit +0.72 [+0.61, +0.84], Holm 3e-21.
  - vs pooled SCX: same-visit ties (marg +0.035, Holm 0.04); next visit +0.81, Holm 1e-22.
  - vs HB-IL: pairs +0.26, triples +0.20 (Holm < 1e-11); next visit +0.002 n.s.; single item +0.02 n.s.
  - vs HB-SCX: pairs +0.26, triples +0.28 (Holm < 1e-17); marg +0.04 (Holm 0.04); next visit n.s.
  - vs PMVP: better on all four (+0.12 to +0.20, Holm ≤ 2e-4), all from k = 30 (tie at k ≤ 12).
  - PPL matches the best arm in every truth × metric cell; no arm beats it significantly on any metric.
- **Regret (secondary), pool H1-H3, better HB − PPL:** +0.53 pts [+0.27, +0.78], p < 1e-4 (WIN; above the 0.5
  materiality line). vs IFM +0.35, vs SCX +0.37, vs PMVP +0.46 (all p ≤ 0.01). Per decision Holm: bundle2 +0.88
  (0.055), others n.s. Mean regret by truth: H1 0.85 (best incumbent 1.09), H2 0.50 (0.42-0.44 SCX/IFM/PMVP), H3
  0.46 (0.76 SCX).
- **Guards (mean |dP| over 4 metrics):** H0, IL better by 0.014 (p 0.048), IFM/PMVP tie; HLC, ties SCX/HB-SCX/PMVP,
  beats IL and HB-IL by 0.3+. Pass.
- **Recovery:** taste share mean abs error 0.01-0.04 at every k (H3 k = 30: 0.82 vs 0.83). SE coverage not yet
  computed (two-step sandwich not implemented).
- **Caveats:** truths H0-H3 are PPL's own model family (HLC is not, and PPL ties there). The kill rules were written
  for PMVP; PPL replaces it as our arm by the user's choice of remedy (2026-10-28), not by a pre-registered rule.

## PPL standard errors (2026-10-28 / 29)

`ppl_se`: two-step sandwich. The stacked estimating equations are the per-item probit scores plus one score per
pair correlation, clustered by respondent. The pair-score derivative in the margins is by central differences. The
delta method maps to the PMVP-scale entries (Ω_η off-diagonal, R_ε off-diagonal, Ω_η diagonal; unprojected map,
equal to the projected fit to 1e-15 on the check dataset). Coverage of 95% CIs against the truth (`ppl_coverage`,
`out/ppl_se.json`, 5 datasets per row):

| truth | k | N | coverage | Ω off | R off | Ω diag | z SD |
|---|---|---|---|---|---|---|---|
| H1 | 8 | 300 | 0.963 | 0.96 | 0.95 | 1.00 | 0.87 |
| H1 | 8 | 1,000 | 0.972 | 0.96 | 0.97 | 1.00 | 0.83 |
| H1 | 12 | 300 | 0.963 | 0.96 | 0.95 | 1.00 | 0.90 |
| H1 | 12 | 1,000 | 0.969 | 0.99 | 0.94 | 1.00 | 0.90 |
| H1 | 30 | 300 | 0.958 | 0.97 | 0.95 | 1.00 | 0.97 |
| H1 | 30 | 1,000 | 0.963 | 0.97 | 0.96 | 1.00 | 0.94 |
| H3 | 8 | 300 | 0.950 | 0.95 | 0.94 | 1.00 | 0.93 |
| H3 | 8 | 1,000 | 0.950 | 0.97 | 0.91 | 1.00 | 0.90 |
| H3 | 12 | 300 | 0.938 | 0.92 | 0.94 | 1.00 | 0.96 |
| H3 | 12 | 1,000 | 0.957 | 0.96 | 0.95 | 1.00 | 0.95 |
| H3 | 30 | 300 | 0.955 | 0.95 | 0.95 | 1.00 | 0.97 |
| H3 | 30 | 1,000 | 0.948 | 0.94 | 0.95 | 1.00 | 1.00 |

- Gate (≥ 0.85): PASS in every cell, k = 30 included (PMVP: 0.96 / 0.93 at k = 8 / 12, no SEs at k = 30).
- Off-diagonals are near nominal. The Ω diagonal (taste variances) is conservative: on H3 k = 8 N = 1,000 (40
  entries), z SD 0.50, median SE 0.081 vs RMS error 0.046. The SEs are about 1.7x too wide; cause not found yet.
- SE time: 8 s at k = 8; 1.5-5 min at k = 30 (unoptimized, CPU).
