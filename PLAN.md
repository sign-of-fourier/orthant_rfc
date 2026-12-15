# Plan: where multivariate probit beats incumbent choice methods

Status 2026-10-24: T1–T3, T5, T6, T14 PASS. T7, T8, T9, T11 FAIL. T13 KILL. T10 Part A inconclusive, Part B
paused. T4 paused. T15: D1 PASS / D4 SOFT FAIL, S0 guard pass. T16 FAIL (T6's win is heterogeneity). T17 stopped (power check FAIL). T18 PASS (A and B). T19: MVP ≫ independence, ≈ cross-effects logit (no win). T20–T22, T24:
see Open. T23 has no write-up yet. T25: MNP evaluators beat logit and RFC. T26: the simulator screen beats the
engine screen. T27 (exploratory): the engine as an MNP likelihood beats OVUS; near-1 nests need a fix. T31-T37: see Closed;
T38 open.

- **Each test's full write-up** (design, kill criteria, user decisions, results) is in `analysis/T<n>/TEST.md`.
  T1–T3 are in their own DESIGN.md / RESULTS.md, with the original plan and history in [HISTORY.md](HISTORY.md).
- **Related documents.** Model catalog: [MODELS.md](MODELS.md). Backlog: [BACKLOG.md](BACKLOG.md). Search and
  error vs speed: [SEARCH.md](SEARCH.md).
- **Rules.**
  - Kill criteria are set by the user; nothing runs until they are filled in.
  - Scope is strict: if a test suggests expanding it, stop and ask (no new arms, truths or metrics).
  - The earlier product and working notes moved to `PRODUCT_NOTES.md`. They cover machine limits, the orthant
    backend, and style rules, and still apply.

## Context

- **Engine.** A GPU MVN orthant engine: a deterministic approximation, about
  70–150× faster than QMC Sobol for n = 4 to about 128. It is deployed on a
  model backend API. For small tasks, the same code ships as a local `.so`
  (`multivariate_probit.orthant`; see `rfc.orthant_cdf`).
- **Library.** `multivariate_probit` 0.2.3: sklearn-style, cross-fit IFM.
- **Aim.** Find where multivariate probit (MVP) beats the methods incumbent
  platforms use (Sawtooth: HB-MNL, RFC simulation, MBC combinatorial coding),
  and where the engine is what makes MVP feasible.
- **Settled, not re-tested.** The engine envelope: smoothness, accuracy at
  negative correlation, and error on small probabilities. The engine is used
  as-is. No accuracy sweeps of the engine.

## Three questions (kept separate in every write-up)

- **Q1. Model.** Is MVP better than, or as good as, the incumbent's model (RFC
  in CBC, coded subsets in MBC)? Parity counts if MVP is explainable or faster.
- **Q2. Estimator.** Is full MLE better than IFM? IFM does not apply to CBC
  single-choice data. There, the probit is fitted by full MLE or a substitute
  (GHK, Gibbs data augmentation, MACML).
- **Q3. Speed.** What does the engine buy in time-to-decision against scalable
  incumbent methods?

## Terminology

- **Linked set:** items whose choices are actually dependent in the data. A
  property of the data.
- **Coded subset:** items the analyst codes combinatorially (Sawtooth MBC),
  capped at about 5 binary items (≤ ~36 combinations recommended; ≥ ~75 too
  sparse). A modeling choice.
  Sawtooth's own wording (checked 2026-10-24): Orme (2010, *Menu-Based Choice Modeling Using Traditional Tools*) calls the exhaustive-alternatives (combinatorial) model "practically limited to use with smaller menu problems that don't include very many options", skipped it at 256 combinations ("huge data matrices and glacial run times") and recommends the serial cross-effects model as "a good balance between flexibility and soundness". The MBC v1.1 manual (2016) says most projects have too many alternatives to code the whole menu exhaustively, advises coding "logical sections" (strong substitutes) that way, and calls 515 outcomes too many for HB; its examples use 3-item sections (8 outcomes). Neither gives a numeric cap; the ~5-item / ~36 / ~75 figures above are from an earlier, uncited source.
- **Decision layer:** the business decision a model output feeds (price, line
  extension, bundle, assortment, a cost-weighted metric). All kill criteria
  are decision-layer tradeoffs set by the user. Designs propose candidate
  metrics and leave the cutoffs blank.

## The five items under test

1. **Shelf CBC with 20+ SKUs.** Logit is used because there is no scalable
   probit; IIA is tolerated under that constraint, not preferred. The binding
   constraints are computation and identifiability. An attribute-structured Σ
   (as in RFC) fixes identifiability.
2. **MBC linked sets with k ≥ 6.** These can't be modeled even when the
   analyst knows the items are linked.
3. **σ distortion.** RFC reproduces near-duplicate effects by inflating σ
   (about 4× in an earlier simulation; unverified, not used as a reference). The answer may be wrong. Even when
   shares are right, a wrong σ means a wrong explanation and wrong downstream
   use.
4. **Specification across subsets.** Before the fit, the analyst must declare
   where independence holds by choosing coded subsets. After the fit, any
   decision search over candidates that span subsets assumes independence
   between them. MVP learns the structure, and every combination is a query.
5. **RFC plus an estimated correlation matrix**, for mapping to business
   decisions (cost-weighted, margin-weighted). Depends on item 3: a wrong σ
   gives wrong weights.

## Tests

### Open

- **T50 · Range coverage of the paid-tier CPU fit (2026-11-11).** 20 surveys, truth A, 1,000 x 12, product run().
  Pass: shelf shares 96.4% [94.2, 98.0], diversion 97.6% [96.5, 98.4], mean tastes 92.8% [88.0, 96.1], error shares
  100%. Fail: taste spreads 87.8% [82.1, 92.2] (too narrow), none's mean 15% (biased +0.32 by holding none's spread
  at 0; none share 80% covered, 0.15 pts low). Curvature warning back on 1 / 20. ~$0.30.
  [Write-up](analysis/cpu_pertask/TEST.md#t50--range-coverage-of-the-paid-tier-cpu-fit-2026-11-11-coveragepy-out_coveragejson).
- **T84 · HB logit with part-worth price vs the price kernel (2026-12-15).** T82's data (gp truth, 3 reps). HB with each person's utility at 6 price points (quantiles, linear between; nests linear price) vs T82's KP. Near-twin diversion error: KP 2.22, HB part-worth 8.37, HB linear 9.27 (HBPW - KP +6.16 [5.48, 6.84]); same-price other manufacturer KP 1.01 vs 1.78 (+0.77 [0.50, 1.04]); all pairs 0.36 vs 0.74. Part-worth price helps HB 0.90 [0.65, 1.19] on near-twins, nothing clear on same-price. The kernel's edge holds against how HB is usually coded, on this truth. 3 T4 fits, ~$0.05. [analysis/T84/TEST.md](analysis/T84/TEST.md)
- **T83 · Cost of the price kernel with no person-level curve, panel likelihood (2026-12-15).** T79 world at 20 of 60, 3 reps. Truths: stress (no curve) and a curve shared by everyone (steeper above $2). Arms: panel probit, + kernel, + price hinges in the mean. Kernel switches off (s 0.00-0.14) and does not take up the shared curve. Cost: near-twin diversion +0.3 pts [0.18, 0.43] on stress, nothing elsewhere; held-out fit within noise. Hinges recover the shared curve (+66 to +74 nats held-out, near-twin -0.3 pts). Panel fit on stress: near-twin 1.2 vs T79 per-task 3.8. First-round nested fits stopped early; refitted from LP. About $6.60. analysis/T83/TEST.md.
- **T82 · Price kernel per respondent: T81 with the panel likelihood (2026-12-15).** gp truth only (T81's), 3 reps, one 240-dim orthant per respondent. Kernel recovered (s 0.75-0.86, l 0.29-0.33 vs 0.8, 0.30), +185 to +243 nats over the panel fit without it. Near-twin diversion error: panel + kernel 2.2, panel 7.6, per-task 5.1, HB 9.3 pts (HB - kernel +7.1 [6.4, 7.8]); same-band other-manufacturer: 1.0 vs HB 1.9 (T81's HB win reversed). The curve's signal is cross-task consistency, which only the panel likelihood uses. Fits 2-3 min on an H100, about $1.30. Open: stress-truth guard. analysis/T82/TEST.md.
- **T81 · Price kernel on near-twin diversion, T79 world at 20 of 60 shown (2026-12-15).** Arms: L (T79 per-task probit), K (L + RBF price kernel, 2 params), HB logit; truths stress (T79) and stress + per-person price curve (s 0.8, l $0.30). K did not recover the curve (likelihood equals L's; L's cell share and taste SDs absorb it). Near-twin diversion error, L / K / HB: stress 3.8 / 4.1 / 7.2; gp 5.1 / 6.0 / 9.3 (K - L +0.9 [0.2, 1.7]). Same-band, other-manufacturer diversion under gp: HB best, 1.9 vs 3.1-3.3 (full taste covariance learns the cross-task link; per-task likelihood drops it). No fit-time difference. Untested: panel likelihood with the kernel; full/factor tastes for L. About $2.10. analysis/T81/TEST.md.
- **T80 · GP taste kernel on price vs linear tastes, panel MNP (2026-12-15).** Small check: tutorial design, price on 6 levels, N 300 x 10 + 300 fresh for holdout, 3 seeds x 2 truths, Modal CPU, cents. Kernel model = linear tastes + per-respondent RBF price curve (2 parameters). Curved truth (s 0.8, l 0.4): recovered (s 0.77-0.80, l 0.38-0.44), held-out LL better 3 of 3 (+10 to +23 nats per 300, 1.7-2.9 SE). Linear truth: cost 0 to 4.6 nats (one seed 3.8 SE). Population shares: no difference in either truth (within 0.1 pt). Gain is person-level prediction, not population shares. Error-side kernel was T8. analysis/T80/TEST.md.
- **T79 · Shown-set size at fixed sample, probit vs HB-MNL on near-twin diversion (2026-12-10).** T31 world, stress truth, N 1,000 x 12, k of 60 SKUs per task. Near-twin diversion error, ours vs HB: 10 shown 5.3 vs 7.0 (+1.7 [1.1, 2.4]); 20 shown 3.8 vs 7.2 (+3.3 [2.6, 4.0]); 60 shown (T31 fits) 7.5 vs 8.3 (+0.7 [-0.7, 2.1]). The 60 result has our error rising with more data: unchecked convergence of T31's J = 60 fits on diversion. 2026-12-11: the 60-shown fits are converged for diversion (300 more iterations: 7.54 -> 7.41); 100-SKU world built (top 100 dunnhumby soft drinks), 60 of 100 shown: 7.8 vs 9.0 (+1.2 [0.1, 2.3]). Edge in every cell, largest at 20 of 60. Same number shown, bigger pool (user's like-for-like): 10 shown +1.7 (pool 60) vs +1.4 (pool 100); 20 shown +3.3 vs +1.7: at a fixed sample the bigger pool does not widen the edge (fewer choices per SKU); bigger sample at pool 100 untested. Spend about $12 (incl. $5.90 lost to a refit with no checkpoint). analysis/T79/TEST.md.
- **T78 · Where voters go when their candidate is out (NYC 2025 Democratic mayoral primary CVR): PAUSED (2026-12-09).** Current state, corrections and the open "which model, beforehand" question: TEST.md "Where it stands". In short: big edge over HB at Sawtooth settings (mostly non-convergence); 1.4-3.3 pts over converged HB for concentrated lanes only (2025, 2 candidates); 2021 is mostly a no-lane election (0.16-0.24), fits not run. H1: probit predicts a dropped candidate's transfers better than rank-ordered logit and HB logit
  (holdout and blind dropout); H2: better held-out rankings. 1,077,230 ballots; replay matches the certified rounds
  exactly (overvote ends the ballot). For a blog piece. Plausibility (24 H100 fits, N = 2,000, ~$3.70): on the
  ordinary holdout HB logit ties or edges the probit (0.1-0.6 pts); on the blind dropout the probit is closer in
  11 of 11 fits (Mamdani's transfers 2.6 vs HB 7.2 vs logit 9.7 pts); plain logit best for Adams, whose voters
  split broadly. Main run (120 H100 fits, N = 500 / 2,000 / 5,000 × 5 splits, + HB first choice and RFC, ~$15):
  blind dropout, among candidates, at 2,000-5,000 the probit beats every HB simulator for Mamdani (2.4 vs 9.0-11.1
  pts), Lander, Adams, CIs clear of zero; Cuomo tie / leaning probit. REVIEWED 2026-12-09: that HB is Sawtooth's
  sampler at 20,000 iterations and is not converged; at 200,000 its Mamdani blind error is 3.95 vs probit 2.42
  (split 1, 5,000), so the gap is mostly non-convergence. Against converged HB (NUTS, 24 fits, blind, 2,000 /
  5,000 × 3 splits, ~$6.40): probit better for Mamdani and Lander by 1.4-3.3 pts (12/12 fits, narrowing with N),
  marginally for Adams, not for Cuomo; R-hat still up to 1.065 (TEST.md "First pass against converged HB");
  plain logit best where voters spread broadly (Adams, Cuomo); ordinary holdout: HB 0.2-0.8 pts better. H2 not
  done. [Write-up](analysis/T78/TEST.md).
- **T77 · TURF: the winner's reach corrected for being picked (run 2026-12-05): NOT AS DESIGNED.** Ice cream tutorial
  truth and a 40-item near-tie truth, N = 200 / 500 / 2,000, k = 1 / 3 / 5, 300 surveys per cell. Today's winner reach
  reads +0.4 to +3.1 pts high where sets are close (coverage down to 0.32); re-pick removes most of it there (coverage
  better in 9 of 18 cells) but over-corrects where the winner is clear (worse in 3); "chance it's best" overconfident
  (said 0.80 -> 0.59). Split sample unbiased but picks worse sets. ~$0.05. Round 2: stepwise in resamples falls short of a near-winner in
  36-76% of resamples (0.1-1.1 pts); the better of the two cuts remaining bias to +0.04-0.50 but its ranges are too
  narrow at N = 200-500, k = 5 (0.69 / 0.80); left-out respondents read low, ranges wide, coverage 0.94-1.00. ~$0.05. Round 3, new surveys: better-of-two number + stepwise range covers 0.81-0.96 (today
  0.31-0.95), bias −0.84 to +1.38 (today up to +3.34); worse than today only for a clear winner (0.81 vs 0.95 at
  hard40 N = 200, k = 1). ~$0.05. [Write-up](analysis/T77/TEST.md).
- **T76 · Beer 0.0% launch in 8 markets at 1,000 / 2,500 / 10,000 respondents (run 2026-11-30).** Fictional 26-SKU beer shelf, error-component logit truth, market as a covariate; ours (pooled panel probit, full tastes, H100) vs HB logit pooled, per market, and with randomized first choice (holdout-tuned and oracle-tuned). Ours holds the truth in 88 / 78 / 67% of readouts by size (HB arms 8-37%): B KILLED (threshold 85% at 10,000), so no range claim at scale and A not claimed. Diversion / source-of-volume error: ours 3.0-3.2 pts vs HB 5.9-6.3 (CI excludes 0 at every size, also vs RFC as practised; vs the oracle tuning -0.4 to -0.8). Added profit: ours worse (29-32% vs 7-13%). Structure: nearest substitute right 78-82% vs HB 19% (oracle RFC 57%); decision-tree parts 1-3 of 5 in range. One cause: equal error share per strength level while the truth groups only the 0.0% products. 10,000 fit 3,745 s vs 5,696 s estimate. [Write-up](analysis/T76/TEST.md).
- **T75 · Tiered screen for a 32-recipe batch: random subsets and local moves (2026-11-29): KILL.** T74's GP. Random
  subsets of a 500-recipe pool: independence (1 us/batch) ranks as well as engine order 0 (97 us); 10M batches reach
  q-PI 0.166 vs 0.402 by joint search. Harder set (4-16 swaps around T74's optimum, 89% with a pair >= 0.97): OVUS
  keeps 90-95% of the true top 1% in its top 5-10% at 97 us; engine low/highest keep under half, high 70-80%, at
  2-7x OVUS's cost. Screen = OVUS -> GHK-1024. One seed. [Write-up](analysis/T75/TEST.md).
- **T74 · Joint q-PI batch design, q = 32, GP over 6-D recipes (2026-11-29): KILL.** L-BFGS-B over all 192
  coordinates. Optimized batches form clusters of near-duplicates (corr 0.92-0.95). GHK-1024 fixed best (true q-PI
  0.290, 41 s), tempered draws-4096 0.286; engine, OVUS and an unreleased variant stall on line-search failures
  (switch jumps) at 0.23-0.26 and overclaim 0.02-0.08; switch-free "smooth" runs on but overclaims 0.065.
  [Write-up](analysis/T74/TEST.md).
- **T72b · T72 with correlated launch shocks and K = 3,000 HB draws, 95%, analytic gradients (2026-11-29): WIN
  (narrow).** Engine high > highest is on target in all 40 starts (12-15 s median, safe-side bias 0.003-0.007).
  Draws miss every start under correlated shocks: the optimizer's curse leaves true P 0.005-0.017 short, still short
  at 16,384 draws. At hb500, draws-4096 is also safe but takes 22 s vs 12 s. The engine gives up 0.07-0.45 contribution.
  Scope: d = 48, 95%, the shocks and K tested. [Write-up](analysis/T72/TEST.md#t72b-correlated-launch-shocks-and-a-large-posterior-k--3000-95-analytic-gradients-2026-11-29).
- **T72 · T71 with conjoint uncertainty, d = 48 at 90% and 95% (2026-11-28 / 29): not a showcase.** At 90% engine
  highest is the only arm on target (GHK and OVUS overpromise). At 95% conditioned part-worth draws (Sobol, K = 18)
  are on target every start in 38 s; highest misses 4/10 from SLSQP's iteration cap (smooth surface, no kinks);
  warm start high > highest fixes it (3/3, ~2x faster than draws on 3 starts, contribution tied). Independence ≈
  engine high. [Write-up](analysis/T72/TEST.md).
- **T71 · Chance-constrained product line, stylized shocks, d = 16-48 (2026-11-28).** Engine 3-8x faster than
  GHK-1024 for the same layout; vs OVUS modest. [Write-up](analysis/T71/TEST.md).
- **T69 · Large-shelf simulator shares: simulated shoppers vs GHK vs the engine, d = 24-60 (registered
  2026-11-28, not run).** Paid shelves reach 60 products; above 25 alternatives the product counts shares over
  simulated shoppers (T42), and the engine was never compared with that. T41's world, 10 shelves per size, shares
  and drop diversion vs a GHK 2^16 reference, time per parameter row. Replaces shoppers at a d if diversion and max
  share error are lower at no more time. Modal CPU, max $3. [Registration](analysis/T69/TEST.md).
- **T68 · Engine 0.3.5 vs batched OVUS and GHK: time and error per orthant by d (registered 2026-11-28).** The
  evidence on engine speed vs batched OVUS conflicts (T21, T24, T27 vs an untested 2026-11-05 note) and predates
  0.3.5. MNP choice orthants, random and grouped Ω, d = 6-64, 1 and 4 threads, GHK reference at 2^15-2^16. Local,
  $0. **Result:** batched OVUS is faster than the engine's "high" up to d ≈ 32 (about 3x at d = 6), "high" is faster
  from d = 48 (1.2-1.6x); "highest" is slower than OVUS at every d (2.6-14x). The engine is more accurate than OVUS
  from d = 12 (20-230x at d = 64), but "high" returns P ≈ 0 on ≥ 10% of grouped rows from d = 24. GHK at 1,024
  points is more accurate than every engine setting to d = 32 and equal to "highest" at 48-64, at 4-16x its time;
  "surgical" loses to GHK-1024 on both time and error at d = 6-12. **Addendum (same day):** the rows above are P of an
  arbitrary alternative (simulator use); a rerun with drawn choices gives P of observed choices (fit use). Both hold.
  Random Ω: engine ahead of OVUS in both (d = 64: 20x / 230x simulator rows, 10x / 67x fit rows). Grouped Ω: "high"
  ahead of OVUS on simulator rows (to 3.6x) but behind it on fit rows at every d (1.4-2.2x); "highest" ahead in both
  (4-8x / ~2x). The "P ≈ 0" rows are exact zeros at reference P ~1e-6 (from d = 16, "highest" too): negligible for
  shares, fatal to a log-likelihood; multivariate-probit 0.3.6 recomputes rows <= 0 with OVUS. [Write-up](analysis/T68/TEST.md).
- **T66 · Full-likelihood fit (Gibbs data augmentation) vs the pairwise fit (PPL), large menus (registered
  2026-11-21, step 0).** Does PPL lose efficiency as k grows? T39's full fit (PMVP) lost from simulated-ML bias, so
  the arm is an unbiased Gibbs fit of the same panel probit. Step 0 (H1, k = 30, one dataset, ~$0.07): no bias
  (buy rates -0.02 pts vs PMVP -2.13), about equal to PPL (|dP| within 0.02 pts), 15 min on CPU, mixed by sweep 2,000.
  Comparison on T63's H3 datasets (5 at k = 100 / N = 1,000, 5 at k = 60 / N = 300; ~$0.85 with steps 0b-0c): no
  decision WIN / LOSE (3 TIE per cell); Gibbs closer on pairs / triples / next-visit by 0.004-0.018 pts (CIs above 0
  except next-visit at k = 100); ~250x the product PPL's CPU time (same as T39's test PPL). Om diagonal low in all 10 (0.31-0.33 vs 0.40), cause open.
  [Registration](analysis/T66/TEST.md).
- **T63 · Very large menus (k = 60-100), menu probit (PPL) vs HB serial cross-effects (2026-11-21): no
  decision-level WIN or LOSE; guards pass.** M8. Scoped grid: k = 100 / N = 1,000 and k = 60 / N = 300; H3 x 5, H0 / HLC
  x 3; arms PPL, HB-SCX full, HB-SCX screened, HB-IL (20,000 iterations). H3 mean regret at k = 100: PPL 0.80 pts vs
  2.23 / 2.77 / 4.03; per decision none significant after Holm (2 TIE per cell, the rest inconclusive). Averaged over
  decisions at k = 100, HB-SCX - PPL +1.43 [-0.33, +3.19]. HB in-sample - holdout gap 6.7-7.8 nats per menu at k = 100,
  mostly from per-person parameters (HB-IL has it too). 3 of 88 jobs timed out. About $3.85.
  [Write-up](analysis/T63/TEST.md#grid-result-2026-11-21-about-385-outscores-outsummarymd).
- **T62c · Per-person probit, sold-out menus, BIC pick, vs HB (2026-11-20/21): near-twin edge holds (about 9 pts),
  null cost +1.7 (was +5.5).** Full menus did not fix the null (weak identification of the share, Keane 1992); 2-3
  mains sold out per menu plus a with / without-shares BIC pick did, mostly. Full chain, 3 seeds: cut diversion,
  probit - HB, null +1.7 [+0.1, +3.4] (BIC kept a false share on 1 of 3), twin -9.3 [-10.9, -7.8], twin + hungry -9.2
  [-10.6, -7.8]; check -2.4 cents on twin + hungry, ties elsewhere. Probit overstates near-twin diversion by 3-7 pts;
  its cut ranges hold 12 of 24 (HB 0 of 24); a tighter fit moves it about 1 pt (convergence check, ~$1.70), so not a fit stopped short. Cause: the Gumbel noise shape (normal-noise control: within 1.2 pts); simulation error at M = 1,024 small (16k rescore, ~$1.30). Step 2 + timing ~$23.70 (earlier small tests in the write-up).
  [Write-up](analysis/T62/TEST.md#t62c-the-same-comparison-with-the-probit-following-each-person-registered-2026-11-20-approved-by-the-user).
- **T62c (registration) · T62 again with the probit following each person (panel likelihood, H100) (registered 2026-11-20).**
  T62's probit scored each menu as a new person; HB follows respondents. Does the panel form (T18) remove the null
  cost (+5.5 pts) and keep the near-twin edge? HB reused from T62. [Registration](analysis/T62/TEST.md#t62c-the-same-comparison-with-the-probit-following-each-person-registered-2026-11-20-approved-by-the-user).
- **T62b · Pick the model by held-out menus, same truths as T62 (2026-11-20): no on twin.** Fit probit, probit
  without shares and HB; pick the best held-out log-likelihood (2 menus per respondent). Picks: null HB 3 of 3;
  twin HB 2, no-shares 1, probit 0 (picked - probit, cut diversion +8.9 [+7.0, +10.8] pts); twin_hungry probit 3 of
  3 (picked - HB -8.6 [-9.8, -7.4]). Held-out menus with every item present barely depend on the near-twin share
  (twin: probit - HB 0.00 per respondent). Seen after: the training likelihood test of the shares flags twin 3/3,
  null 1/3; menus with items missing are the next design. ~$6.90. [Write-up](analysis/T62/TEST.md#t62b-results-2026-11-20-fails-on-twin-held-out-menus-cannot-see-the-near-twin-edge).
- **T62 · Menu probit with pick-one sections vs Sawtooth-style HB MBC, simulated burger chain (2026-11-20): yes on
  near-twin truths, a cost on the null.** 21 items in 4 sections, N = 1,000 x 10 menus, 3 seeds per truth; metric:
  where a cut or +20% main's buyers go (own group). Diversion error, probit - HB: -11.9 [-13.3, -10.5] pts (twin),
  -12.0 [-13.2, -10.9] (twin + hungry occasion shock); null +5.5 [+2.9, +8.1] (probit worse; spurious group share up
  to 0.28). Price +20%: -10.3 / -10.5 / +5.2. Check change after a cut, probit - HB: -0.7 [-1.2, -0.2] cents per
  visit (twin), -3.1 [-3.9, -2.4] (twin + hungry), tie on null; true effects ~5 cents. Ranges on diversion, near-twin
  truths: 47 of 48 vs HB 0 of 48; null 7 of 24 vs 20 of 24. ~$5.10. [Write-up](analysis/T62/TEST.md).
- **T60 · Probit best-worst MaxDiff vs HB logit on near-duplicate items (2026-11-16): yes on twin diversion, small cost on the null.** Simulated
  16 items with 3 twin pairs, balanced design, N = 500; metric: diversion to the twin when an item is removed.
  Twin-diversion error, probit - HB: -5.9 [-6.7, -5.1] pts (twin shock), -7.7 [-9.3, -6.0] (shock + taste correlation);
  null truth +1.3 [+0.5, +2.0] (probit worse). HB closer on overall shares on all three (0.3-0.7 vs 1.0-1.2 pts MAE;
  the truth's base errors are Gumbel). 3 seeds per truth. ~$0.20. [Write-up](analysis/T60/TEST.md).
- **T59 · The switching structure on real stated-preference data: camera (bayesm), Electricity (mlogit)
  (2026-11-14): no on both datasets.** 8-fold held-out log-likelihood, the product's fit vs the same without error
  shares vs HB logit. Shares add nothing on either (camera -6.7 [-17.3, +3.9], Electricity -0.3 [-4.4, +3.9]); brand's
  share estimated 0 on camera. HB ahead on Electricity, -157 [-204, -111] over 2,888 tasks (hit 72.4% vs 70.1%), tie
  overall on camera with HB ahead in repeated-brand tasks (-24.5 [-44.6, -4.5]). Claims about these two datasets only.
  Found and fixed a product bug (no-shares fits crashed). ~$1. [Write-up](analysis/T59/TEST.md).
  **T59b (full taste covariance):** the Electricity gap is the diagonal default: full ties HB (+2.1 [-12.3, +16.5];
  camera +13.2 [-4.3, +30.6]) and beats diagonal by +160 [+113, +206] (camera +34 [+8, +60]); error shares still add
  nothing with full tastes. ~$2.
- **T58 · A real category's shelf: refrigerated juice from dunnhumby purchase data (2026-11-14): STOPPED before
  scoring (user).** 60 SKUs collapse to 19 products by brand / type / size (no flavour field); lasting tastes
  calibrated to the real switch rates; within-trip switching could not be identified from purchase data, so it was a
  condition, which made the `shared` outcome largely known (T41). ~$2.70 of fits. [Write-up](analysis/T58/TEST.md).
- **T57 · Pooling countries in CBC: is a small country better fitted with the others? (2026-11-14): registered
  criterion fails; the existing country covariate gives the gain.** 8 countries (100, 300, 6 x 600), country spread
  delta 0-1 x the within-country spread, 20 surveys each. Empirical-Bayes shrinkage of the means beat alone only at
  delta 0 (A100 -1.01 [-1.59, -0.43] pts) and was worse from 0.25 up (A300 at 0.5 +0.52 [0.22, 0.82]; ranges 73-91%).
  Country as a covariate (shared spreads and error structure): -0.05 to -0.28 pts, ranges about half as wide at
  88-97%. Lumped: 2-9 pts off unless countries are identical. Modal CPU, 78 surveys, ~$4.50.
  [Write-up](analysis/T57/TEST.md).
- **T54 · Volumetric CBC: MDCP (C9) vs Sawtooth's volumetric approach and MDCEV (2026-11-13): gate PASS; Sawtooth's
  approach caught on category response.** Money-budget truth with satiation and switching. Truth / ours / Sawtooth's:
  price cut +0.257 / +0.259 / +0.142 units per respondent; +20% prices -0.498 / -0.506 / -0.341; launch incremental
  +0.111 / +0.108 / +0.180 (CIs exclude 0 on each). Per-product units ahead of both (vs MDCEV 0.023 vs 0.050, near-
  duplicates); category responses tie MDCEV. One truth, built with budgets (their setup assumes a fixed total).
  Ranges cover 85-100%. Modal CPU, 20 surveys. [Write-up](analysis/T54/TEST.md).
- **T53 · Latent class probit (C2) vs latent class logit (2026-11-13): gate PASS (A); ahead on held-out choices, by ~10x more with more spread in a class (C).**
  Shared switching: sizes covered 95%, adjusted Rand 0.59 (gate 85% / 0.5). Against latent class logit: held-out LL
  +3.2 [1.5, 4.8]; class shares 1.9 vs 2.5 pts (-0.5 [-0.9, -0.2]); market shares 0.9 vs 1.4 pts
  (-0.4 [-0.6, -0.3]); Rand +0.02 [0.00, 0.04]. Truth with switching by class: held-out +3.2 [1.7, 4.7], the rest tie;
  by-class switching buys nothing (0 of 20 BIC). In A, BIC picked S = 2 for the probit in 16 of 20 (truth built with 3). Modal
  CPU, 2 x 20 surveys. Condition C (registered after, spread within class 0.8): held-out +32.7 [29.2, 36.2] (grows
  ~10x; LC logit hit rate 45.9% vs 51.0%), market shares -0.6 [-0.8, -0.4], Rand +0.07; gate fails there (sizes
  covered 75%, Rand 0.29: classes overlap; size ranges too narrow). [Write-up](analysis/T53/TEST.md).
- **T56 · CBC respondent covariates (C4): recovery, and group shares vs HB logit filtered to the group (2026-11-12):
  PASS after a registered rerun; ranges ahead, error a tie.** First run (chi-square joint test): no-effect region
  flagged in 3 of 20 (limit 10%). Rerun with the test read as F, fresh seeds: 0 of 20; power 100% (age) / 90% (user);
  non-zero effects covered 94.5%. Group-share ranges hold the truth 97% vs 89% (+8 [5, 12]); heavy-minus-light ranges
  95% / 89% vs 53% / 60% (+29 [17, 41] on the rerun). Error ties on both. Modal CPU, 2 x 20 surveys.
  [Write-up](analysis/T56/TEST.md).
- **T55 · Claims / concept tests: ordered-probit model vs raw top box (2026-11-12): model ahead on error, width and
  pairs told apart in every condition.** Random 4 of 8: error 2.4 vs 3.0 pts, ranges 21% narrower and holding 96%,
  pairs called right 67% vs 55%. Uneven assignment: error 3.4 vs 6.7, ranges hold 84% vs 57%, wrong calls 0.8% vs
  4.8%, leader 88% vs 73%. Full: 2.7 vs 3.1. Leader ties outside uneven; model coverage 84% under uneven. Modal CPU,
  60 surveys, cents. [Write-up](analysis/T55/TEST.md).
- **T52 · CBC forecast vs HB logit: go / no-go, where the volume comes from, near-duplicates, 60-product scale
  (2026-11-12): PASS on every measure (CI excludes 0) except right calls and taken-from-competitors for distinct
  launches at N = 100 / 200.** Showcase N = 1,000: right calls 100% vs 79% (+21 [13, 30]), added-profit error 4.3% vs
  21.6%, truth in range 100% vs 25%, source-of-volume error 1.8 vs 8.7 pts. 60 products (T41 fits, all line
  extensions): right calls 93% vs 54%, profit error 5.9% vs 47.2%, range 93% vs 0%. HB logit overstates added profit
  (+21% / +47%) by understating cannibalization. Note, logit truths at N = 300
  (`t52b.py`): error-component logit, ranges held 90% vs 63% and cannibalization closer, calls tie; plain mixed
  logit (no switching), HB logit's calls right 98% vs 94%, rest ties. Local, 46 + 70 min, $0.
  [Write-up](analysis/T52/TEST.md).
- **T51 · Evaluation-only MVP scoring at 350K rows (pre-registered 2026-11-11).** d = 8-24, 2-factor correlation
  with mixed signs, P(y | x) at the truth. **Bar not met**: the engine ("highest", dup_corr 0) has median log error
  0.08-0.65 at d >= 12 and rows at p <= 0 that swamp the 350K sum; OVUS fastest (2-12 s) with summed error
  indistinguishable from 0; state-of-the-art GHK most accurate (12-60 s at M = 256). Library scipy 1-6 h (the
  user's timeout). After the run (local): the engine is near-exact on equicorrelated and matches OVUS on one positive
  factor, so the result depends on structure; the user's holdout likely differs. Next: T51b on the user's fitted
  correlation. ~$0.60. [Write-up](analysis/T51/TEST.md).
  T51b (the user's task: AUC of P(any) = 1 - P(all 0)): every arm ties at d <= 16; engine zeros cost 0.005 AUC at d =
  24, but P(any) was 0.98-0.999 (design flaw). T51c (P(any) 0.34-0.45, engine vs OVUS only): same AUC to 4-5 decimals
  at every d; OVUS 8-11x faster.
  T51d (the user's pipeline: pairwise IFM fit, 350K holdout): where pairwise estimates are not jointly valid (d = 9,
  strong correlations) the projection leaves R singular (min eig 1e-8, cond 5.5e8) and the engine beats OVUS, AUC
  +0.00019 [+0.00011, +0.00027], a third of OVUS's gap to the oracle; ties on well-conditioned R. Reproduces the
  user's finding; the engine's evaluation edge is on projected / near-singular fitted correlations.
  **Inconclusive (user, 2026-11-12):** parts look right but something in T51b-d is wrong, not yet found. Not
  written into FEATURES.md / MODELS.md; not pursued further for now.
- **T49 · Exact Hessian by autograd for the per-task fit (2026-11-11).** torch.func jacrev(grad) over small
  respondent chunks vs the FD Hessian (44 gradients). Exact (9e-10 from FD) but on Modal 4 cores at N = 1,000 only
  1.1-1.4x at J = 12 and 0.9-1.3x at J = 20 (local 2-core probe at N = 100: 1.5x). **KILL (marginal)**, under the
  1.4x bar. ~$0.05. [Write-up](analysis/cpu_pertask/TEST.md#t49--exact-hessian-by-autograd-2026-11-11-hess_autograd_probepy-hess_autogradpy-out_hess_autogradjson).
- **T48 · Drop the first Hessian from the per-task finish (2026-11-10).** Seed the Newton finish with L-BFGS-B's
  curvature estimate instead of a finite-difference Hessian (44 evaluations). **KILL**: 6 / 6 cases (truths A / B,
  12 and 20 per task) still needed the second Hessian: the estimate agrees with L-BFGS-B's own stop, so the finish
  stops at once and the true H finds 0.4-1.4 nats left. Side finding: within 0.014 nats, SEs on ridge entries
  (taste spreads, error shares, none's mean) move by 0.72-1.80x with where the finish stops. ~$0.10.
  [Write-up](analysis/cpu_pertask/TEST.md#t48--drop-the-first-hessian-from-the-finish-2026-11-10-finish_h1py-out_finish_h1json).
- **T47 · Warm start for the per-task CPU fit (2026-11-10).** Does an MNL start on the probit scale (B) or the
  engine at resolution "low" with one common share level (C) cut GHK work vs the product's start (A, already MNL)?
  1,000 x 12, 3 seeds, same optimum in every arm (within 0.07 nats at a common order). **KILL**: GHK evaluations
  vs A, paired, B +0.7 [-6.9, +8.3], C +15.7 [+6.9, +24.4]; C wall +43 s [+24, +63] (order 0 puts the shared
  error share near 0.2 of its true level). The two fixed Hessians are 88 of ~130 evaluations: time is there, not in
  the start. Not scaled up. ~$0.05. [Write-up](analysis/cpu_pertask/TEST.md#t47--warm-start-for-the-per-task-fit-2026-11-10-warm_startpy-out_warm_startjson).
- **T46 · Paid-tier CPU CBC fit: per-task likelihood (2026-11-10).** One (J−1)-dim GHK orthant per task, tastes
  folded into its covariance (composite likelihood, sandwich ranges), on Modal CPU (4 cores). 1,000 x 12 per task
  in 3.4 min, 1,000 x 20 in 8.1 min; shelf shares 0.08-0.17 pts from truth (2 truths). The "cannot pin down every
  quantity" warning was the loose stop, not identification: a Newton finish removes it. Faster holdout (one GHK
  pass, conditional last task): 399 → 23 s at 1,000 x 20, same answer. Engine vs GHK on these orthants at 12-20 per
  task: GHK at matched accuracy 2-4x faster even with the engine on 4 processes, and the engine has no gradient:
  not used. ~$0.45 on Modal. [Write-up](analysis/cpu_pertask/TEST.md).
- **T45 · Compute-class timing (2026-11-10).** The panel GHK fit timed per likelihood + gradient evaluation on
  this box's CPU, T4 and H100, for conjoint docs/TIERS.md class bounds. T4 about 10x slower than an H100 at 1/7 the
  price (dropped). ~$1 on Modal. [Write-up](analysis/timing/TIMING.md).
- **T44 · Test next and recommend: the best set vs the top k (pre-registered 2026-11-09).** Showcase world and
  fit (20 products, N = 1,000). Q1 slate take rate: set vs top k, Chosŏn vs HB logit. Q2 next test: chance a batch
  holds a true winner; Step 0 checks the T11 / T13 risk (joint = ranking at N = 1,000), Step 1 refits at N = 100 /
  200 on CPU only if needed. Local, $0. [Design](analysis/T44/TEST.md).
  Step 0 (2026-11-09, 6 s): recommend, set beats top k by 1.21 / 0.61 points at k = 4 / 6 (shown), Chosŏn set =
  HB logit set (within 0.5). Test next decided by point estimates at N = 1,000 (posterior SD ~1 pt vs gaps of
  several; chances 0 or 1), as T11 / T13.
  Step 1 (N = 100 / 200, 10 CPU fits, 480 decisions): **KILL** for test next: batch PI / EI vs top k 0.0 points
  [0.0, 0.0] on holding a true winner; Chosŏn vs HB +0.2 [0.0, 0.6]. Spread-out candidates and shared uncertainty
  never reorder arms. Recommend (a) stands; test next ships with no claim.
  Step 2 (2026-11-10, 1,240 configurations, market gap by brand / flavor / pack, 2 min local): holds-a-winner
  criterion not met (≤ +7.6 pts; most worlds have many winners). Best lift: batch EI beats top k by point by 3.3-3.5c
  at gap 0.10 and 12-14c at 0.20 (top k = one drink at many prices); a one-per-brand-flavor rule gets 70-80% of it.
  Chosŏn vs HB +5-7c (truth from our model family). PI is the wrong goal.
- **T40 · Per-row MBC pattern probabilities at small k, engine vs OVUS vs GHK (2026-10-29): GHK M = 256 most
  accurate (max |ΔP| ≤ 0.017 pts); order 2 vs OVUS mixed (order 2 smaller worst-case |ΔP|, OVUS smaller median
  and log tails); order 1 tails to 0.45 pts with one P ≤ 0 at k = 12. Matched error: at max ≤ 0.05 pts OVUS ≈ GHK (M 64-256) ≈
  order 2 (35-125 µs/row); at ≤ 0.01 pts only GHK (M 512-1,024); batched GHK at M 16 matches order 0-1 speed with
  smaller error. At k = 24 (orthants only, P ~3e-6, log error): OVUS best fixed-cost (median 0.004,
  max ≤ 0.05 at 190 µs); GHK needs M ≈ 512 (4x time); engine order 2 dominated by OVUS.** [Write-up](analysis/T40/TEST.md). Local, $0.
- **T39 · MBC: panel MVP vs HB incumbents, heterogeneity vs within-occasion dependence (design draft 2026-10-28).**
  - Panel MVP (persistent tastes + within-occasion correlation, one orthant per respondent) vs HB independent
    logits and HB serial cross-effects, on truths that isolate heterogeneity, within-occasion dependence, both,
    and nulls. Tests whether T2 / T14's MBC edge survives HB incumbents (T16 worry) and which MVP Choson ships.
  - [Design](analysis/T39/TEST.md). First pass 2026-10-28 (150 datasets): Q1 TIE vs better HB (+0.06 pts, p 0.75);
    beats IFM on next-visit/period (+0.73, p 0.006, all retarget); trails HB on H1 (tastes only); H0 guard fails by
    one flip; k = 30 taste share off by 0.11. Cause: simulated-ML bias at d = 300 (not rank). Remedy PPL (same
    model, pairwise likelihood, CPU): matches the best arm on every |dP| metric and truth; beats better HB on regret
    +0.53 pts [+0.27, +0.78]; beats IFM on next visit +0.72 pts. PPL SEs (two-step sandwich, 2026-10-29): 95%
    coverage 0.94-0.97 at k = 8-30, N = 300-1,000 (gate 0.85, PASS); taste-variance SEs ~1.7x too wide, cause open.
    Ported to Choson 2026-10-31 (analytic derivatives, same SEs).

- **T38 · MACML vs GPU MNP on T34's assortment (scoped 2026-10-24; Step 0 only).**
  - Step 0 probe: MACML at J = 20 (pairs of tasks, d = 40, 66,000 orthants per likelihood) on CPU with
    finite-difference gradients is 6-57 h per fit. OVUS's median |Δlog P| on pair orthants is 0.084; the release
    engine fails on them (15 of 40 off by more than a factor e), because pair matrices are two blocks with strong
    mixed-sign cross correlation. A private engine revision for block-structured matrices brings it to 0.037 at
    OVUS's speed. Porting MACML with OVUS is dropped (user); the GPU port is pending.

- **T27 · The engine as an MNP likelihood (2026-10-21, exploratory): on one CPU core it is faster and more accurate
  than OVUS at d = 4–64; an engine fit lands within 0.33 SE of the GHK MLE; near-substitute nests need a fix.**
  - Speed: "highest" 1.5–2.1× OVUS up to d = 32, equal at 64, with lower |ΔP| at every d (OVUS 5e-4 → 2.4e-3).
    GHK needs 6–23× the engine's time for matched accuracy from d = 16; SciPy reaches 1.9 s per row at d = 64.
  - Fit (J = 5, N = 1,000): L-BFGS converges in 35–36 iterations; 0.28–0.33 SE from the GHK MLE.
  - Near-1 nests: engine v0.3.1's fixed near-duplicate cutoff makes the likelihood jump, and a 3-alternative
    nest at r = 0.97 gives 5 SE bias. A private prototype (smooth) plus an exact rewrite of analyst-declared nests
    brings every case to 0.06–0.21 SE; OVUS reaches 5.35 SE on the 3-alternative nest at r = 0.9.
  - Ornery matrices: the engine returns P ≤ 0 on sign-frustrated / low-rank small-P rows where OVUS and GHK do not;
    OVUS breaks on AR(1) chains.
  - $0, local. [Full write-up](analysis/T27/TEST.md).
- **T26 · Tiered screens on an exactly enumerable assortment problem (2026-10-21): the shared-draw simulator reaches
  the exact optimum in 68–75 s (dense) on one core; the engine screen needs about 200 s (rho 0.8) or never (rho 0.5).**
  - T25 decision 2, enumerated exactly (108,885 shelves). Same core, same enumeration; only the scorer differs.
  - The engine's cheapest tier over all shelves (150–200 s) costs more than the simulator's whole screen. Competitor
    collapse makes the simulator faster still (20–35 s), but that is a shortcut, not the algorithm.
  - About $0.80, CPU only. [Full write-up](analysis/T26/TEST.md).
- **T25 · Brand-side line and build-and-place on dunnhumby soft drinks (2026-10-20): the same GA with six share
  evaluators; MNP evaluators beat logit and RFC; the engine leads GHK early and ends at least as good as the
  simulator.**
  - Estimated Σ = I in all 7 clusters; a stress truth (ρ 0.5 near-duplicates) is assumed. 2 seeds.
  - Decision 2 regret at 300 s (est / stress): engine 0.35 / 0.75%, simulator 0.35 / 1.45% (stalls on sampling
    noise), GHK CPU 0.35 / 1.52%, logit 0.91 / 2.32%, RFC CPU 2.49 / 3.60%. All gaps under 3 $ per 1,000 trips.
  - $2.44 (GPU 152 min under a 160-min cap). [Summary](analysis/T25/SUMMARY.md), [design](analysis/T25/TEST.md).
- **T24 · Trivago hotel shelves, a real panel with ~150 properties (2026-10-20): no error correlation beyond tastes;
  on 24-dimensional shelf-share orthants the engine is faster and more accurate than OVUS.**
  - 24,879 users with 2–8 sessions (59,176 last-clickout choices, 25 hotels per shelf); 64 coefficients (position,
    price, stars, rating, type, 54 amenities); 20% of users held out.
  - A: MVP's five shared error components (type, star, rating, price tertile, amenity cluster) are all 0 at full N;
    iid takes 0.999. MVP − MXL: +0.005 [+0.004, +0.007] nats per choice for a new user, −0.007 [−0.010, −0.005]
    per user's sequence: a tie in substance. The mixed models beat MNL by 0.08–0.09 only on a user's sequence.
  - B: engine "high" 95 µs per orthant vs batched OVUS 225 µs; median |ΔP| 0.0011 vs 0.0036 (clicked hotel,
    median P 0.096). Only "highest" (300 µs) keeps the max share error under 0.005. No zeros.
  - About $2 of Modal time (MVP 48 min on an A100). [Full write-up](analysis/T24/TEST.md).
- **T22 · Swissmetro, real stated choice (2026-10-19): MVP has the best holdout log-likelihood at every training
  size (100–468), but by little; the rail error correlation is 0 once random tastes are in; no T20-style floor.**
  - 623 respondents × 9 tasks, J = 3 (train, SM, car); 25% of respondents held out, population predictions.
  - MVP − RFC-S: +0.001 to +0.043 nats per choice (5 of 7 CIs above 0). Binned shares: MVP beats RFC-S by
    0.4–2.4 pts (5 of 7 above 0), and ties plain HB-MNL (HB lower in 6 of 7, 1 CI excludes 0). Pooled MNL and NL
    are worst; NL's λ is unstable at N = 100.
  - The RFC tuning (σ_l 1.6–2.8) worsens share calibration vs plain HB in all 7 fits.
  - Under $0.05 of T4 time. [Full write-up](analysis/T22/TEST.md).
- **T21 · T19's takeaway baskets vs the real incumbents (2026-10-19): MVP beats coded subsets over all 21 groups
  in every cell; the engine is 3× OVUS on real d = 21 patterns but fails the accuracy guard.**
  - A: coded subsets (T3's analyst rule, and blocks chosen from MVP's R), at most 5 groups per block. M3 − CS: +0.11
    to +0.36 nats per order. On pairs that span blocks MVP is 0.13–0.27 pts better; inside a block CS is 0.03–0.24
    better. On the observed top-10 bundles, mostly spanning blocks, MVP is 0.16–1.31 pts better. M1 still ties MVP.
  - B: 200 holdout basket patterns at d = 21, raw (min eig 1e-8) and shrunk R. Engine "high" is 3× faster than
    batched OVUS, but its |ΔP| is about 10× OVUS's and it returns P = 0 on 4 of 200 (reference P 1e-11 to 7e-6).
    The near-singularity is not the cause.
  - $0, local. [Full write-up](analysis/T21/TEST.md).
- **T20 · Sample-size curves, small CBC (2026-10-19): HB-MNL + RFC-S has a ~5% cost-regret floor at every N from
  50 to 1,500; MVP at N = 50 is already below it. No crossing, so N_RFC-S / N_MVP is unbounded (model-free > 30 at
  N_MVP = 50).**
  - T5's generator, models and metric; R = 10. RFC-S at all 11 N; MVP at 50 / 100 / 200 only (binary search).
  - G1 / G2: RFC-S − MVP +3.1 to +5.1 cost-regret points at N = 50–200, every CI above 0. G0 logit control: no
    MVP advantage.
  - RFC-S tuning hits a bound in about 40% of fits (same as T5). The floor check (wide box, RFC-G, tuning on true
    shares) shows the floor is not a tuning artefact.
  - Replaces the "N ≥ 720 vs 150" reading of T5, where 720 was the pass threshold, not a measurement.
  - About $2 compute. [Full write-up](analysis/T20/TEST.md).
- **T19 · MVP on real takeaway baskets: bundle cannibalization (2026-10-19): MVP ≫ independence; MVP ≈ MBC-style
  cross-effects logit, and the logit is better on small orders.**
  - Kaggle UK Indian takeaways (2 restaurants, 13k and 20k orders, 2016–2019), 21 item groups, date split 75/25.
    No price ever changed (the multi-price items are protein variants sold side by side), so the bundle math is
    at current prices only.
  - Decision test (546 entrée + side bundles, full-bundle rate): MVP beats independent logits by 0.08–0.19 pts
    over all bundles and 0.35–1.6 pts on the 10 most common. Against M1 (chained cross-effects logits, the same
    210 dependence parameters) the gap is +0.007/+0.008 pts on all orders (immaterial) and −0.03 to −0.06 pts on
    small orders and with the size covariate. The top-10 ranking is the same for both. Joint holdout log-lik: M1
    is ahead of MVP by 0.05 nats per order on all orders and 0.4 on small orders.
  - The pairwise-IFM correlation lands on the PD boundary; s = 0.05 shrinkage was needed for 21-dim GHK.
  - [Full write-up](analysis/T19/TEST.md).
- **T18 · One panel orthant per respondent vs the nested simulated likelihood (2026-10-17): Part A PASS; Part B (lean):
  copula ≈ exact; PASS (relabelled by the user).**
  - With the Genz variable order, one 240-dim GHK orthant per respondent beats T4's nested 512 × 256 likelihood on
    log-lik error (median 0.08–0.29 vs 0.67 nats) and predicted parameter bias (0.7–2.8 vs 5.2 SE), at 3.6–20× the
    speed. It is smooth. Natural order is a HARD FAIL (heavy-tailed weights).
  - A2 fits: 21 s (1k) and 2.2 min (16k) on an H100 against 4.5 h for the nested fit on an L4. No parameter is
    significantly off the truth (joint Wald p 0.88 / 0.85; nested 1.6e-13). The rule's agreement-with-nested test
    failed because nested is the biased one; relabelled PASS by the user.
  - Part B (lean, non-normal tastes): one Gaussian-copula orthant per respondent matches the exact orthant arm
    on shares (within 0.014 pts; LN SOFT FAIL as immaterial, MIX PASS) and decisions (0 flips, 0% regret both;
    saturated), fitting 3–5× faster. About $7.55 in all for T18.
  - [Full write-up](analysis/T18/TEST.md).
- **Further interest (paused 2026-10-17, not designed): twin-strength sweep on synthetic data.** T15-style shelf,
  heterogeneous tastes plus within-person twin correlation swept from 0 (IIA) to strong; MNP vs HB-MNL + RFC.
  Question: how strong must twin substitution be before MNP's edge is material? Gives a threshold to compare
  real data against (T17's soft-drink shelf sits near zero). A nested-logit arm was considered and set aside
  (rare in conjoint practice; RFC is the real incumbent). No kill criteria yet.
- **T15 · Engine pipeline on the shelf, J = 20–60 (2026-10-16): D1 PASS, D4 SOFT FAIL; S0 guard pass.**
  - **Main question (MNP via the M*P pipeline vs HB-MNL + RFC-S, regret against the truth, 5 datasets).**
    - D1 PASS: assortment, Δ +1.85 pts [+1.30, +2.40].
    - D4 SOFT FAIL: joint line + extension + price, +0.20 [+0.13, +0.27], reliably better but below the 0.5 floor.
  - **Pipeline vs accurate-only search:** a tie at J = 20.
  - **Engine vs OVUS as the screener:** 3.6–20× faster.
  - **S0 guard:** under a logit truth M*P ties or slightly beats the incumbent, with no invented similarity.
  - **Cost:** M*P costs more per decision (H100 fit about 20–27 min vs HB 3–4 min on CPU). About $13 in all.
  - [Full write-up](analysis/T15/TEST.md), [design](analysis/T15/DESIGN.md).
- **T10 · MACML vs GHK follow-up: Part A inconclusive, Part B paused (2026-10-10).**
  - Part A: at N = 150 / 300, MACML and GHK made nearly the same decisions, as labelled in advance.
  - Part B (J = 20): paused at the Step 0 probe. GHK at the draw count that recovers the shares projected over the
    3 h cap on a T4. An H100 brings it to about 17 min per fit (2026-10-12). The choice of draw count is open.
  - Includes the OVUS vs engine side study. [Full write-up](analysis/T10/TEST.md).
- **T4 · Shelf scaling: paused on cost (2026-10-09).**
  - The recovery gate failed as specified. Shares were recovered only at 512 × 256 draws, at 4.5 h + 3.6 h SEs on
    an L4. pack0 is about −3 SE in every fit.
  - The full run was estimated at about $45 (J = 20) to $600 (all J). T13 and T15 reuse its J = 20 fit.
  - [Full write-up](analysis/T4/TEST.md), [design](analysis/T4/DESIGN.md).

### Closed

- **T37 · T34's assortment win vs logits that estimate the error dependence: WIN IS ESTIMATING THE DEPENDENCE
  (2026-10-24).**
  - Error-component mixed logit (simulated ML, H100, 250 × 500 draws) regret 0.35 vs MNP 0.00, Δ +0.35
    [−0.18, +0.88]; pooled cross-nested logit 0.27; incumbent's best (T34) 1.74. Both close 80-85% of the gap.
    MNP's profit forecast is the only one within 3% (EC −8 to +1%, CNL +11 to +18%). At 200 × 50 draws EC
    collapsed its error components (regret 1.54).
  - T34 holds against the incumbent (neither model ships in Sawtooth or Conjointly); it is not a probit advantage.
    About $1. [Full write-up](analysis/T37/TEST.md).
- **T36 · Near-clone shelves, engine vs OVUS as the MNP likelihood: KILL as specified; revised engine PASSES
  Stage A on a fresh seed (2026-10-24/25).**
  - J = 10, clone family 2 / 3 / 5 at r 0.97 / 0.99 / 0.995, N = 20,000, bias vs truth. Engine (near-duplicate
    setting off) within OVUS + 0.3 SE in all 9 cells, 1.9× faster, but 1 non-finite row in 20,000 (r 0.99, family
    2), a well-conditioned block-plus-independent matrix, not a clone. Release default 2.24 SE at r 0.97 family 5.
  - A private revision for block-structured matrices passes all 9 cells at 1.7× OVUS's speed; designed on this
    data. With OVUS as a guard on rows with P ≤ 0 it PASSES Stage A on a fresh seed (103): within OVUS + 0.3 SE in
    all 9 cells, 2.2× faster, 0 non-finite; the guard costs nothing measurable on the known bad row. Stage B not run. Under $4. [Full write-up](analysis/T36/TEST.md).
- **T33 · MBC at k = 20 / 30, MVP vs serial cross-effects logit: KILL (2026-10-24).**
  - T14's menus and truths; Sawtooth's recommended large-menu model (Orme 2010; MBC manual), fitted pooled. Kill
    pool L1 + L2: SCX 49 vs MVP-IFM 50 flips of 240, regret gap −0.001 (SE 0.046). Guard on a serial-logit truth
    holds (IFM 42 vs SCX 26 flips; material 4 vs 2). MVP's holdout fit is 0.02-0.04 nats per menu better.
  - The MBC win stands against coded subsets only. Local CPU, no Modal cost. [Full write-up](analysis/T33/TEST.md).
- **T35 · T20's RFC-S floor vs HB over posterior draws: INCONCLUSIVE (2026-10-24).**
  - G1, G2 × N = 150 / 600 / 1,500 × 10 reps; HB refitted with 100 draws; T20's RFC-S reproduced in all 60.
    RFC-S over draws: floor about halves (pooled ≈ 5.4 → 3.5 points; wrong picks 35 → 20 of 60), flat in N, still
    above MVP at N = 50 on G1 at N = 1,500 (+4.5, p 0.008), not significant on G2 (+2.3, p 0.14); G1 N = 150 ties.
  - T20 ran MVP only at N = 50-200, so the comparison is unpaired (T20's own claim). About $2.
    [Full write-up](analysis/T35/TEST.md).
- **T34 · T15's assortment win vs HB over posterior draws: HOLDS (2026-10-24).**
  - T15 D1 (k = 6, 8, 10 of 20), S1 truth, 5 datasets; HB refitted with 100 draws per respondent. Best draws arm
    (RFC-S over draws) regret 1.74 pts vs MNP 0.00, Δ +1.74 [+1.09, +2.38], Holm p 0.002 (SoP over draws +1.93;
    T15's RFC-S on point estimates reproduced exactly, +1.85). Draws change one pick in 15; every arm still makes
    T15's k = 6 error. Incumbent profit forecasts 11-20% low, MNP within 3%.
  - Unlike T31, the residual is substitution structure (80% of S1's error variance shared by brand / flavor / pack),
    which neither readout estimates. About $1. [Full write-up](analysis/T34/TEST.md).
- **T31 · B5, MNP fit at large J vs HB-MNL: Part A PASS, Part B FAIL against HB over posterior draws (2026-10-23).**
  - Per-task probit fit (GHK-1k, H100) at J = 20 / 40 / 60 in 1.1–1.8 / 6.5–7.1 / 8.6–15 min; a looser stop cuts
    J = 60 to 3.7 min at the same share error. Against HB-MNL with posterior means plugged into SoP, MNP won on
    shares (1.6–2.2× less misplaced) and decisions (1–2% at m = 6, Holm p 0.02, 10 reps).
  - Simulating HB-MNL over its posterior draws closes both gaps (shares 4.1–5.6 vs MNP 4.6–5.6 pts; no decision
    cell differs, est / stress / mixed-logit truths, 5 reps): the earlier edge was the point-estimate readout, which
    any HB user can fix without a GPU. MNP's remaining edge: profit forecasts under correlated substitution (HB over
    draws −7 to −9% under stress, MNP +3%). On a mixed-logit truth MNP does not lose.
  - Also: a calibrated compartmentalized incumbent is no better than full-shelf HB-MNL; m is not a scale axis.
    [Full write-up](analysis/T31/TEST.md).
- **T30 · Line + prices beyond enumeration, greedy + swap vs wide search: no search effect (2026-10-22).**
  - T29 plus 5 price levels per SKU (2.1e7 lines at m = 6, 2.0e9 at m = 8). Greedy + swap matches wide search for
    every arm at m = 4, 6, 8: line profit has diminishing returns, so the search never forces a shortcut. The
    "larger m or K breaks the incumbent" path is paused. No write-up (`analysis/T30/t30.py`, `out/`).
- **T29 · Client line from a candidate set, HB-MNL + SoP / RFC-S vs MNP (2026-10-22): superseded by T31.**
  - Manufacturer 103's 17 SKUs, m = 4–8, exhaustive search, rep 0 only. A small m = 8 edge for MNP (one rep, no
    CI); its 720-dim panel fit is biased (taste sds 17–23% too wide), which T31's per-task fit replaces.

- **T28 · TURF reach line at scale, stepwise vs exhaustive search: KILL at Gate 0 (2026-10-22).**
  - dunnhumby soft drinks, J = 30–100, m = 4–15: an off-the-shelf ILP (HiGHS) proves the optimum in 0.05–1.1 s per
    cell on one CPU core; stepwise is within 0.13 pts of it everywhere, stepwise + swap within 0.04. Holdout gaps
    are noise (−0.30 to +0.73 pts). The optimal line lives in the top ~30 items, so J doesn't change it. $0.
  - No reach or speed claim: the incumbent's wall is the software, not the problem.
  - [Full write-up](analysis/T28/TEST.md).
- **T17 · Within-person substitution on dunnhumby soft drinks: stopped, power check FAIL (2026-10-17).**
  - Even with a nested-logit truth, the twin test can't separate NL from MNL: Δ +0.02 pts, 95% CI [−0.07, +0.10]
    (materiality 1.0). Pooled nesting by manufacturer is weak (λ 0.82–1.0) and the price coefficient is
    positive (promotions endogenous). About $0.01.
  - The C4 question (twin substitution given heterogeneous tastes) stays open; this shelf can't answer it.
  - [Full write-up](analysis/T17/TEST.md).
- **T16 · T6 against per-household independence (practitioner TURF): FAIL (2026-10-17).**
  - HB per-household independence closes 94% of T6's gap: pooled reach error MVP 2.25 vs HB-IND 2.38 pts (Δ +0.13,
    95% CI [−0.06, +0.32]); greedy portfolios identical at every k. Control gate passed. About $0.16.
  - T6's PASS was against pooled independence; it is not an advantage over Sawtooth-style TURF.
  - [Full write-up](analysis/T16/TEST.md).
- **T14 · MBC linked sets at k > 12: PASS (2026-10-12 / 13).**
  - Part A (simulated, k = 20 / 30): coded subsets flipped 207 of 240 decisions, MVP-IFM 50.
  - Part B (24-item baking cluster, real): the holdout backs MVP on 3 disagreements, coded subsets on 0, at
    the threshold.
  - [Full write-up](analysis/T14/TEST.md).
- **T13 · Line of 6 of 20 with joint survival: KILL (2026-10-11).** The joint and independent rules picked the
  same line on all 18 decisions. About $0.06. [Full write-up](analysis/T13/TEST.md).
- **T11 · Joint chance-constrained product line: FAIL (2026-10-11).** The joint constraint never chose a
  different line from the independent one (0 of 640 searches). What helps is the uncertainty-aware constraint
  itself. About $1.60. [Full write-up](analysis/T11/TEST.md).
- **T9 · MACML as an incumbent probit arm: FAIL (2026-10-10).** MACML and GHK made identical decisions (0 flips,
  0 regret, all truths, N = 600), so there was no GHK win. About $0.35. [Full write-up](analysis/T9/TEST.md).
- **T8 · GPR kernel error covariance: FAIL on the primary criterion (2026-10-10).** Under a continuous-attribute
  truth the kernel tied variance shares (0.51% vs 0.56% regret, inside 2 SE). The no-loss guard passed. About
  $2. [Full write-up](analysis/T8/TEST.md).
- **T7 · Engine vs shared-draw simulator for TURF search: FAIL (2026-10-10).** At matched regret the simulator
  was 9–16× faster than the engine at every k. The engine's picks had essentially zero regret. About $0.05.
  [Full write-up](analysis/T7/TEST.md).
- **T6 · Correlated-reach TURF on public basket data: PASS (2026-10-10).** Against pooled independence only; T16 shows the gain is household heterogeneity.
  - MVP's held-out reach error was 49% lower than the independence formula's.
  - Greedy portfolios flipped at k = 3–6, and MVP won all 4 on held-out reach.
  - About $0.01. [Full write-up](analysis/T6/TEST.md).
- **T5 · N-sweep (static sample savings): PASS (2026-10-09).** MVP matched the decision error that HB-MNL + RFC-S
  needs at N ≥ 720 already at N = 150, on both correlated truths. RFC-S did not improve with N. About $3.40.
  [Full write-up](analysis/T5/TEST.md), [results](analysis/T5/RESULTS.md).
- **T1–T3: PASS (2026-10-08).**
  - T1: MVP beats RFC, with caveats.
  - T2: 28 vs 146 flips of 240.
  - T3: the holdout backs MVP on 4, coded subsets on 0.
  - Results in `analysis/T1`–`T3`; [HISTORY.md](HISTORY.md).

## Baselines

- Speed is always measured at matched error on the decision-layer output, as
  wall-clock time to decision. Never against QMC Sobol alone.
- If a baseline has no usable implementation, stop and ask before writing
  one.
- Reporting (user, 2026-10-13; from T14 on): every compared decision gets the absolute difference in points with a
  95% CI, then the relative lift with its CI, and a multiplicity-adjusted p (Holm over the decisions compared).
  Points lead; relative lift is never reported alone (small bases inflate it). Statistical significance and
  materiality (the pre-set point floor) are reported as separate labels. Pre-registered kill rules stay as written;
  this changes the reporting, not the verdicts.
- The Sawtooth proxy must be faithful: tuned RFC, own- and cross-effects, and
  coded subsets chosen as an analyst would from counts and lift. Every
  deviation from Sawtooth practice is documented.

## Prior work in this repo (inputs, not conclusions)

- `tests/rfc_vs_probit/`: near-duplicates, oracle utilities. Tuned
  RFC-style S2 had 5.6–6.4 points of sibling source-of-volume error against
  1.6–3.2 for the probit kernel. No decision flips for S2. Relevant to T1.
- `tests/joint_menu/`: pick-any menu, k = 6. Independent logits picked the
  wrong bundle under correlated truth; MVP and coded patterns did not.
  Relevant to T2.
- `analysis/rho_test/`: dunnhumby pipeline, 8 items, GO on pasta × pasta
  sauce (ρ_B = 0.70). The data source for T3.
- `analysis/joint_vs_proxy/run.py`: pending head-to-head (coded subsets
  C1 = 3 items, C2 = 2 items, vs MVP), no results yet. Absorbed by T3.
- `research/similarity_kernel/`: kernel on product error, one replicate run.

## Other analyses (not numbered tests)

Indexed 2026-11-10 so every analysis can be found from here. Rule from 2026-11-10: test code and full results live
in `analysis/T<n>/` (or a folder registered above); conjoint's docs carry the decision and the T number.

| where | what it answered | status |
|---|---|---|
| `analysis/X1/` | tree vs linear utilities on real CBC with unseen combinations | parked 2026-10-16: no method more share-accurate |
| `analysis/engine_certify/` | engine fit until the covariance leaves its accurate range, then QMC; screen and GPU bench | follow-up to T4; see ORTHANT_PLAN.md |
| `analysis/conjointly_turf/` | MVP reach vs counting on a Conjointly MaxDiff / TURF export (N = 202) | inconclusive; CONJOINTLY_EXPERIMENT_7_TURF.md |
| `analysis/rho_test/` | within-trip error correlation in dunnhumby baskets | GO (pasta x sauce ρ 0.70); data source for T3 |
| `analysis/joint_vs_proxy/` | MVP vs coded subsets on the rho_test baskets | absorbed by T3 |
| `~/projects/boaz/modal/orthant_study/` | engine accuracy / cost sweeps (nodes, ρ threshold, batch, GPU cost), 2026-08 | engine development; results/ |
| `~/projects/boaz/modal/prototypes/mnp_engine/` | fast engine, nest rewrite, T36 near-clone runs, high-d engine vs OVUS (d 32-256) | private; results in T27 / T36 and conjoint docs/ENGINE.md |
| `~/projects/conjoint/notes/omega_prior/` | prior on the taste covariance for panel MNP at N 100-400 | plain ML worse than zero correlation; conjoint docs/BACKLOG.md |
| `~/projects/conjoint/notes/excel_plugin_sdraw_*` | shared-draw simulator for the Excel add-in, numpy and JS timing | decided: add-in uses shared draws; conjoint docs/BACKLOG.md |

## Environment and baselines (2026-10-06)

- R 4.3.3 and bayesm 3.1-6 installed (Ubuntu packages). HB-MNL proxy for
  T1/T4: `bayesm::rhierMnlRwMixture`, a documented deviation from Sawtooth
  CBC/HB. Gibbs for T2/T4 can use `bayesm::rmnpGibbs` / `rmvpGibbs`.
- No local GPU. GHK and MACML have no ready implementation here; each is
  raised at its test's design step before any code is written.
- The "σ about 4×" figure is unverified and is not used as a reference.
