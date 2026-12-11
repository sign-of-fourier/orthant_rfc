# T78: where voters go when their candidate is out (NYC 2025 Democratic mayoral primary)

Status: **design; data ready and checked** (2026-12-09). For a content-marketing piece (conjoint docs/BACKLOG, blog), written up
here first; the blog cites nothing beyond what this test finds.

## Question

A ranked-choice ballot records the delisting question directly: when a voter's first choice is out, who do they go
to? The cast vote record (CVR) gives the answer for every ballot. Can a probit with correlated candidates predict it
better than logit?

- **H1 (decision claim):** after a candidate drops out, a probit predicts where that candidate's voters go
  (transfer shares) more accurately than rank-ordered logit (IIA) and than mixed / HB rank-ordered logit.
- **H2 (general claim):** the probit predicts held-out ballots' full rankings better: log-likelihood per ballot and
  hit rates for first and second choice.
- **Parked:** a multivariate probit on "ranked this candidate at all", as yes / no answers.

The outcome is not known in advance. Beating plain logit is near certain, since IIA spreads a centrist's voters in
proportion to share. The informative comparison is HB logit.

## Data

- **Source:** NYC Board of Elections CVR, June 24, 2025 primary: `2025_Primary_CVR_2025-07-17.zip` from the
  vote.nyc 2025 results page (released July 2025). It holds 32 workbooks by borough and voting method, plus a
  candidacy ID to name lookup.
- **Contents:** per ballot, the record id, the precinct (AD / ED) and five DEM mayor rankings (candidate ID,
  "undervote", "overvote" or a write-in).
- **Prep:** `prep.py` → `data/mayor2025.csv.gz`, one row per ballot with a mayoral ranking. Not committed
  (`data/` is ignored).
- **Check against the official result:** replaying the elimination rounds from the file must reproduce the BOE's
  round-by-round totals (`DEM_Mayor_Citywide.pdf`) before anything else is trusted.
- **Ballot rules:** apply the BOE's own rules:
  - a skipped rank moves to the next;
  - a repeated candidate counts once;
  - an overvote ends the ballot at that rank.

## Models

A ballot ranks k of J candidates (J about 11 + write-in, k ≤ 5). The ranked candidates beat each other in order, and
the last ranked beats every unranked one. Utilities: candidate constants, no other attributes.

| model | utility | what carries "lanes" |
|---|---|---|
| rank-ordered logit (exploded logit) | b_j + Gumbel | nothing (IIA) |
| HB / mixed rank-ordered logit | b_jn ~ N(b, Ω full) + Gumbel, per choice | voter tastes Ω |
| exploded probit, voter tastes (existing CBC pipeline: each rank a choice task from the remaining candidates, taste "full") | b_jn ~ N(b, Ω) + normal per choice | voter tastes Ω |
| **rank-ordered probit** (exact: one draw ranks everyone) | U_n ~ N(b, Σ free) | Σ |

- **Rank-ordered probit likelihood:** one orthant per ballot, P(D > 0), with D the J − 1 differences (consecutive
  ranked pairs, then the last ranked against each unranked). GHK in Genz order, as in the CBC engine. Its scale and
  location are fixed by one candidate's constant and one variance.
- **Order of work:**
  1. The existing pipeline (exploded probit and HB logit, as the product ships) for plausibility.
  2. The exact rank-ordered probit as a new likelihood mode, if step 1 shows the question is live.

## Design

1. **Split:** ballots are split at random into train and test, stratified by borough. A precinct split is a robustness
   check.
2. **H1, ordinary holdout:** fit on train. For each candidate X, predict the distribution of the next remaining
   choice on test ballots ranking X first. Truth: those ballots' next valid rank, with exhausted ballots as their
   own category ("no further choice").
3. **H1, blind dropout (main test):** for X, train on ballots cut off at X: every rank after X is removed, so the
   model never sees where X's voters went and must infer it from how everyone else ranks X. Score on test as in
   step 2.
4. **Which candidates:** those eliminated in the official rounds (the claim readers know), plus every candidate with
   at least 2% of first choices (the sweep).
5. **H2:** on test ballots, log-likelihood per ballot, first-choice and second-choice hit rates, and calibration of
   predicted transfer shares.
6. **Metrics:** absolute error in transfer shares, in points (mean over destinations, and the largest
   destination), with 95% CIs from a bootstrap over test ballots. Paired differences between models.
7. **Sample:** fit on 20,000-50,000 training ballots (a subsample: precision, not the full 1M); test on 100,000+.

## Compute

Fits run on Modal (the shared box is for quick checks). Each run states its cost estimate and the maximum it
enforces before it starts. The plausibility run comes first, on a small sample (N about 5,000).

## Known caveats

- **One election is one result.** The 2021 NYC CVR is the replication, once 2025 shows something.
- **Strategic ranking:** ballots reflect cross-endorsements and lanes as campaigned. That is the substitution
  structure the model should find, not noise. The write-up says so.
- **Literature:** multinomial probit for multi-candidate elections (Alvarez and Nagler); the argument that logit is
  usually adequate in voting research (Dow and Endersby 2004). Read both before the write-up.
- **Neutrality:** the blog is a methods piece about substitution, with no commentary on candidates.

## Data check (2026-12-09)

- **Conversion:** `prep.py` kept 1,077,230 ballots with a mayoral ranking; 37,203 had none.
- **Replay** (`replay.py`, overvote ends the ballot, undervotes skipped, repeats counted once): every round-1 total
  and both finalists' final totals equal the certified statement (Mamdani 573,169, Cuomo 443,229). The file has
  5,500 more inactive ballots than the official count; these were never valid in round 1, and the official table
  does not count them. With overvotes skipped instead, totals are off by 23-533, so that rule is wrong.
- **Batch elimination:** the official count had three rounds. Every candidate except the top two went out together
  in round 3, so the official rounds give one pooled transfer. The per-candidate sweep is the main H1 test.
- **Ranks used** (valid ballots, 1,071,730): 1 rank 22%, 2 ranks 10%, 3 ranks 11%, 4 ranks 9%, 5 ranks 48%.
- **Next choice of first-choice voters** (the shape the models must find; the full matrix comes from the test):

| first choice | n | next choice (top 4) |
|---|---|---|
| Mamdani | 469,642 | Lander 66%, Adams 9%, none 9%, Cuomo 4% |
| Cuomo | 387,137 | none 46%, Adams 12%, Stringer 10%, Lander 10% |
| Lander | 120,634 | Mamdani 40%, Adams 21%, Stringer 13%, Cuomo 10% |
| Adams | 44,192 | Lander 20%, Cuomo 19%, Mamdani 17%, none 16% |

  Proportional transfer (IIA) would send most of Mamdani's voters to Cuomo. In fact 4% go there and 66% to Lander,
  who had 11% of first choices.

## Timing and probe (2026-12-09)

- **Box CPU, 300 training ballots:** 841 s per fit (full voter tastes, 11 candidates). Not usable for the runs.
- **One H100, 2,000 training ballots** (`probe.py`, Mamdani dropped, ordinary holdout, HB logit 20,000 iterations):
  fit 59 s, 64 s in the container; about $0.15 with start-up. Mean absolute error of Mamdani's transfers on
  43,774 held-out ballots: probit 1.03 pts (largest 4.1), HB logit 0.80 (3.3), plain logit 7.2 (39.6). In the
  300-ballot box check, HB logit ran 500 iterations only and looked like plain logit; that comparison does not
  count.
- **Reading:** on the ordinary holdout both models see where Mamdani's voters went in training, so both recover
  the Lander lane. Both under-predict "no further choice" (4.9 and 5.6 vs 9.0). The blind dropout is the test
  that separates them.

## Plausibility run (2026-12-09; t78.py, out.json; out_nohb.json is a first pass where HB was skipped)

24 fits (Mamdani, Cuomo, Lander, Adams dropped × holdout / blind × 3 splits), 2,000 training ballots, 100,000 test
ballots per split, one H100 each, 54-80 s per fit. 23 of 24 ran: Cuomo blind, split 2, stopped with a non-positive-
definite matrix in float32. Cost about $3.70 over both passes, within the $7.40 maximum. The first pass lost HB
because run()'s deadline (200 s ahead) skips HB below 600 s left; the second pass had no deadline and a 180 s
timeout.

Mean absolute error of the transfer shares, pts, mean over splits (destinations: the other 10 candidates + no
further choice):

| dropped | holdout probit | holdout HB | holdout logit | blind probit | blind HB | blind logit |
|---|---|---|---|---|---|---|
| Mamdani | 1.14 | 0.84 | 7.23 | **2.60** | 7.17 | 9.73 |
| Cuomo | 1.33 | 1.11 | 8.07 | **6.18** | 8.75 | 9.92 |
| Lander | 1.73 | 1.66 | 3.65 | **2.89** | 4.30 | 5.80 |
| Adams | 3.35 | 3.18 | 3.05 | 4.82 | 5.87 | **3.20** |

Among candidates only (renormalised without "no further choice"; probit better than HB in): Mamdani blind
2.52 vs 7.76 (3 of 3), Lander 2.91 vs 4.83 (3/3), Adams 3.88 vs 5.44 (3/3; logit 3.32), Cuomo 7.69 vs 8.16 (1/2;
logit 7.54). Holdout: HB 0.1-0.6 pts better than probit for every candidate.

- **Holdout:** HB logit is as good as the probit or slightly better. When training ballots show where X's voters
  went, both models learn it.
- **Blind dropout:** the probit is closer in 11 of 11 fits on the full scoring. Mamdani's voters: probit sends
  61.5% to Lander (truth 65.5%), HB 36.7%, logit 12.9%.
- **Adams blind:** plain logit is best. Adams's voters split broadly (Lander 20, Cuomo 19, Mamdani 17, none 16), so
  proportional transfer is about right; both richer models over-send to Lander (39-42%).
- **Design flaw found:** cutting training ballots at X also removes the stop after X, so in the blind version both
  models predict almost no "no further choice" (Mamdani: 0.1-0.2% vs 8.8%; Cuomo: 12-32% vs 45.5%). The
  renormalised scoring removes it; the main run should either keep the stop information or score among candidates.
- **Not yet:** sizes other than 2,000, the exact rank-ordered probit, ranges per fit, 2021 replication. Three
  splits give the direction, not CIs.

## Main run (2026-12-09; t78.py, main.jsonl, summ.py, main.log)

120 of 120 fits: training sizes 500 / 2,000 / 5,000 × Mamdani, Cuomo, Lander, Adams dropped × holdout / blind × 5
splits, one H100 each, 100,000 test ballots per split. About 3.3 H100-hours, ~$15 (maximum $29.40, enforced by 8
containers and a 48-minute cap). One fit needed the float64 retry. Added models: HB first choice (FC) and
randomized first choice (RFC) on the same HB draws, sd tuned on a separate 5,000 ballots' first-choice shares
("tuned") or on the truth being scored ("oracle", a best case no study has). Among-candidates error is the H1
primary metric from here on (both sides renormalised without "no further choice").

Mean absolute error among candidates, pts, mean of 5 splits; probit − HB share of preference with a 95% CI (t, 4 df):

| N | version | dropped | probit | HB SoP | HB FC | HB RFC | RFC oracle | logit | probit − HB SoP |
|---|---|---|---|---|---|---|---|---|---|
| 500 | blind | Mamdani | 4.57 | 6.89 | 6.28 | 6.97 | 6.85 | 11.49 | −2.32 [−6.01, +1.37] |
| 500 | blind | Lander | 3.52 | 5.94 | 6.61 | 5.85 | 5.04 | 5.42 | −2.42 [−3.90, −0.93] |
| 500 | blind | Adams | 4.34 | 4.84 | 6.17 | 4.46 | 3.53 | 3.25 | −0.50 [−1.51, +0.51] |
| 500 | blind | Cuomo | 8.33 | 7.86 | 8.53 | 7.69 | 7.77 | 7.61 | +0.46 [−1.26, +2.19] |
| 2,000 | blind | Mamdani | 2.44 | 8.95 | 7.91 | 8.99 | 8.95 | 11.32 | −6.51 [−8.81, −4.21] |
| 2,000 | blind | Lander | 2.62 | 4.49 | 4.63 | 4.48 | 4.27 | 5.36 | −1.87 [−2.29, −1.46] |
| 2,000 | blind | Adams | 4.00 | 5.42 | 6.68 | 5.18 | 3.92 | 3.29 | −1.41 [−1.91, −0.92] |
| 2,000 | blind | Cuomo | 8.37 | 7.84 | 8.56 | 7.73 | 7.84 | 7.55 | +0.53 [−0.98, +2.04] |
| 5,000 | blind | Mamdani | 2.35 | 11.05 | 9.94 | 11.05 | 11.05 | 11.33 | −8.70 [−9.76, −7.64] |
| 5,000 | blind | Lander | 2.71 | 5.38 | 5.72 | 5.38 | 4.99 | 5.46 | −2.68 [−2.96, −2.40] |
| 5,000 | blind | Adams | 3.90 | 5.31 | 6.69 | 5.29 | 3.91 | 3.22 | −1.41 [−2.01, −0.81] |
| 5,000 | blind | Cuomo | 7.50 | 8.83 | 9.74 | 8.79 | 8.48 | 7.53 | −1.33 [−2.92, +0.26] |
| 2,000 | holdout | Mamdani | 1.25 | 0.93 | 1.37 | 1.55 | 0.93 | 8.52 | +0.32 [+0.27, +0.37] |
| 2,000 | holdout | Cuomo | 2.05 | 1.42 | 2.66 | 1.63 | 1.42 | 5.82 | +0.63 [+0.20, +1.06] |
| 5,000 | holdout | Cuomo | 1.95 | 1.11 | 2.61 | 1.12 | 1.11 | 5.73 | +0.84 [+0.59, +1.10] |
| 5,000 | holdout | Adams | 2.99 | 3.38 | 3.94 | 3.30 | 2.64 | 2.79 | −0.39 [−0.51, −0.27] |

Full table (every cell, both metrics): `python summ.py`.

- **H1, blind dropout:** at 2,000 and 5,000 ballots the probit beats every HB simulator (share of preference, first
  choice, tuned RFC, and the oracle RFC except Adams, where they tie) for Mamdani, Lander and Adams, with CIs
  clear of zero. Cuomo is a tie at 500-2,000 and leans to the probit at 5,000 (CI crosses zero). At 500 the edge
  is clear only for Lander.
- **HB gets worse with more data in the blind version:** Mamdani's transfers: HB 6.9 → 9.0 → 11.1 pts from 500 to
  5,000 ballots, toward plain logit's 11.3; the probit goes 4.6 → 2.4 → 2.4. HB does not learn the hidden lane;
  with more data its tastes concentrate and it moves toward proportional transfer. Why is not established
  (hypothesis: the prior / shrinkage of the taste covariance; check the literature before claiming a reason).
- **Plain logit beats every richer model** when the dropped candidate's voters spread broadly: Adams blind (3.2-3.3)
  and Cuomo blind (7.5-7.6, tied with the probit at 5,000).
- **H1, ordinary holdout:** HB share of preference is slightly better than the probit, 0.2-0.8 pts, CIs clear of
  zero for Mamdani and Cuomo; the probit is better for Adams at 5,000. When the training ballots show the
  transfers, HB learns them at least as well.
- **RFC:** tuned RFC is about HB share of preference (its tuned sd was 0 in 45 of 120 fits). The oracle RFC helps
  where voters spread broadly (Adams) and cannot recover a hidden lane (Mamdani 5,000 blind: 11.05). First choice
  is worse than share of preference in most cells.
- **Not done:** H2 (held-out log-likelihood), the exact rank-ordered probit, 2021 replication, the reason for HB's
  blind failure.

## HB diagnostics (2026-12-09; hbdiag.py, hbdiag_read.py, hbdiag_{500,2000,5000}.npz, hbdiag_trace.png)

The product's HB sampler (copied with recording, settings unchanged) on the blind Mamdani data, split 1. Coding:
Mamdani is the reference (utility 0), so D[k, k] = Var(u_k − u_Mamdani). About $0.30.

| N | iterations done | burn-in | post-burn draws kept | Var(u_L − u_M) post mean, ESS | Var(u_C − u_M) post mean, ESS | ESS, 11 variances (min / median) | acceptance post-burn, mean |
|---|---|---|---|---|---|---|---|
| 500 | 20,000 | 10,000 | 1,000 (every 10th) | 40.1, ESS 18 | 584, ESS 18 | 6 / 11 | 0.25 |
| 2,000 | 20,000 | 10,000 | 1,000 | 48.3, ESS 8 | 1,004, ESS 19 | 3 / 5 | 0.33 |
| 5,000 | 20,000 | 10,000 | 1,000 | 43.4, ESS 3 | 882, ESS 7 | 2 / 3 | 0.33 |

- **Not converged.** All iterations ran, but D is still trending at 20,000 iterations: at 5,000 ballots
  Var(u_Lander − u_Mamdani) climbs from 0 to about 55 through the whole run (first / second post-burn half 37.7 /
  49.2), and the burn-in ends mid-climb. ESS of D's variances is 2-24 of 1,000 kept draws. The log-likelihood
  is still rising at 5,000.
- **Scale runs away.** Variances of 40-1,000 on the logit scale (sd 6-32 utility units). In the blind data 44%
  of voters have a single choice task (Mamdani-first ballots cut after rank 1); one choice is fit better and better
  as the other candidates' utilities fall, so the hierarchy's D keeps growing (near-separation). Likely related to
  HB worsening with N, not established.
- **Per-voter acceptance is uneven.** rho is one scalar adapted to the mean (0.30 target during burn-in only):
  one-task voters accept 0.32-0.41, five-task voters 0.09-0.15 (5th percentile 0.08-0.12, minimum 0.05-0.06).
  The voters with the most information mix slowest.
- **Consequence:** the blind comparison is against HB run at the length practitioners run it (20,000, like
  Sawtooth's default 10,000 + 10,000), not against a converged HB. "HB cannot recover the lane" is not supported;
  "HB at its standard settings does not" is. A long-chain check is needed before any claim beyond that. The
  holdout-version HB fits and the probit fits (L-BFGS reported ABNORMAL termination in some runs before the
  Newton finish) have not been diagnosed either.

## Review response (2026-12-09)

An outside review raised four points: (1) runaway D may be self-reinforcing; (2) test the truncation by running HB
on untruncated data; (3) the sampler is not bayesm; (4) use NUTS as the converged reference.

- **(3) Sampler label, corrected.** `cbc/hb.py` is Sawtooth CBC/HB's scheme (one scalar jump size for every
  respondent, proposal scaled by the current D, adapted toward 30% acceptance; Train 2003 ch. 12), not bayesm
  `rhierMnlRwMixture`, which builds a proposal per respondent from a fractional-likelihood Hessian. The docstring and
  conjoint docs/CBC.md, MODELS.md, MAXDIFF.md said "as bayesm"; fixed. Its 20,000 iterations (10,000 burn-in) match
  Sawtooth's default length, so it stands as the "standard practitioner settings" arm.
- **(1, 2) Long random-walk chains** (`hbdiag.py::long_main`, `hblong_read.py`, `hblong_*.npz`,
  `hblong_trace.png`; 200,000 iterations, burn-in 100,000, split 1, 5,000 ballots, ~$0.65). Means of D by 25,000-
  iteration block:

| data | quantity | 0-25k | 25-50k | 50-75k | 75-100k | 100-125k | 125-150k | 150-175k | 175-200k | ESS post |
|---|---|---|---|---|---|---|---|---|---|---|
| blind | Var(u_L − u_M) | 33.8 | 69.8 | 78.5 | 77.1 | 80.2 | 85.9 | 74.1 | 77.8 | 20 / 1,000 |
| blind | Var(u_C − u_M) | 698 | 587 | 602 | 615 | 566 | 613 | 505 | 538 | 14 / 1,000 |
| holdout | Var(u_L − u_M) | 22.0 | 60.3 | 56.9 | 58.2 | 56.4 | 57.2 | 56.6 | 57.5 | 39 / 1,000 |
| holdout | Var(u_C − u_M) | 596 | 555 | 532 | 528 | 524 | 534 | 540 | 522 | 36 / 1,000 |

  - D plateaus after about 50,000 iterations on both: slow convergence, not a self-reinforcing runaway.
  - The scale is large on untruncated data too (Var(u_C − u_M) ~530 holdout vs ~580 blind), so the 44%
    single-choice voters are not what makes it large. Mixing is still poor (ESS 14-76 of 1,000 kept).
  - **Mamdani transfers, split 1, 5,000 ballots, among candidates:** blind: HB 20,000 iterations 11.65 pts,
    HB 200,000 iterations 3.95, probit 2.42; holdout: HB 200,000 1.09, HB 20,000 1.11, probit 1.41.
  - **So most of HB's blind failure in the main run was non-convergence at standard settings.** The main run's
    "HB worsens with more data" reflects the fixed 20,000 iterations falling further short as N grows; it is
    withdrawn as a property of HB.
- **(4) NUTS** (`nuts.py`; NumPyro 0.22.0, JAX 0.12.1, one H100; non-centred, alpha ~ N(0, 5²), tau ~
  HalfNormal(5), LKJ(2); 2 chains × 1,000 warm-up + 1,000 draws). Probe at 500 blind: 44 s, 0 divergences, R-hat ≤
  1.011, ESS 205-514 for every tau and derived quantity; Cuomo's tau 14.5 under a HalfNormal(5) prior (the large
  scale is in the posterior); Var(u_L − u_M) 46.8; Mamdani transfers 9.67 pts among candidates (split 1 at 500:
  probit 6.64, HB 20,000 6.35). 2,000 and 5,000: below.

NUTS at 2,000 and 5,000 (`nuts.py::batch`, ~$0.45; same settings as the probe):

| data | N | seconds | divergences | steps / draw | max R-hat | min ESS | Var(u_L − u_M) | Mamdani transfers, among candidates |
|---|---|---|---|---|---|---|---|---|
| blind | 500 | 44 | 0 | 63 | 1.011 | 205 | 46.8 | 9.67 |
| blind | 2,000 | 82 | 0 | 95 | 1.040 | 94 | 45.2 | 6.03 |
| blind | 5,000 | 126 | 0 | 127 | 1.033 | 42 | 63.3 | 3.96 |
| holdout | 5,000 | 148 | 0 | 127 | 1.016 | 70 | 42.2 | 1.17 |

- At 2,000-5,000, 1,000 draws per chain fall short of R-hat < 1.01 and ESS > 400 for the scales; longer chains
  are needed before these count as converged. The transfers already agree with the 200,000-iteration random walk
  at 5,000 blind (3.96 vs 3.95).
- **Split 1, Mamdani, among candidates, blind:** probit 6.64 / 2.71 / 2.42 at 500 / 2,000 / 5,000; HB at Sawtooth
  settings 6.35 / 10.39 / 11.65; HB by NUTS 9.67 / 6.03 / 3.96. Holdout 5,000: probit 1.41, NUTS 1.17.
- **Reading (one split, one candidate):** against a converged HB the probit still predicts the hidden transfers
  better at every size (by 3.0, 3.3 and 1.5 pts), and the gap narrows with more ballots as converged HB learns
  the lane. Against HB at standard settings the gap is larger and partly convergence. Both claims need the full
  candidate × split grid with a converged HB arm.

## First pass against converged HB (2026-12-09; nuts.py::grid, nuts_grid.jsonl, nuts_grid.log)

24 NUTS fits: blind only, 2,000 and 5,000 ballots, 4 candidates, splits 1-3 (the main run's splits, so paired with
its probit and HB-20,000 scores); 2 chains × (1,000 warm-up + 3,000 draws, every 3rd kept); 82-308 s each; about
$6.40 (maximum $12.30). 0 divergences in every fit. Max R-hat 1.003-1.065 and min ESS 85-341 per fit (scales and
derived quantities): still short of R-hat < 1.01 / ESS > 400 in most fits; transfers matched the 200,000-iteration
random walk where both exist.

Mean absolute error among candidates, pts, mean of 3 splits; probit − NUTS with a 95% CI (t, 2 df):

| N | dropped | probit | HB, NUTS | HB, Sawtooth settings | plain logit | probit − NUTS | probit better |
|---|---|---|---|---|---|---|---|
| 2,000 | Mamdani | 2.51 | 5.77 | 8.39 | 11.45 | −3.26 [−4.59, −1.94] | 3/3 |
| 2,000 | Lander | 2.87 | 5.45 | 4.76 | 5.39 | −2.58 [−3.61, −1.54] | 3/3 |
| 2,000 | Adams | 3.90 | 4.71 | 5.43 | 3.32 | −0.81 [−2.01, +0.40] | 3/3 |
| 2,000 | Cuomo | 8.26 | 5.91 | 8.05 | 7.58 | +2.34 [−0.98, +5.66] | 0/3 |
| 5,000 | Mamdani | 2.11 | 3.58 | 10.89 | 11.41 | −1.47 [−1.74, −1.20] | 3/3 |
| 5,000 | Lander | 2.70 | 4.11 | 5.42 | 5.49 | −1.41 [−2.37, −0.46] | 3/3 |
| 5,000 | Adams | 3.76 | 4.12 | 5.33 | 3.31 | −0.36 [−0.66, −0.05] | 3/3 |
| 5,000 | Cuomo | 7.56 | 7.20 | 8.63 | 7.56 | +0.36 [−3.28, +4.00] | 2/3 |

- **Against converged HB, blind:** the probit is better for Mamdani and Lander at both sizes (1.4-3.3 pts, CIs
  clear of zero, 12 of 12 fits), marginally for Adams (0.4-0.8), and not for Cuomo (HB better at 2,000, 2.3 pts,
  CI crosses zero; tie at 5,000). The gaps narrow from 2,000 to 5,000 ballots as converged HB learns more.
- **Converged vs standard HB:** NUTS beats the Sawtooth-settings HB in 7 of 8 cells (Mamdani 5,000: 3.58 vs 10.89);
  the exception is Lander at 2,000 (5.45 vs 4.76).
- **Plain logit** is still best for Adams (3.3), where voters spread broadly.
- **Claims this supports (this election, these candidates):** against HB at standard settings, the probit's edge on
  hidden transfers is large and partly HB non-convergence; against a converged HB it is smaller, holds where there
  is a strong lane (Mamdani → Lander; Lander's voters), shrinks with more ballots, and is absent where voters
  spread broadly or stop (Cuomo). Not yet: R-hat < 1.01 everywhere, 5 splits, other elections.

## 2021 replication: data and pre-registered predictions (2026-12-09, written before any 2021 fit)

**Data.** NYC BOE CVR for the June 22, 2021 primary, `PE2021_CVR_Final.zip` (vote.nyc 2021 results page; files
dated July 1-19, 2021, hashes August 13, 2021), and the certified rounds `DEM Mayor Citywide.pdf` (July 20, 2021), in
`data/2021/` (ignored). `prep.py 2021`: 947,932 ballots with a DEM mayoral ranking, 121,787 without; 13 candidates
plus write-ins. `replay2021.py` (same ballot rules as 2025) reproduces all 8 certified rounds exactly, every
candidate in every round (Eric L. Adams 404,513, Kathryn A. Garcia 397,316, inactive 140,202). The preliminary
June 29, 2021 release with test ballots is not used.

**Transfers measured from the ballots** (next valid choice of each candidate's first-choice voters; candidates with
at least 2% of first choices; "concentration" = sum of squared shares among candidates; "distance from fair share"
= total variation distance from proportional-to-first-choice):

| year | candidate | first choice | stop | next choice among candidates (fair share) | concentration | distance from fair share |
|---|---|---|---|---|---|---|
| 2025 | Zohran Kwame Mamdani | 43.8% | 8.9% | Brad Lander 72% (20) | 0.54 | 0.62 |
| 2025 | Brad Lander | 11.3% | 3.6% | Mamdani 41% (49), Adrienne E. Adams 21% (5) | 0.25 | 0.39 |
| 2025 | Adrienne E. Adams | 4.1% | 16.1% | Lander 24%, Andrew M. Cuomo 23%, Mamdani 20% | 0.18 | 0.41 |
| 2025 | Andrew M. Cuomo | 36.1% | 45.7% | Adrienne E. Adams 22%, Scott M. Stringer 18%, Lander 18% | 0.15 | 0.56 |
| 2021 | Dianne Morales | 2.8% | 12.5% | Maya D. Wiley 43% (22), Kathryn A. Garcia 18% (20) | 0.24 | 0.33 |
| 2021 | Andrew Yang | 12.2% | 17.9% | Garcia 30% (22), Eric L. Adams 28% (35), Wiley 9% (24) | 0.20 | 0.22 |
| 2021 | Maya D. Wiley | 21.4% | 6.4% | Garcia 33% (25), Morales 21% (4), Eric L. Adams 14% (39) | 0.19 | 0.38 |
| 2021 | Scott M. Stringer | 5.5% | 12.4% | Garcia 32% (21), Wiley 19% (23), Eric L. Adams 17% (33) | 0.19 | 0.22 |
| 2021 | Kathryn A. Garcia | 19.6% | 5.6% | Wiley 28% (27), Stringer 18% (7), Eric L. Adams 16% (38) | 0.18 | 0.24 |
| 2021 | Raymond J. McGuire | 2.7% | 9.1% | Eric L. Adams 28% (32), Garcia 22% (20), Yang 16% (13) | 0.18 | 0.14 |
| 2021 | Eric L. Adams | 30.8% | 22.3% | Wiley 26% (31), Yang 20% (18), Garcia 15% (28) | 0.16 | 0.19 |
| 2021 | Shaun Donovan | 2.5% | 10.8% | Garcia 23% (20), Eric L. Adams 18% (32), Yang 16% (13) | 0.16 | 0.22 |

In 2025, concentration ordered the probit's blind edge over converged HB (Mamdani 0.54: 1.5-3.3 pts; Lander 0.25:
1.4-2.6; Adrienne Adams 0.18: 0.4-0.8; Cuomo 0.15: none); distance from fair share did not (Cuomo 0.56, no edge).
No 2021 candidate has a Mamdani-strength lane: all are at 0.16-0.24.

**Predictions** (blind dropout, transfers among candidates, 2,000 and 5,000 ballots, probit vs converged HB by NUTS):

1. **Primary:** across the 8 candidates, the probit − NUTS error difference is more negative where concentration is
   higher (Spearman correlation between concentration and the mean difference < 0).
2. From the 2025 calibration: no 2021 candidate shows an edge as large as Mamdani's; edges, where present, are at
   most about Lander's (≤ ~2.6 pts); the largest is for Dianne Morales (0.24), then Andrew Yang (0.20); none for
   Eric L. Adams or Shaun Donovan (0.16).
3. **The user's prediction (2026-12-09):** a lane with a probit edge at Eric L. Adams. The concentration rule
   predicts the opposite (Eric L. Adams has the second-lowest concentration, 0.16, and 22% of his voters stop).
4. Plain logit is competitive where distance from fair share is lowest (McGuire 0.14, Eric L. Adams 0.19).
5. Against HB at Sawtooth settings (20,000 iterations), no per-candidate prediction; recorded for comparison.

## Where it stands (2026-12-09)

**Established, 2025 only, blind dropout, transfers among candidates:**
- Against HB at Sawtooth's settings (random-walk Metropolis, 20,000 iterations), the probit predicts hidden transfers
  much better (Mamdani at 5,000: 2.4 vs 10.9 pts). Most of that gap is HB not converging (ESS 2-24 at 20k; D
  plateaus after ~50k). Nothing in the standard HB output warns of it.
- Against a converged HB (NUTS; 200k-step random walk agrees), the probit is ahead by 1.4-3.3 pts for the two
  candidates with concentrated transfers (Mamdani 0.54, Lander 0.25), in all 12 fits; the gap narrows from 2,000 to
  5,000 ballots. Adrienne Adams (0.18): probit ahead by 0.4-0.8 (CI clear of zero at 5,000), plain logit best.
  Cuomo (0.15): no probit edge (CIs cross zero).
- On the ordinary holdout (transfers visible in training), HB at Sawtooth settings (20,000 iterations) is 0.2-0.8
  pts better than the probit for Mamdani and Cuomo; the probit is better for Adrienne Adams at 5,000 (0.39 pts).
  Converged HB was checked on the holdout once (Mamdani, 5,000, split 1): probit 1.41, HB 20,000 1.11, HB 200,000
  1.09, NUTS 1.17. On visible transfers the 20,000-iteration HB is already close to converged.

**Withdrawn:** "HB fails blind" and "HB gets worse with more data" (non-convergence). The main-run headline numbers
are not to be used as a model comparison.

**Correction to an earlier statement.** "Where voters spread broadly or drop out, there's no edge, and plain logit
can be best" rested on two candidates (Adrienne Adams, Cuomo), labelled after the fact. "No edge" was wrong for
Adrienne Adams (small edge); the stop rate does not enter the among-candidates score, so "drop out" is not a
reason. Supported form: in 2025 the two candidates without a concentrated lane showed little or no probit edge, and
plain logit did as well as anything. Hypothesis, not a finding.

**2021 is mostly a no-lane election.** All eight candidates are at 0.16-0.24, the band of Adrienne Adams and Cuomo,
far below Mamdani. The top, Dianne Morales (0.24, Wiley at twice fair share), matches Lander (0.25), where 2025
showed an edge. So 2021 spans no lane to a Lander-level lane: it can test whether the edge disappears without a lane
and whether it ranks by concentration; it cannot confirm or refute an edge for strong lanes. No case lies between
0.25 and 0.53. "Strong lane" has no defined threshold. 2021 fits not run (not approved; predictions above stand).

**The question that matters for clients (raised 2026-12-09, not tested):** can you tell beforehand, without an
outside holdout, which model will predict hidden switching better? What is known:
- Fit statistics (log-likelihood, AIC/BIC, WAIC, LOO) answer a different question. They score predicting more
  choices of the kind seen, i.e. the ordinary holdout, where HB won; picking by fit would have chosen the wrong model
  for the blind question.
- The 2025 winner varied by candidate (probit, plain logit, HB), so a single global pick does not work; a rule has
  to be per product.
- Untested candidates for a rule: (1) a backtest built from the study's own data: hide products whose switching was
  observed, refit, score each model; (2) disagreement between models on the real question as the flag (agreement
  means the choice does not matter); (3) the reverse-direction signal, how everyone else ranks the hidden product,
  observable before fitting; (4) HB convergence checks (R-hat, ESS), which say beforehand whether standard HB can be
  trusted. If no model reliably wins, a blend weighted by backtest scores rather than a pick.

**Stopped here** by decision (2026-12-09): no further T78 runs for now. Spend so far roughly $27 (plausibility ~$3.70, main run ~$15, NUTS first pass ~$6.40, probes and long chains ~$2).
